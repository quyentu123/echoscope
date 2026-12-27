"""
gemini_translator.py
====================
Dịch Anh - Việt hai chiều bằng Gemini API.

Câu đã dịch được lưu ở translation_cache.json (qua _translate_with_cache trong fake_news_ai.py) để tiết kiệm hạn mức.
Kết quả trả về được kiểm tra định dạng trước khi dùng.
"""
from __future__ import annotations
import json
import os
import time
from typing import Optional

from . import app_settings

MAX_BATCH = 10
MAX_PARALLEL = 4
MAX_RETRIES = 3
RETRY_BACKOFF_SEC = 2.0

_working_model: Optional[str] = None
_fast_working: Optional[str] = None
_no_think_ok: dict = {}


class GeminiUnavailableError(Exception):
    """Thiếu khoá, thiếu thư viện hoặc gọi API thất bại sau khi đã thử lại.
    Hàm dịch trong fake_news_ai.py bắt lỗi này và ném lại thành ModelUnavailableError.
    """


def is_available() -> bool:
    if not app_settings.gemini_api_key():
        return False
    try:
        import google.genai
    except ImportError:
        return False
    return True


def get_client():
    """Tạo Gemini client với key đọc tại thời điểm gọi (env hoặc data/app_settings.json)."""
    key = app_settings.gemini_api_key()
    if not key:
        raise GeminiUnavailableError("Chưa có GEMINI_API_KEY (đặt biến môi trường hoặc nhập ở ô Cài đặt AI).")
    try:
        from google import genai
    except ImportError as e:
        raise GeminiUnavailableError("Chưa cài thư viện google-genai: pip install google-genai") from e
    return genai.Client(api_key=key)


def generate(client, contents, config=None):
    """Gọi generate_content, tự thử lần lượt các model (model lỗi 404/không hỗ
    trợ thì chuyển model khác; lỗi tạm thời thì thử lại có giãn cách)."""
    global _working_model
    models = app_settings.gemini_models()
    if _working_model in models:
        models = [_working_model] + [m for m in models if m != _working_model]
    last_err: Optional[Exception] = None
    for model in models:
        for attempt in range(MAX_RETRIES):
            try:
                resp = client.models.generate_content(model=model, contents=contents, config=config)
                _working_model = model
                return resp
            except Exception as e:
                last_err = e
                msg = str(e).lower()
                if "not found" in msg or "404" in msg or "not supported" in msg or "invalid argument" in msg and "model" in msg:
                    break
                if "api key" in msg or "permission" in msg or "401" in msg or "403" in msg:
                    raise GeminiUnavailableError(f"Key Gemini không hợp lệ hoặc không có quyền: {e}") from e
                if attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_BACKOFF_SEC * (2 ** attempt))
    raise GeminiUnavailableError(f"Gọi Gemini thất bại: {last_err}")


def _is_invalid_arg(e: Exception) -> bool:
    m = str(e).lower()
    return "invalid_argument" in m or "invalid argument" in m or "not supported" in m


_THINK_MODES = ("tat", "toi_thieu", "thuong")


def _think_config(types, mode):
    if mode == "tat":
        return {"thinking_config": types.ThinkingConfig(thinking_budget=0)}
    if mode == "toi_thieu":
        return {"thinking_config": types.ThinkingConfig(thinking_level="minimal")}
    return {}


def generate_fast(client, contents, base_config: dict):
    """Cho việc dịch: ưu tiên model nhanh, giảm "suy nghĩ" tới mức model cho phép
    (nhanh hơn nhiều lần với Gemini Flash). Model hết hạn mức/quá tải (429/503) hoặc
    không dùng được thì chuyển ngay sang model kế tiếp (mỗi model có hạn mức riêng)."""
    global _fast_working
    from google.genai import types
    models = app_settings.gemini_fast_models()
    if _fast_working in models:
        models = [_fast_working] + [m for m in models if m != _fast_working]
    last_err: Optional[Exception] = None
    for model in models:
        modes = [_no_think_ok[model]] if model in _no_think_ok else list(_THINK_MODES)
        for mode in modes:
            try:
                resp = client.models.generate_content(
                    model=model, contents=contents, config=types.GenerateContentConfig(**base_config, **_think_config(types, mode)))
                _no_think_ok[model] = mode
                _fast_working = model
                return resp
            except Exception as e:
                last_err = e
                msg = str(e).lower()
                if "api key" in msg or "permission" in msg or "401" in msg or "403" in msg:
                    raise GeminiUnavailableError(f"Key Gemini không hợp lệ hoặc không có quyền: {e}") from e
                if _is_invalid_arg(e) and mode != "thuong":
                    continue
                break
    raise GeminiUnavailableError(f"Gọi Gemini thất bại: {last_err}")


def current_model() -> Optional[str]:
    return _working_model


def _build_prompt(texts: list[str], direction: str, glossary_context: str) -> str:
    huong = "tiếng Anh sang tiếng Việt" if direction == "en_vi" else "tiếng Việt sang tiếng Anh"
    return f"""Bạn là biên dịch viên chuyên dịch nội dung mạng xã hội (tweet, tiêu đề tin tức) {huong}.

YÊU CẦU BẮT BUỘC:
- Dịch tự nhiên, đúng văn phong đời thường của mạng xã hội — KHÔNG dịch máy móc từng chữ.
- Hiểu và giữ ĐÚNG NGHĨA của từ lóng, thành ngữ, cách viết tắt, tiếng lóng Gen Z nếu có — không dịch nghĩa đen sai lệch.
- Nếu câu có URL, giữ nguyên URL không dịch. Nếu có hashtag (#...), giữ nguyên hashtag.
- Với các thuật ngữ chuyên ngành sau, LUÔN dùng đúng bản dịch đã chuẩn hoá này (không tự ý dịch khác đi):
{glossary_context}
- Nếu 1 câu không dịch được / không có nghĩa, trả về nguyên văn câu gốc cho câu đó (KHÔNG bịa nghĩa).

Trả lời DUY NHẤT bằng 1 mảng JSON chứa đúng {len(texts)} chuỗi (bản dịch), theo ĐÚNG THỨ TỰ với {len(texts)} câu đầu vào bên dưới. Không thêm giải thích, không thêm markdown code fence.

Danh sách câu cần dịch (định dạng JSON):
{json.dumps(texts, ensure_ascii=False)}
"""


def _glossary_context_snippet() -> str:
    """Rút gọn glossary.py thành các dòng 'en -> vi' gửi kèm yêu cầu dịch, bỏ phần giải thích dài để tiết kiệm token."""
    from .glossary import GLOSSARY
    lines = [f'  "{t["en"]}" -> "{t["vi"]}"' for t in GLOSSARY if t.get("kho_hieu")]
    return "\n".join(lines)


def _parse_json_list(text: str, n: int) -> list[str]:
    t = (text or "").strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[t.find("\n") + 1:] if "\n" in t else t
    start, end = t.find("["), t.rfind("]")
    if start == -1 or end == -1:
        raise ValueError("Gemini không trả về mảng JSON")
    parsed = json.loads(t[start:end + 1])
    if not isinstance(parsed, list) or len(parsed) != n:
        raise ValueError(f"Gemini trả về {len(parsed) if isinstance(parsed, list) else 'không phải mảng'} kết quả, cần {n}")
    return [str(x) for x in parsed]


def translate_batch(texts: list[str], direction: str) -> list[str]:
    """direction: 'en_vi' hoặc 'vi_en'. Ném GeminiUnavailableError nếu lỗi.
    Chia nhóm MAX_BATCH câu, gọi song song tối đa MAX_PARALLEL nhóm, giữ đúng thứ tự."""
    if not texts:
        return []
    client = get_client()
    base = {"response_mime_type": "application/json", "temperature": 0.2}
    glossary_ctx = _glossary_context_snippet()
    chunks = [texts[i:i + MAX_BATCH] for i in range(0, len(texts), MAX_BATCH)]

    def one(chunk):
        prompt = _build_prompt(chunk, direction, glossary_ctx)
        last_err: Optional[Exception] = None
        for _ in range(2):
            try:
                return _parse_json_list(generate_fast(client, prompt, base).text, len(chunk))
            except GeminiUnavailableError:
                raise
            except Exception as e:
                last_err = e
        raise GeminiUnavailableError(f"Gemini trả kết quả không đọc được: {last_err}") from last_err

    if len(chunks) == 1:
        return one(chunks[0])
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=min(MAX_PARALLEL, len(chunks))) as ex:
        parts = list(ex.map(one, chunks))
    return [t for part in parts for t in part]
