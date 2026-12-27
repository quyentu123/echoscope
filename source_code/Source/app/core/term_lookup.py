"""
term_lookup.py
==============
Tra nghĩa thuật ngữ trên Wikipedia (tiếng Việt trước, tiếng Anh sau) cho nút "Tra nghĩa" ở trang Thông tin AI.

Chỉ gửi thuật ngữ người dùng chọn, đã lọc mã người dùng, chuỗi số dạng ID và đường dẫn file.
"""

from __future__ import annotations

import functools
import json
import re
import urllib.error
import urllib.parse
import urllib.request

TIMEOUT = 8.0
USER_AGENT = "EchoScope/1.0 (do an hoc thuat; lien he qua GitHub)"

_ID_LIKE = re.compile(r"\bU\d{3,}\b|\b\d{8,}\b|[A-Za-z]:\\[^\s]+|/[\w./-]+\.(csv|json|xlsx?|tsv)\b", re.IGNORECASE)


class ProviderUnavailable(Exception):
    pass


def sanitize(query: str) -> str:
    """Bỏ mã người dùng (U0012), chuỗi số dài kiểu ID và đường dẫn file khỏi câu truy vấn."""
    return re.sub(r"\s+", " ", _ID_LIKE.sub(" ", str(query or ""))).strip()[:500]


def _http_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise ProviderUnavailable(f"Wikipedia trả lỗi HTTP {e.code}") from e
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
        raise ProviderUnavailable(f"Không kết nối được Wikipedia: {e}") from e


def wikipedia(query: str, lang: str) -> dict | None:
    base = f"https://{lang}.wikipedia.org"
    params = urllib.parse.urlencode({"action": "query", "list": "search", "srsearch": query,
                                     "format": "json", "srlimit": 1, "utf8": 1})
    hits = _http_json(f"{base}/w/api.php?{params}").get("query", {}).get("search", [])
    if not hits:
        return None
    title = hits[0]["title"]
    summ = _http_json(f"{base}/api/rest_v1/page/summary/{urllib.parse.quote(title.replace(' ', '_'))}")
    extract = (summ.get("extract") or "").strip()
    if not extract:
        return None
    url = (summ.get("content_urls", {}).get("desktop", {}) or {}).get("page") or f"{base}/wiki/{urllib.parse.quote(title)}"
    return {"tom_tat": extract[:1200], "nguon": [{"tieu_de": f"Wikipedia: {title}", "url": url}], "provider": "wikipedia"}


@functools.lru_cache(maxsize=256)
def _define_cached(q: str) -> tuple:
    errors = []
    for lang in ("vi", "en"):
        try:
            r = wikipedia(q, lang)
        except ProviderUnavailable as e:
            errors.append(str(e))
            continue
        if r:
            return ("ok", json.dumps(r, ensure_ascii=False))
    return ("none", "; ".join(errors))


def define(term: str) -> dict:
    """{tom_tat, nguon[], provider, truy_van} hoặc {khong_co_ket_qua: True, thong_bao}."""
    q = sanitize(term)
    if not q:
        return {"loi": "Thuật ngữ trống sau khi lọc thông tin định danh."}
    status, payload = _define_cached(q)
    if status == "ok":
        return {**json.loads(payload), "truy_van": q}
    _define_cached.cache_clear() if payload else None
    return {"truy_van": q, "khong_co_ket_qua": True,
            "thong_bao": "Không tìm được nghĩa trên Wikipedia." + (f" ({payload})" if payload else "")}
