"""
app_settings.py
================
Cài đặt cục bộ của app (lưu ở data/app_settings.json, không đưa lên Git):
  - gemini_api_key: không lưu ở đây — nằm mã hoá trong
    data/secrets.enc (xem secret_store.py); ưu tiên biến môi trường nếu có.
  - gemini_model   : model ưu tiên (để trống = tự thử danh sách mặc định)
  - dataset_root   : thư mục gốc chứa các dataset dùng cho "Tạo dữ liệu thử"
  - picker         : trạng thái phần chọn thư mục / file ở trang Nạp dữ liệu
"""

from __future__ import annotations

import json
import os
import threading

from . import secret_store

_CORE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(os.path.dirname(_CORE_DIR))
DATA_DIR = os.path.join(_PROJECT_DIR, "data")
SETTINGS_PATH = os.path.join(DATA_DIR, "app_settings.json")

DEFAULT_GEMINI_MODELS = ["gemini-flash-latest", "gemini-3.5-flash", "gemini-flash-lite-latest", "gemini-3.5-flash-lite",
                         "gemini-2.5-flash"]

SECRET_KEYS = ("gemini_api_key",)
_RETIRED_SECRETS = ("google_api_key",)
_RETIRED_SETTINGS = ("cho_phep_online",)

_lock = threading.RLock()
_migrated = False


def _read() -> dict:
    if not os.path.exists(SETTINGS_PATH):
        return {}
    try:
        with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _write(data: dict) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    tmp = SETTINGS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, SETTINGS_PATH)


def migrate_secrets() -> list[str]:
    """Chuyển khoá API dạng chữ thường trong app_settings.json sang secrets.enc rồi xoá khỏi file cài đặt.
    Đồng thời xoá khoá không dùng tới (Google Fact Check) ở cả hai nơi.
    """
    global _migrated
    with _lock:
        if _migrated:
            return []
        data = _read()
        moved = secret_store.migrate_plaintext(data, SECRET_KEYS)
        retired = [k for k in _RETIRED_SECRETS + _RETIRED_SETTINGS if k in data]
        if moved or retired:
            for k in moved + retired:
                data.pop(k, None)
            _write(data)
        for k in _RETIRED_SECRETS:
            try:
                if secret_store.has(k):
                    secret_store.set(k, None)
                    print(f"[bảo mật] Đã xoá khoá cũ '{k}' (chức năng xác thực tin trực tuyến đã bỏ).")
            except Exception:
                pass
        _migrated = True
        return moved


def load() -> dict:
    migrate_secrets()
    return {k: v for k, v in _read().items() if k not in SECRET_KEYS}


def save(updates: dict) -> dict:
    migrate_secrets()
    with _lock:
        data = _read()
        for k, v in updates.items():
            if k in SECRET_KEYS:
                secret_store.set(k, v)
                data.pop(k, None)
            elif v is None:
                data.pop(k, None)
            else:
                data[k] = v
        _write(data)
        return {k: v for k, v in data.items() if k not in SECRET_KEYS}


def get(key: str, default=None):
    return load().get(key, default)


def gemini_api_key() -> str:
    return (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or _secret("gemini_api_key")).strip()


def _secret(name: str) -> str:
    migrate_secrets()
    return secret_store.get(name)


def key_source(name: str) -> str | None:
    """Cho biết khoá lấy từ đâu: 'bien_moi_truong', 'file_ma_hoa' hoặc None. Không trả giá trị khoá."""
    env = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
    if any(os.environ.get(e) for e in env):
        return "bien_moi_truong"
    return "file_ma_hoa" if _secret(name) else None


def gemini_models() -> list[str]:
    preferred = (os.environ.get("GEMINI_MODEL") or get("gemini_model") or "").strip()
    models = [preferred] if preferred else []
    models += [m for m in DEFAULT_GEMINI_MODELS if m not in models]
    return models


FAST_GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-flash-lite-latest", "gemini-3.5-flash", "gemini-flash-latest"]


def gemini_fast_models() -> list[str]:
    preferred = (os.environ.get("GEMINI_MODEL") or get("gemini_model") or "").strip()
    models = [preferred] if preferred else []
    models += [m for m in FAST_GEMINI_MODELS + DEFAULT_GEMINI_MODELS if m not in models]
    return models


def dataset_root() -> str:
    kem = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "dataset",
                                       "3_du_lieu_goc_cho_trang_mo_phong"))
    return (get("dataset_root") or os.environ.get("ECHOCHAMBER_DATASET_DIR")
            or (kem if os.path.isdir(kem) else r"C:\dataset_echochamber"))
