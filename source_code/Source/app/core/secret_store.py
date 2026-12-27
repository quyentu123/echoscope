"""
secret_store.py
===============
Lưu khoá API ở dạng mã hoá trong data/secrets.enc, tách khỏi data/app_settings.json.
Khoá được nạp khi khởi động và không bao giờ trả về trình duyệt.

Cách mã hoá:
- Windows: DPAPI (CryptProtectData), chỉ đúng tài khoản Windows trên đúng máy đó giải mã được.
- Hệ khác: Fernet với khoá chủ ở ~/.config/echoscope/master.key (quyền 600).
"""

from __future__ import annotations

import base64
import json
import os
import threading

_CORE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(_CORE_DIR)), "data")
SECRETS_PATH = os.path.join(DATA_DIR, "secrets.enc")
MASTER_KEY_PATH = os.path.join(os.path.expanduser("~"), ".config", "echoscope", "master.key")
_ENTROPY = b"EchoScope/secret_store/v1"

_lock = threading.Lock()
_cache: dict | None = None


class SecretStoreError(Exception):
    pass


def method() -> str:
    return "dpapi" if os.name == "nt" else "fernet"


def _dpapi(data: bytes, encrypt: bool) -> bytes:
    import ctypes
    from ctypes import wintypes

    class BLOB(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    def blob(b: bytes):
        buf = ctypes.create_string_buffer(b, len(b))
        return BLOB(len(b), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char))), buf

    crypt32, kernel32 = ctypes.windll.crypt32, ctypes.windll.kernel32
    inp, _k1 = blob(data)
    ent, _k2 = blob(_ENTROPY)
    out = BLOB()
    fn = crypt32.CryptProtectData if encrypt else crypt32.CryptUnprotectData
    ok = fn(ctypes.byref(inp), "EchoScope" if encrypt else None, ctypes.byref(ent), None, None, 0x1, ctypes.byref(out))
    if not ok:
        raise SecretStoreError("Không giải mã được khoá (tệp được tạo bởi tài khoản Windows/máy khác?)."
                               if not encrypt else "Windows từ chối mã hoá khoá (DPAPI).")
    try:
        return ctypes.string_at(out.pbData, out.cbData)
    finally:
        kernel32.LocalFree(out.pbData)


def _fernet():
    try:
        from cryptography.fernet import Fernet
    except ImportError as e:
        raise SecretStoreError("Cần cài thư viện cryptography để mã hoá khoá trên hệ điều hành này.") from e
    if not os.path.exists(MASTER_KEY_PATH):
        os.makedirs(os.path.dirname(MASTER_KEY_PATH), exist_ok=True)
        fd = os.open(MASTER_KEY_PATH, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(Fernet.generate_key())
    with open(MASTER_KEY_PATH, "rb") as f:
        return Fernet(f.read().strip())


def _encrypt(text: str) -> str:
    raw = text.encode("utf-8")
    enc = _dpapi(raw, True) if method() == "dpapi" else _fernet().encrypt(raw)
    return base64.b64encode(enc).decode("ascii")


def _decrypt(token: str, how: str) -> str:
    enc = base64.b64decode(token)
    try:
        raw = _dpapi(enc, False) if how == "dpapi" else _fernet().decrypt(enc)
    except SecretStoreError:
        raise
    except Exception as e:
        raise SecretStoreError("Không giải mã được khoá đã lưu.") from e
    return raw.decode("utf-8")


def _read_file() -> dict:
    if not os.path.exists(SECRETS_PATH):
        return {"phien_ban": 1, "phuong_thuc": method(), "muc": {}}
    try:
        with open(SECRETS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("muc"), dict):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"phien_ban": 1, "phuong_thuc": method(), "muc": {}}


def _write_file(data: dict) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    tmp = SECRETS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, SECRETS_PATH)


def _load_cache() -> dict:
    global _cache
    if _cache is None:
        data = _read_file()
        how = data.get("phuong_thuc", method())
        out = {}
        for name, token in data["muc"].items():
            try:
                out[name] = _decrypt(token, how)
            except SecretStoreError as e:
                print(f"[cảnh báo] {name}: {e} Hãy nhập lại khoá ở trang Thông tin.")
        _cache = out
    return _cache


def get(name: str) -> str:
    with _lock:
        return _load_cache().get(name, "")


def set(name: str, value: str | None) -> None:
    """Lưu (mã hoá) hoặc xoá (value rỗng/None) một key."""
    global _cache
    value = (value or "").strip()
    with _lock:
        data = _read_file()
        if data.get("phuong_thuc", method()) != method():
            data = {"phien_ban": 1, "phuong_thuc": method(), "muc": {}}
        if value:
            data["muc"][name] = _encrypt(value)
        else:
            data["muc"].pop(name, None)
        _write_file(data)
        _cache = None


def has(name: str) -> bool:
    return bool(get(name))


def migrate_plaintext(settings: dict, names) -> list[str]:
    """Chuyển key còn nằm dạng chữ thường trong app_settings.json sang kho mã hoá.
    Trả danh sách tên đã chuyển (người gọi tự xoá chúng khỏi settings)."""
    moved = []
    for name in names:
        v = settings.get(name)
        if isinstance(v, str) and v.strip():
            set(name, v)
            if get(name) != v.strip():
                raise SecretStoreError(f"Mã hoá {name} không kiểm tra lại được — giữ nguyên bản cũ.")
            moved.append(name)
    return moved
