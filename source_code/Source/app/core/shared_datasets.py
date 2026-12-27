"""
shared_datasets.py
===================
Bộ dữ liệu dùng chung: chủ máy chọn từng bộ để chia sẻ, bản nén (lzma) nằm ở app/seed/datasets/ và đi theo git.
Máy khác clone/pull về là có sẵn các bộ này trong danh sách tệp, dùng được ngay nhưng chỉ đọc: không xoá được,
và chủ máy bỏ chia sẻ thì bản trên máy khác cũng tự gỡ ở lần mở tiếp theo.
"""

from __future__ import annotations

import hashlib
import json
import lzma
import os
import shutil
import threading
from datetime import datetime

from . import file_registry as freg

_CORE_DIR = os.path.dirname(os.path.abspath(__file__))
SEED_DIR = os.path.join(os.path.dirname(_CORE_DIR), "seed", "datasets")
MAX_NEN_MB = 95
NGUON = "dung_chung"
_lock = threading.Lock()


def _index_path() -> str:
    return os.path.join(SEED_DIR, "index.json")


def load_index() -> dict:
    try:
        with open(_index_path(), "r", encoding="utf-8") as f:
            return json.load(f) or {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_index(idx: dict) -> None:
    os.makedirs(SEED_DIR, exist_ok=True)
    tmp = _index_path() + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(idx, f, ensure_ascii=False, indent=1)
    os.replace(tmp, _index_path())


def la_dung_chung(stored_filename: str) -> bool:
    return stored_filename in load_index()


def share(stored_filename: str, upload_dir: str) -> dict:
    """Nén tệp vào app/seed/datasets và ghi vào danh sách chia sẻ. Lỗi (quá lớn, không thấy tệp) -> ValueError."""
    stored_filename = os.path.basename(stored_filename)
    src = os.path.join(upload_dir, stored_filename)
    if not os.path.isfile(src):
        raise ValueError("Không tìm thấy tệp trên máy.")
    meta = freg.load_registry().get(stored_filename, {})
    os.makedirs(SEED_DIR, exist_ok=True)
    dst = os.path.join(SEED_DIR, stored_filename + ".xz")
    tmp = dst + ".tmp"
    h = hashlib.sha256()
    with open(src, "rb") as fi, lzma.open(tmp, "wb", preset=6) as fo:
        for chunk in iter(lambda: fi.read(1 << 20), b""):
            h.update(chunk)
            fo.write(chunk)
    size = os.path.getsize(tmp)
    if size > MAX_NEN_MB * 1024 * 1024:
        os.remove(tmp)
        raise ValueError(f"Nén xong vẫn {size / 1048576:.0f} MB, vượt giới hạn {MAX_NEN_MB} MB mỗi tệp của GitHub. "
                         "Hãy rút gọn bộ dữ liệu rồi chia sẻ bản rút gọn.")
    os.replace(tmp, dst)
    with _lock:
        idx = load_index()
        idx[stored_filename] = {
            "ten_goc": meta.get("ten_goc") or stored_filename,
            "dataset_type": meta.get("dataset_type", "social"),
            "tep": os.path.basename(dst), "kich_thuoc_goc": os.path.getsize(src), "kich_thuoc_nen": size,
            "sha256": h.hexdigest(), "chia_se_luc": datetime.now().isoformat(timespec="seconds"),
        }
        _save_index(idx)
    return idx[stored_filename]


def unshare(stored_filename: str) -> bool:
    stored_filename = os.path.basename(stored_filename)
    with _lock:
        idx = load_index()
        info = idx.pop(stored_filename, None)
        if info is None:
            return False
        _save_index(idx)
    try:
        os.remove(os.path.join(SEED_DIR, info.get("tep") or stored_filename + ".xz"))
    except OSError:
        pass
    return True


def sync(upload_dir: str) -> dict:
    """Đưa các bộ dùng chung vào kho tệp của máy này (giải nén lần đầu) và gỡ các bộ đã bỏ chia sẻ.
    Trên máy chủ tệp gốc đã có sẵn (cùng tên) nên không làm gì."""
    out = {"them": 0, "go": 0}
    with _lock:
        idx = load_index()
        reg = freg.load_registry()
        for stored, info in idx.items():
            dst = os.path.join(upload_dir, stored)
            if not os.path.isfile(dst):
                src = os.path.join(SEED_DIR, info.get("tep") or stored + ".xz")
                if not os.path.isfile(src):
                    continue
                tmp = dst + ".tmp"
                with lzma.open(src, "rb") as fi, open(tmp, "wb") as fo:
                    shutil.copyfileobj(fi, fo, 1 << 20)
                os.replace(tmp, dst)
                out["them"] += 1
            if stored not in reg:
                freg.register(stored, info.get("ten_goc") or stored, info.get("dataset_type", "social"), NGUON)
        for stored, meta in reg.items():
            if meta.get("nguon") == NGUON and stored not in idx:
                try:
                    os.remove(os.path.join(upload_dir, stored))
                except OSError:
                    pass
                freg.unregister(stored)
                freg.clear_last_active_if_matches(stored)
                out["go"] += 1
    return out
