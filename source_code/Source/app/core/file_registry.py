"""
file_registry.py
================
Sổ đăng ký các file dữ liệu đã đưa vào hệ thống, lưu trên đĩa và dùng chung cho mọi phiên.

- File trong app/uploads/ đặt tên bằng UUID, module này giữ tên gốc và thời điểm nạp để hiển thị.
- File được giữ lại sau khi xử lý, nên nạp lại được qua /api/reuse_uploaded_file.
- Bộ nạp thành công gần nhất được ghi nhớ để gợi ý cho phiên mới.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Optional

_CORE_DIR = os.path.dirname(os.path.abspath(__file__))
_APP_DIR = os.path.dirname(_CORE_DIR)
_PROJECT_DIR = os.path.dirname(_APP_DIR)
DATA_DIR = os.path.join(_PROJECT_DIR, "data")
REGISTRY_PATH = os.path.join(DATA_DIR, "uploaded_files_registry.json")
LAST_ACTIVE_PATH = os.path.join(DATA_DIR, "last_active_dataset.json")


def load_registry() -> dict:
    if not os.path.exists(REGISTRY_PATH):
        return {}
    try:
        with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def _save_registry(reg: dict) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
        json.dump(reg, f, ensure_ascii=False, indent=2)


def register(stored_filename: str, original_filename: str, dataset_type: str, nguon: str,
             local_source_path: Optional[str] = None) -> None:
    """Ghi/cập nhật thông tin 1 file vật lý trong app/uploads/ — gọi mỗi khi
    file được đưa vào hệ thống (tải lên, chọn từ thư mục cục bộ, hoặc dùng
    lại 1 file đã có sẵn), kể cả khi sau đó còn phải "Điều chỉnh cột".

    local_source_path: đường dẫn file gốc trong LOCAL_DATASET_DIR nếu file
    này được thêm bằng cách chọn từ thư mục dataset cục bộ (None nếu tải lên
    qua trình duyệt) — dùng để biết chính xác file nào cần xoá thêm khi người
    dùng chọn "xoá cả file gốc trên máy" (xem app.py: /api/delete_dataset_file)."""
    reg = load_registry()
    if (reg.get(stored_filename) or {}).get("nguon") == "dung_chung":
        nguon = "dung_chung"
    reg[stored_filename] = {
        "ten_goc": original_filename,
        "dataset_type": dataset_type,
        "nguon": nguon,
        "them_luc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "local_source_path": local_source_path,
    }
    _save_registry(reg)


def get_original_name(stored_filename: str) -> Optional[str]:
    return load_registry().get(stored_filename, {}).get("ten_goc")


def set_last_active(stored_filename: str, dataset_type: str) -> None:
    """Đánh dấu file này là dataset gần nhất được nạp thành công (thành
    social_df) — dùng chung cho mọi phiên/trình duyệt, không theo cookie."""
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(LAST_ACTIVE_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "stored_filename": stored_filename,
            "dataset_type": dataset_type,
            "cap_nhat_luc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }, f, ensure_ascii=False, indent=2)


def get_last_active() -> Optional[dict]:
    """Thông tin bộ dữ liệu gần nhất {"stored_filename", "dataset_type", "cap_nhat_luc", "ten_goc"}, None nếu chưa có hoặc
    file đã bị xoá.
    """
    if not os.path.exists(LAST_ACTIVE_PATH):
        return None
    try:
        with open(LAST_ACTIVE_PATH, "r", encoding="utf-8") as f:
            info = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None
    info["ten_goc"] = get_original_name(info.get("stored_filename", "")) or info.get("stored_filename")
    return info


def unregister(stored_filename: str) -> None:
    """Gỡ 1 file khỏi sổ đăng ký sau khi đã xoá vật lý — gọi từ
    /api/delete_dataset_file, không xoá file, chỉ dọn metadata."""
    reg = load_registry()
    reg.pop(stored_filename, None)
    _save_registry(reg)


def clear_last_active_if_matches(stored_filename: str) -> None:
    """Bỏ gợi ý bộ gần nhất nếu file vừa xoá chính là bộ đó."""
    info = get_last_active()
    if info and info.get("stored_filename") == stored_filename:
        try:
            os.remove(LAST_ACTIVE_PATH)
        except OSError:
            pass
