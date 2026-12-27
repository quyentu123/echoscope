"""
action_log.py
=============
Nhật ký các thao tác với dữ liệu (tải file, phân tích, chọn chủ đề...), lưu bằng JSON và hiển thị ở trang
Lưu trữ dữ liệu.

Khác với history_store.py: nhật ký chỉ để xem lại, không dùng làm dữ liệu huấn luyện.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from typing import Optional

_CORE_DIR = os.path.dirname(os.path.abspath(__file__))
_APP_DIR = os.path.dirname(_CORE_DIR)
_PROJECT_DIR = os.path.dirname(_APP_DIR)
DATA_DIR = os.path.join(_PROJECT_DIR, "data")
LOG_PATH = os.path.join(DATA_DIR, "echo_action_log.json")
ACTIVITY_PATH = os.path.join(DATA_DIR, "file_activity.json")

_lock = threading.RLock()

MAX_LOG_ENTRIES = 2000

ACTION_LABELS = {
    "upload": "Tải tệp lên",
    "add_local_dataset": "Thêm tệp từ máy",
    "mo_phong_dataset": "Mô phỏng dữ liệu",
    "reuse_uploaded_file": "Dùng lại tệp đã lưu",
    "finalize_mapping": "Hoàn tất điều chỉnh cột dữ liệu",
    "xac_nhan_dataset": "Xác nhận dùng bộ dữ liệu",
    "ai_topic_analysis": "Chạy phân tích chủ đề tự động",
    "apply_ai_filter": "Áp dụng lọc theo chủ đề (tự động)",
    "load_sample": "Sinh dữ liệu mẫu",
    "reset_data": "Xoá dữ liệu hiện tại",
    "generate_ai": "Máy tự sinh dữ liệu",
    "augment": "Biến tướng dữ liệu",
    "build_pipeline": "Chạy phân tích",
    "train_model": "Huấn luyện mô hình (độ dễ bị ảnh hưởng)",
    "translate_text": "Dùng công cụ dịch thử",
    "xoa_dataset": "Xoá bộ dữ liệu (đã sao lưu)",
    "khoi_phuc_dataset": "Khôi phục bộ dữ liệu từ bản sao lưu",
    "rut_gon_dataset": "Rút gọn bộ dữ liệu lớn",
    "dung_lai_phan_tich_chu_de": "Dùng lại kết quả phân tích chủ đề đã lưu",
    "xoa_phan_tich_chu_de": "Xoá kết quả phân tích chủ đề đã lưu",
}

ACTIONS_THEO_FILE = frozenset({
    "upload", "add_local_dataset", "reuse_uploaded_file", "finalize_mapping", "xac_nhan_dataset",
    "ai_topic_analysis", "apply_ai_filter", "build_pipeline", "train_model", "augment", "generate_ai",
    "reset_data", "mo_phong_dataset", "dung_lai_phan_tich_chu_de",
})


def load_log() -> list[dict]:
    if not os.path.exists(LOG_PATH):
        return []
    try:
        with open(LOG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return []


def _write_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _save_log(entries: list[dict]) -> None:
    _write_json(LOG_PATH, entries)


def _clean_tep(tep) -> Optional[dict]:
    if not isinstance(tep, dict) or not tep.get("stored_filename"):
        return None
    out = {"stored_filename": str(tep["stored_filename"]), "ten_goc": tep.get("ten_goc"),
           "so_dong": int(tep["so_dong"]) if tep.get("so_dong") is not None else None,
           "suy_ra": bool(tep.get("suy_ra", False))}
    return out


def log_action(action: str, chi_tiet: Optional[dict] = None, session_id: Optional[str] = None,
               tep: Optional[dict] = None) -> dict:
    """Ghi một dòng nhật ký. Nơi gọi cần bọc try/except để lỗi ghi không ảnh hưởng luồng chính.
    tep: file mà hành động tác động lên ({stored_filename, ten_goc, so_dong}) hoặc None.
    """
    entry = {
        "id": uuid.uuid4().hex,
        "thoi_gian": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hanh_dong": action,
        "nhan_hanh_dong": ACTION_LABELS.get(action, action),
        "chi_tiet": chi_tiet or {},
        "session_id": session_id,
        "tep": _clean_tep(tep),
    }
    with _lock:
        entries = load_log()
        entries.append(entry)
        if len(entries) > MAX_LOG_ENTRIES:
            entries = entries[-MAX_LOG_ENTRIES:]
        _save_log(entries)
        update_file_activity(entry)
    return entry


def _tom_tat(action: str, ct: dict) -> Optional[str]:
    if ct.get("tom_tat"):
        return str(ct["tom_tat"])
    fmt = lambda n: f"{int(n):,}".replace(",", ".")
    if action == "ai_topic_analysis" and ct.get("so_chu_de") is not None:
        s = f"{ct['so_chu_de']} chủ đề"
        if ct.get("tong_so_dong") is not None:
            s += f", {fmt(ct['tong_so_dong'])} dòng"
        return s + (f", phương pháp {ct['topic_method']}" if ct.get("topic_method") else "")
    if action == "build_pipeline" and ct.get("so_cong_dong") is not None:
        return f"{ct['so_cong_dong']} cộng đồng, {ct.get('so_echo_chamber', 0)} buồng"
    if action == "apply_ai_filter" and ct.get("so_dong_sau_loc") is not None:
        return f"còn {fmt(ct['so_dong_sau_loc'])} dòng"
    if ct.get("so_dong") is not None:
        return f"{fmt(ct['so_dong'])} dòng"
    return None


def load_file_activity() -> dict:
    if not os.path.exists(ACTIVITY_PATH):
        return {}
    try:
        with open(ACTIVITY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _apply_activity(index: dict, entry: dict) -> None:
    tep = entry.get("tep") or {}
    sf = tep.get("stored_filename")
    if not sf:
        return
    rec = index.setdefault(sf, {"ten_goc": tep.get("ten_goc"), "lan_dau": entry["thoi_gian"],
                                "gan_nhat": entry["thoi_gian"], "dem": {}, "gan_nhat_theo_hanh_dong": {}})
    if tep.get("ten_goc"):
        rec["ten_goc"] = tep["ten_goc"]
    rec["lan_dau"] = min(rec.get("lan_dau") or entry["thoi_gian"], entry["thoi_gian"])
    rec["gan_nhat"] = max(rec.get("gan_nhat") or entry["thoi_gian"], entry["thoi_gian"])
    action = entry["hanh_dong"]
    rec["dem"][action] = rec["dem"].get(action, 0) + 1
    last = rec["gan_nhat_theo_hanh_dong"].get(action)
    if last is None or last.get("thoi_gian", "") <= entry["thoi_gian"]:
        ct = entry.get("chi_tiet") or {}
        info = {"thoi_gian": entry["thoi_gian"], "tom_tat": _tom_tat(action, ct)}
        if ct.get("analysis_id"):
            info["analysis_id"] = ct["analysis_id"]
        rec["gan_nhat_theo_hanh_dong"][action] = info


def update_file_activity(entry: dict) -> None:
    if not (entry.get("tep") or {}).get("stored_filename"):
        return
    with _lock:
        index = load_file_activity()
        _apply_activity(index, entry)
        _write_json(ACTIVITY_PATH, index)


def rebuild_file_activity(entries: list[dict]) -> dict:
    """Dựng lại toàn bộ chỉ mục từ danh sách log (dùng cho script điền ngược)."""
    index: dict = {}
    for e in sorted(entries, key=lambda x: x.get("thoi_gian", "")):
        _apply_activity(index, e)
    with _lock:
        _write_json(ACTIVITY_PATH, index)
    return index


def file_activity_of(stored_filename: str) -> Optional[dict]:
    return load_file_activity().get(stored_filename)