"""
topic_analysis_store.py
=======================
Lưu kết quả phân tích chủ đề theo từng file dữ liệu, để mở lại file là có ngay kết quả và bản dịch, không phải chạy
lại mô hình.

data/topic_analysis/index.json              {"phien_ban": 1, "muc": {analysis_id: meta}}
data/topic_analysis/<analysis_id>.json.gz   {"result": ..., "ai_config": ...}

trang_thai của một bản:
  con_hieu_luc  file không đổi từ lúc phân tích, dùng được để lọc
  da_loc        đã lọc chủ đề lên file, chỉ xem
  file_doi      file đã thay đổi, chỉ xem và có cảnh báo
"""

from __future__ import annotations

import gzip
import json
import os
import threading
import traceback
import uuid
from datetime import datetime, timezone
from typing import Optional

_CORE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(_CORE_DIR)), "data")
STORE_DIR = os.path.join(DATA_DIR, "topic_analysis")

MAX_PER_FILE = 3
MAX_TOTAL_BYTES = 500 * 1024 * 1024
CONFIG_KEYS = ("text_col", "user_col", "label_col", "sample_size")

_lock = threading.RLock()


def _index_path() -> str:
    return os.path.join(STORE_DIR, "index.json")


def _blob_path(analysis_id: str) -> str:
    return os.path.join(STORE_DIR, f"{analysis_id}.json.gz")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_index() -> dict:
    try:
        with open(_index_path(), "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("muc"), dict):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"phien_ban": 1, "muc": {}}


def _write_index(index: dict) -> None:
    os.makedirs(STORE_DIR, exist_ok=True)
    tmp = _index_path() + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    os.replace(tmp, _index_path())


def _write_blob(analysis_id: str, result: dict, ai_config: dict) -> int:
    os.makedirs(STORE_DIR, exist_ok=True)
    path = _blob_path(analysis_id)
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump({"result": result, "ai_config": ai_config}, f, ensure_ascii=False)
    os.replace(tmp, path)
    return os.path.getsize(path)


def _count_translations(result: dict) -> int:
    return sum(1 for t in result.get("theo_chu_de", []) for it in t.get("chi_tiet", []) if it.get("ban_dich"))


def _clean_result(result: dict) -> dict:
    """Bỏ khoá chỉ dùng tạm ở giao diện / theo lần trả về (không thuộc snapshot)."""
    return {k: v for k, v in result.items() if k not in ("tu_bo_nho", "luc_phan_tich", "phan_tich_cu", "thong_tin_luu")}


def _same_config(meta: dict, cfg: dict) -> bool:
    cau_hinh = meta.get("cau_hinh") or {}
    return (all((cau_hinh.get(k) or None) == (cfg.get(k) or None) for k in CONFIG_KEYS)
            and (meta.get("phuong_phap") or None) == (cfg.get("phuong_phap") or None))


def save(stored_filename: str, ten_goc: Optional[str], result: dict, ai_config: dict, cfg: dict,
         path: Optional[str] = None, so_dong: Optional[int] = None, che_do: str = "tep_cho") -> str:
    """Lưu 1 lần phân tích; trả analysis_id. che_do: "tep_cho" (idx theo file thô) | "phien" (idx theo social_df)."""
    analysis_id = uuid.uuid4().hex[:12]
    result = {**_clean_result(result), "analysis_id": analysis_id}
    ai_config = {**ai_config, "analysis_id": analysis_id}
    with _lock:
        size = _write_blob(analysis_id, result, ai_config)
        index = _read_index()
        index["muc"][analysis_id] = {
            "analysis_id": analysis_id, "stored_filename": stored_filename, "ten_goc": ten_goc,
            "tao_luc": _now(), "phuong_phap": cfg.get("phuong_phap"), "che_do": che_do,
            "cau_hinh": {k: cfg.get(k) for k in CONFIG_KEYS},
            "thong_ke": {"so_chu_de": len(result.get("theo_chu_de", [])),
                         "tong_so_dong_nguon": result.get("tong_so_dong_nguon"),
                         "tong_so_dong_phan_tich": result.get("tong_so_dong_phan_tich"),
                         "ty_le_khong_khop_tu_khoa": result.get("ty_le_khong_khop_tu_khoa"),
                         "mo_hinh_chu_de": result.get("mo_hinh_chu_de")},
            "dau_van_tay": {"kich_thuoc_file": os.path.getsize(path) if path and os.path.isfile(path) else None,
                            "so_dong": so_dong},
            "trang_thai": "con_hieu_luc", "da_loc": None,
            "dung_luong_byte": size, "so_ban_dich": _count_translations(result),
        }
        _enforce_per_file(index, stored_filename)
        _write_index(index)
        purge()
    return analysis_id


def _delete_ids(index: dict, ids) -> None:
    for aid in ids:
        index["muc"].pop(aid, None)
        try:
            os.remove(_blob_path(aid))
        except OSError:
            pass


def _enforce_per_file(index: dict, stored_filename: str) -> None:
    metas = [m for m in index["muc"].values() if m.get("stored_filename") == stored_filename]
    if len(metas) <= MAX_PER_FILE:
        return
    metas.sort(key=lambda m: (m.get("trang_thai") != "file_doi", m.get("tao_luc", "")))
    _delete_ids(index, [m["analysis_id"] for m in metas[:len(metas) - MAX_PER_FILE]])


def purge() -> int:
    """Trần dung lượng: xoá bản cũ nhất cho tới khi ≤ MAX_TOTAL_BYTES, luôn giữ ≥ 1 bản mỗi file."""
    with _lock:
        index = _read_index()
        total = sum(m.get("dung_luong_byte") or 0 for m in index["muc"].values())
        removed = 0
        for m in sorted(index["muc"].values(), key=lambda m: m.get("tao_luc", "")):
            if total <= MAX_TOTAL_BYTES:
                break
            same = [x for x in index["muc"].values() if x.get("stored_filename") == m.get("stored_filename")]
            if len(same) <= 1:
                continue
            total -= m.get("dung_luong_byte") or 0
            _delete_ids(index, [m["analysis_id"]])
            removed += 1
        if removed:
            _write_index(index)
        return removed


def list_for(stored_filename: str) -> list[dict]:
    with _lock:
        index = _read_index()
        metas = [m for m in index["muc"].values() if m.get("stored_filename") == stored_filename]
        gone = [m["analysis_id"] for m in metas if not os.path.isfile(_blob_path(m["analysis_id"]))]
        if gone:
            print(f"[cảnh báo] topic_analysis: thiếu tệp bản lưu {gone} — bỏ khỏi chỉ mục.")
            _delete_ids(index, gone)
            _write_index(index)
        return sorted([m for m in metas if m["analysis_id"] not in gone], key=lambda m: m.get("tao_luc", ""), reverse=True)


def get_meta(analysis_id: str) -> Optional[dict]:
    return _read_index()["muc"].get(analysis_id)


def load(analysis_id: str):
    """-> (result, ai_config, meta) hoặc None nếu thiếu/hỏng (bản hỏng bị gỡ khỏi chỉ mục)."""
    with _lock:
        meta = get_meta(analysis_id)
        if meta is None:
            return None
        try:
            with gzip.open(_blob_path(analysis_id), "rt", encoding="utf-8") as f:
                data = json.load(f)
            return data["result"], data.get("ai_config") or {}, meta
        except Exception:
            traceback.print_exc()
            print(f"[cảnh báo] topic_analysis: bản lưu {analysis_id} hỏng — bỏ khỏi chỉ mục.")
            index = _read_index()
            _delete_ids(index, [analysis_id])
            _write_index(index)
            return None


def validate(meta: dict, path: Optional[str], so_dong: Optional[int] = None) -> str:
    """Tính lại trang_thai theo file hiện có (ghi lại nếu đổi)."""
    if meta.get("trang_thai") == "da_loc":
        return "da_loc"
    fp = meta.get("dau_van_tay") or {}
    ok = bool(path) and os.path.isfile(path)
    if ok and fp.get("kich_thuoc_file") is not None:
        ok = os.path.getsize(path) == fp["kich_thuoc_file"]
    if ok and so_dong is not None and fp.get("so_dong") is not None:
        ok = int(so_dong) == int(fp["so_dong"])
    trang_thai = "con_hieu_luc" if ok and meta.get("trang_thai") != "file_doi" else "file_doi"
    if trang_thai != meta.get("trang_thai"):
        _set(meta["analysis_id"], trang_thai=trang_thai)
        meta["trang_thai"] = trang_thai
    return trang_thai


def _set(analysis_id: str, **fields) -> None:
    with _lock:
        index = _read_index()
        if analysis_id in index["muc"]:
            index["muc"][analysis_id].update(fields)
            _write_index(index)


def find_reusable(stored_filename: str, cfg: dict, path: Optional[str], so_dong: Optional[int] = None,
                  che_do: Optional[str] = None) -> Optional[dict]:
    for meta in list_for(stored_filename):
        if che_do and meta.get("che_do", "tep_cho") != che_do:
            continue
        if not _same_config(meta, cfg):
            continue
        if validate(meta, path, so_dong) == "con_hieu_luc":
            return meta
    return None


def update_translations(analysis_id: Optional[str], result: dict) -> None:
    if not analysis_id:
        return
    with _lock:
        data = load(analysis_id)
        if data is None:
            return
        _, ai_config, _ = data
        size = _write_blob(analysis_id, {**_clean_result(result), "analysis_id": analysis_id}, ai_config)
        _set(analysis_id, dung_luong_byte=size, so_ban_dich=_count_translations(result))


def mark_filtered(analysis_id: Optional[str], chu_de_da_chon, chi_giu_dung: bool, so_dong_sau_loc: int) -> None:
    if analysis_id:
        _set(analysis_id, trang_thai="da_loc", da_loc={
            "luc": _now(), "chu_de_da_chon": sorted(chu_de_da_chon), "chi_giu_dung": bool(chi_giu_dung),
            "so_dong_sau_loc": int(so_dong_sau_loc)})


def mark_stale(stored_filename: str, except_id: Optional[str] = None) -> None:
    with _lock:
        index = _read_index()
        changed = False
        for m in index["muc"].values():
            if (m.get("stored_filename") == stored_filename and m["analysis_id"] != except_id
                    and m.get("trang_thai") == "con_hieu_luc"):
                m["trang_thai"] = "file_doi"
                changed = True
        if changed:
            _write_index(index)


def delete(analysis_id: str) -> bool:
    with _lock:
        index = _read_index()
        if analysis_id not in index["muc"]:
            return False
        _delete_ids(index, [analysis_id])
        _write_index(index)
        return True


def delete_for_file(stored_filename: str) -> int:
    with _lock:
        index = _read_index()
        ids = [aid for aid, m in index["muc"].items() if m.get("stored_filename") == stored_filename]
        if ids:
            _delete_ids(index, ids)
            _write_index(index)
        return len(ids)
