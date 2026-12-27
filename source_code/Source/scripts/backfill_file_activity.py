"""
Điền trường "tep" còn thiếu trong nhật ký và dựng lại data/file_activity.json.

Chạy lại nhiều lần cho cùng kết quả. File nhật ký được sao lưu thành .bak-<thời gian> trước khi ghi.

  python scripts/backfill_file_activity.py
  python scripts/backfill_file_activity.py --log ... --registry ... --activity ...
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))

from core import action_log as alog

DOI_FILE = {"upload", "add_local_dataset", "reuse_uploaded_file", "finalize_mapping", "mo_phong_dataset",
            "xac_nhan_dataset"}


def _ts(s: str | None) -> str:
    return (s or "")[:19]


def _resolve(ten: str | None, at: str, registry: dict) -> str | None:
    """tên gốc -> stored_filename: khớp ten_goc; trùng tên thì chọn bản them_luc gần nhất không muộn hơn dòng log."""
    if not ten:
        return None
    cands = [(m.get("them_luc") or "", sf) for sf, m in registry.items()
             if m.get("ten_goc") == ten or (m.get("ten_goc") or "").startswith(ten + " (")]
    if not cands:
        return None
    before = [c for c in cands if _ts(c[0]) <= _ts(at)]
    return max(before or cands)[1]


def backfill(entries: list[dict], registry: dict) -> tuple[list[dict], int, int]:
    current: dict = {}
    filled = unresolved = 0
    for e in sorted(entries, key=lambda x: x.get("thoi_gian", "")):
        sid, act, ct = e.get("session_id"), e.get("hanh_dong"), e.get("chi_tiet") or {}
        if e.get("tep"):
            if act in DOI_FILE:
                current[sid] = {k: v for k, v in e["tep"].items() if k != "suy_ra"}
            continue
        if act in DOI_FILE:
            ten = ct.get("ten_file") or ct.get("ten_goc")
            sf = ct.get("stored_filename") or _resolve(ten, e.get("thoi_gian"), registry)
            current[sid] = ({"stored_filename": sf, "ten_goc": (registry.get(sf) or {}).get("ten_goc") or ten,
                             "so_dong": ct.get("so_dong")} if sf else None)
        if act in alog.ACTIONS_THEO_FILE or act in ("xoa_dataset", "khoi_phuc_dataset"):
            tep = current.get(sid)
            if act in ("xoa_dataset", "khoi_phuc_dataset") and ct.get("stored_filename"):
                tep = {"stored_filename": ct["stored_filename"], "ten_goc": ct.get("ten_goc")}
            if tep:
                e["tep"] = {**tep, "suy_ra": True}
                filled += 1
            else:
                e["tep"] = None
                unresolved += 1
        elif "tep" not in e:
            e["tep"] = None
    return entries, filled, unresolved


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--log", default=alog.LOG_PATH)
    ap.add_argument("--registry", default=os.path.join(ROOT, "data", "uploaded_files_registry.json"))
    ap.add_argument("--activity", default=alog.ACTIVITY_PATH)
    a = ap.parse_args(argv)
    if not os.path.exists(a.log):
        print(f"Không có nhật ký: {a.log}")
        return 0
    with open(a.log, encoding="utf-8") as f:
        entries = json.load(f)
    registry = {}
    if os.path.exists(a.registry):
        with open(a.registry, encoding="utf-8") as f:
            registry = json.load(f)
    before = json.dumps(entries, ensure_ascii=False, sort_keys=True)
    entries, filled, unresolved = backfill(entries, registry)
    if json.dumps(entries, ensure_ascii=False, sort_keys=True) != before:
        bak = f"{a.log}.bak-{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        shutil.copy2(a.log, bak)
        alog.LOG_PATH = a.log
        alog._save_log(entries)
        print(f"Đã sao lưu nhật ký cũ: {bak}")
    alog.ACTIVITY_PATH = a.activity
    index = alog.rebuild_file_activity(entries)
    print(f"Đã điền tep (suy ra): {filled} dòng · không suy ra được: {unresolved} dòng · "
          f"chỉ mục: {len(index)} file -> {a.activity}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
