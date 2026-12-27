"""
Bảng tổng hợp cho từng bộ dữ liệu thật, mỗi bộ một dòng với các cột cố định.

Giá trị không tính được là None, lý do ghi trong `ghi_chu`. Ví dụ cây lan truyền có β₁ = 0 nên không có buồng.
"""

from __future__ import annotations

import time

from .. import dataset_simulator as dsim
from .. import pipeline_core as pc
from ..chamber_profile import real_time

COLUMNS = ["dataset", "so_nut", "so_canh", "co_thoi_gian", "co_nhan_phe", "so_cong_dong", "so_buong", "so_dau_hieu",
           "ty_le_nut_loi", "ty_le_nut_bong_bong", "ty_le_nut_canh_buong", "beta1_tong", "p_null_cau_hinh",
           "p_null_bao_toan_cd", "ARI_median", "tuong_quan_phan_cuc", "ghi_chu"]

NGUON_MAC_DINH = [
    ("PolitiSky24", "politisky24", 3000),
    ("Garimella", "garimella", 3000),
    ("MC-Fake", "mcfake", 3000),
    ("PHEME", "pheme", 3000),
    ("Twitter16", "twitter16", 3000),
]


def load_sources(root: str, nguon=None, seed: int = 42) -> list:
    """[(tên, df)] — nguồn thiếu file bị bỏ qua (kèm tên trong danh sách lỗi)."""
    out, loi = [], []
    for ten, key, budget in (nguon or NGUON_MAC_DINH):
        try:
            df = dsim.LOADERS[key](root, budget, {}, seed)
            if len(df):
                out.append((ten, df))
        except Exception as e:
            loi.append(f"{ten}: {e}")
    return out, loi


def report_row(ten: str, df, params=None, seed: int = 42, extra: dict | None = None) -> dict:
    t0 = time.time()
    out = pc.run_headless(df, params, seed=seed)
    s = out["summary"]
    u = out["user_echo"]
    n = max(1, len(u))
    cls = out["classification"]
    _, real = real_time(df)
    co_phe = bool(out["topic_meta"].get("so_phe", {}).get("label") or out["topic_meta"].get("so_phe", {}).get("stance"))
    beta_tong = sum(c.get("betti_1", 0) for c in cls.values())
    notes = []
    if not s["so_echo_chamber"]:
        p5 = float((u["P5"] == 1).mean()) if len(u) else 0.0
        if beta_tong == 0:
            notes.append("β₁ = 0 ở mọi cộng đồng (cấu trúc cây/thác lan truyền) ⇒ không có buồng — đúng định nghĩa, không phải lỗi")
        else:
            notes.append(f"không có buồng; {p5:.0%} người nằm trên vòng (P5 = 1)")
    if s["huong_canh"].get("ghi_chu"):
        notes.append(s["huong_canh"]["ghi_chu"])
    row = {"dataset": ten, "so_nut": s["graph_stats"]["so_dinh"], "so_canh": s["graph_stats"]["so_canh"],
           "co_thoi_gian": bool(real), "co_nhan_phe": co_phe, "so_cong_dong": s["so_cong_dong"],
           "so_buong": s["so_echo_chamber"], "so_dau_hieu": s.get("so_dau_hieu", 0),
           "ty_le_nut_loi": round(s["so_loi"] / n, 4),
           "ty_le_nut_bong_bong": round(s["so_bong_bong"] / n, 4),
           "ty_le_nut_canh_buong": round(s["so_canh_buong"] / n, 4), "beta1_tong": int(beta_tong),
           "p_null_cau_hinh": None, "p_null_bao_toan_cd": None, "ARI_median": None, "tuong_quan_phan_cuc": None,
           "thoi_gian_giay": round(time.time() - t0, 2)}
    row.update(extra or {})
    row["ghi_chu"] = "; ".join(notes + ([row["ghi_chu"]] if row.get("ghi_chu") else [])) or None
    return row
