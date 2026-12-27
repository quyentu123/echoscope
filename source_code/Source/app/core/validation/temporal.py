"""
Hiệu lực dự đoán theo thời gian (thí nghiệm E6), chỉ chạy khi dữ liệu có thời gian thật.

Chia 70/30 theo thời gian và gán nhãn trên phần đầu. Ở phần sau đo tỉ lệ tương tác nội bộ của từng người, rồi so người Lõi
với người khác (AUC, Mann–Whitney, Cliff's δ).
"""

from __future__ import annotations

from .. import pipeline_core as pc
from ..chamber_profile import real_time
from . import metrics as m


def run(df, params: dict | None = None, seed: int = 42, ty_le_dau: float = 0.7) -> dict:
    t, real = real_time(df)
    if t is None or not real:
        return {"bo_qua": "khong_co_thoi_gian"}
    d = df.assign(_t=t.values).dropna(subset=["_t"]).sort_values("_t", kind="stable")
    cut = int(len(d) * ty_le_dau)
    first, later = d.iloc[:cut].drop(columns="_t"), d.iloc[cut:]
    out = pc.run_headless(first, params, seed=seed)
    u = out["user_echo"]
    part = out["partition"]
    nhan = dict(zip(u["node"], u["nhan"]))
    share: dict = {}
    for s, tg in zip(later["source"], later["target"]):
        if s == tg or s not in part:
            continue
        a = share.setdefault(s, [0, 0])
        a[0] += int(part.get(tg) == part.get(s))
        a[1] += 1
    vals = {n: c / tot for n, (c, tot) in share.items() if tot >= 2}
    pos = [v for n, v in vals.items() if nhan.get(n) == "loi"]
    neg = [v for n, v in vals.items() if nhan.get(n) in ("ria", "ngoai", "bong_bong", "canh_buong")]
    mw = m.mann_whitney(pos, neg)
    return {"so_dong_dau": len(first), "so_dong_sau": len(later), "n_loi": len(pos), "n_khac": len(neg),
            "ty_le_noi_bo_loi": m.safe_mean(pos), "ty_le_noi_bo_khac": m.safe_mean(neg),
            "AUC": m.auc(pos, neg), "p": mw["p"], "cliffs_delta": m.cliffs_delta(pos, neg),
            "ghi_chu": None if pos else "Không có người Lõi trong phần đầu — không so được."}
