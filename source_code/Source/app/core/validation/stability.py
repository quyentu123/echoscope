"""
Độ ổn định theo seed Louvain (thí nghiệm E5).

Chạy lại phân tích với nhiều seed rồi tính ARI từng cặp phân hoạch, Jaccard tập Lõi của buồng (ghép theo phần giao lớn nhất)
và Spearman điểm cá nhân giữa các lần.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from .. import pipeline_core as pc
from . import metrics as m


def run(df, params: dict | None, seeds: list) -> dict:
    runs = []
    for s in seeds:
        out = pc.run_headless(df, {**(params or {}), "seed": s}, seed=s)
        u = out["user_echo"]
        cores: dict = {}
        for n, c, nhan in zip(u["node"], u["community_id"], u["nhan"]):
            if nhan == "loi":
                cores.setdefault(c, set()).add(n)
        runs.append({"seed": s, "partition": out["partition"], "cores": cores,
                     "diem": dict(zip(u["node"], u["diem_ca_nhan"])),
                     "loi": set(u.loc[u["nhan"] == "loi", "node"])})
    aris, jacs, sps = [], [], []
    for a, b in combinations(runs, 2):
        aris.append(m.ari(a["partition"], b["partition"]))
        for cs in a["cores"].values():
            best = max((m.jaccard(cs, cb) or 0.0 for cb in b["cores"].values()), default=0.0)
            jacs.append(best)
        keys = sorted(set(a["diem"]) & set(b["diem"]), key=str)
        sps.append(m.spearman([a["diem"][k] for k in keys], [b["diem"][k] for k in keys]))
    aris = [x for x in aris if x is not None]
    sps = [x for x in sps if x is not None]
    counts: dict = {}
    for r in runs:
        for n in r["loi"]:
            counts[n] = counts.get(n, 0) + 1
    stable = sum(1 for v in counts.values() if v >= 0.8 * len(runs))
    med_ari = float(np.median(aris)) if aris else None
    return {
        "so_lan_chay": len(runs),
        "ARI_median": med_ari,
        "ARI_q1": float(np.percentile(aris, 25)) if aris else None,
        "ARI_q3": float(np.percentile(aris, 75)) if aris else None,
        "Jaccard_median": float(np.median(jacs)) if jacs else None,
        "Spearman_median": float(np.median(sps)) if sps else None,
        "so_loi_on_dinh": stable,
        "so_loi_tung_xuat_hien": len(counts),
        "canh_bao": ("ARI trung vị < 0,6: phân hoạch Louvain kém ổn định" if med_ari is not None and med_ari < 0.6
                     else None),
    }
