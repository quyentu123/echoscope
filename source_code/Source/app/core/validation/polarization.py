"""
So kết quả với điểm phân cực kiểu Garimella (thí nghiệm E7).

Điểm của một cộng đồng: đi ngẫu nhiên (vô hướng, tối đa `do_dai` bước) từ thành viên có lập trường, lấy tỉ lệ dừng ở người
cùng lập trường trừ tỉ lệ khác lập trường (−1 đến 1).
So với P3 trung bình và β₁ của cộng đồng bằng Spearman kèm khoảng tin cậy bootstrap.
"""

from __future__ import annotations

import random

import numpy as np

from .. import pipeline_core as pc
from . import metrics as m


def _stance(g, df):
    out = {}
    for col_n, col_s in (("source", "source_stance"), ("target", "target_stance")):
        if col_s in df.columns:
            for n, s in zip(df[col_n], df[col_s]):
                if isinstance(s, str) and s and n not in out:
                    out[n] = s
    return out


def run(df, params: dict | None = None, seed: int = 42, n_walk: int = 200, do_dai: int = 10,
        n_boot: int = 1000) -> dict:
    if "source_stance" not in df.columns and "target_stance" not in df.columns:
        return {"bo_qua": "khong_co_nhan_phe"}
    out = pc.run_headless(df, params, seed=seed)
    g, part, cls = out["graph"], out["partition"], out["classification"]
    u = out["user_echo"]
    stance = _stance(g, df)
    ug = g.to_undirected()
    rnd = random.Random(seed)
    rows = []
    p3 = dict(zip(u["node"], u["P3"]))
    for cid, c in cls.items():
        mem = [n for n, cc in part.items() if cc == cid and n in stance]
        if len(mem) < 3:
            continue
        same = diff = 0
        for _ in range(n_walk):
            start = rnd.choice(mem)
            v = start
            for _ in range(do_dai):
                nb = list(ug.neighbors(v))
                if not nb:
                    break
                v = rnd.choice(nb)
            if v in stance and v != start:
                if stance[v] == stance[start]:
                    same += 1
                else:
                    diff += 1
        if same + diff == 0:
            continue
        rows.append({"community_id": cid, "phan_cuc": (same - diff) / (same + diff),
                     "co_lap": m.safe_mean([p3.get(n) for n in mem]), "betti_1": c.get("betti_1")})
    if len(rows) < 3:
        return {"bo_qua": "it_cong_dong", "so_cong_dong": len(rows)}
    pc_vals = [r["phan_cuc"] for r in rows]

    def corr_ci(key):
        other = [r[key] for r in rows]
        rho = m.spearman(pc_vals, other)
        rng = np.random.default_rng(seed)
        boots = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(rows), len(rows))
            b = m.spearman([pc_vals[i] for i in idx], [other[i] for i in idx])
            if b is not None:
                boots.append(b)
        ci = (round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)) if boots else (None, None)
        return (None if rho is None else round(rho, 4)), ci

    r1, ci1 = corr_ci("co_lap")
    r2, ci2 = corr_ci("betti_1")
    return {"so_cong_dong": len(rows), "spearman_co_lap": r1, "ci_co_lap": ci1,
            "spearman_betti1": r2, "ci_betti1": ci2, "chi_tiet": rows}
