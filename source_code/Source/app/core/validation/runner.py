"""
Chạy các thí nghiệm và ghi kết quả vào data/validation/<YYYYMMDD_HHMMSS_seed>/ (config.json, results.json, tables/*.csv,
report.md).

E1 chọn tham số trên dữ liệu tổng hợp rồi lưu vào data/echo_params.json cho E2–E8, trừ khi dong_bang=False.
Cùng seed và cùng tham số cho cùng kết quả.
"""

from __future__ import annotations

import itertools
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd

from .. import echo_params as ep
from . import baselines as bl
from . import metrics as m
from . import scenarios as sc

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT_ROOT = os.path.join(BASE_DIR, "data", "validation")
ROOT_DATA = r"C:\dataset_echochamber"

KB_BUONG = ("S1", "S4", "S7", "S8")
KB_BAY = ("S2", "S3", "S5", "S6")
SAN_MAC_DINH = {f"san_{x}": ep.DEFAULTS[f"san_{x}"] for x in ("P1", "P2", "P3", "P4", "P6")}
BIEN_THE_E3 = [("M2", "M2", ()), ("M2-P5", "M2-P5", ()), ("bo_P1", "M2", ("P1",)), ("bo_P2", "M2", ("P2",)),
               ("bo_P3", "M2", ("P3",)), ("bo_P4", "M2", ("P4",)), ("bo_P5", "M2", ("P5",)),
               ("bo_P6", "M2", ("P6",)), ("bo_C6", "M2", ("C6",))]


def _grid(nhanh: bool) -> list:
    if nhanh:
        return [{"phan_vi": 70, "k_dat": k, "rho": 0.5, **SAN_MAC_DINH} for k in (2, 3)]
    out = []
    for q, lv, k, rho in itertools.product((60, 70, 80), (-0.1, 0.0, 0.1), (2, 3, 4), (0.4, 0.5, 0.6)):
        san = {key: round(min(1.0, max(0.0, v + lv)), 2) for key, v in SAN_MAC_DINH.items()}
        out.append({"phan_vi": q, "k_dat": k, "rho": rho, **san})
    return out


def _truth(s):
    return {n for n, v in s.nhan_dung.items() if v["loai"] == "loi"}


def _score(pred: pd.DataFrame, s) -> dict:
    nodes = set(pred["nut"])
    truth = _truth(s) & nodes
    pos = set(pred.loc[pred["du_doan"], "nut"])
    r = m.prf(pos, truth)
    neg = nodes - truth
    r["fpr"] = len(pos - truth) / len(neg) if neg else 0.0
    ch = m.match_chambers(bl.predicted_chambers(pred), {k: v & nodes for k, v in s.buong_dung.items()})
    r.update(f1_buong=ch["f1"], so_buong_du_doan=ch["so_du_doan"], so_buong_that=ch["so_that"])
    return r


def _job_e1(args):
    name, seed, grid, base = args
    s = sc.generate(name, seed)
    prep = bl.prepare(s.df, base, seed)
    rows = []
    for gi, g in enumerate(grid):
        r = _score(bl.predict_from(prep, "M2", {**base, **g}), s)
        rows.append({"kich_ban": name, "seed": seed, "luoi": gi, **{k: r[k] for k in ("f1", "precision", "recall",
                                                                                     "fpr", "f1_buong")}})
    return rows


def _job_e23(args):
    name, seed, params = args
    s = sc.generate(name, seed)
    prep = bl.prepare(s.df, params, seed)
    rows2, rows3 = [], []
    sig = bl.signal_stats(prep, params, s.buong_dung)
    for meth in bl.PHUONG_PHAP:
        r = _score(bl.predict_from(prep, meth, params), s)
        extra = {}
        if meth == "M2":
            extra = {"so_cd_dau_hieu": sig["so_cd_dau_hieu"], "so_nguoi_trong_cd_dau_hieu": sig["so_nguoi_trong_cd_dau_hieu"],
                     "so_buong_that_ha_dau_hieu": sum(1 for v in sig["trang_thai_buong_that"].values() if v == "dau_hieu")}
        rows2.append({"kich_ban": name, "seed": seed, "phuong_phap": meth, **r, **extra})
    for ten, meth, bo in BIEN_THE_E3:
        r = _score(bl.predict_from(prep, meth, params, bo), s)
        rows3.append({"kich_ban": name, "seed": seed, "bien_the": ten, "f1": r["f1"], "fp": r["fp"],
                      "fpr": r["fpr"]})
    return rows2, rows3


def _map(fn, jobs, workers):
    if workers <= 1 or len(jobs) < 4:
        return [fn(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, jobs))


def e1(seed: int, nhanh: bool, workers: int, log) -> dict:
    n_seed = 2 if nhanh else 20
    seeds = [seed * 1000 + i for i in range(n_seed)]
    grid = _grid(nhanh)
    base = {"dung_phan_vi": True}
    jobs = [(name, s, grid, base) for name in sc.TEN for s in seeds]
    log(f"E1: {len(jobs)} lần sinh × {len(grid)} bộ tham số")
    rows = [r for part in _map(_job_e1, jobs, workers) for r in part]
    df = pd.DataFrame(rows).sort_values(["kich_ban", "seed", "luoi"], kind="stable")
    half = set(seeds[: max(1, n_seed // 2)])
    df["tap"] = np.where(df["seed"].isin(half), "chon", "kiem")
    summ = []
    for gi, g in enumerate(grid):
        sub = df[df["luoi"] == gi]
        tr = sub[sub["tap"] == "chon"]
        te = sub[sub["tap"] == "kiem"]
        summ.append({"luoi": gi, **g,
                     "f1_chon": m.safe_mean(tr[tr["kich_ban"].isin(KB_BUONG)]["f1"]),
                     "f1_kiem": m.safe_mean(te[te["kich_ban"].isin(KB_BUONG)]["f1"]),
                     "fpr_bay_chon": m.safe_mean(tr[tr["kich_ban"].isin(("S2", "S3"))]["fpr"]),
                     "fpr_bay_kiem": m.safe_mean(te[te["kich_ban"].isin(("S2", "S3"))]["fpr"])})
    sdf = pd.DataFrame(summ)
    ok = sdf[sdf["fpr_bay_chon"].fillna(0) <= 0.05]
    pool = ok if len(ok) else sdf
    default_dist = (pool["phan_vi"] - 70).abs() + (pool["k_dat"] - 3).abs() + (pool["rho"] - 0.5).abs() * 10
    best = pool.assign(_d=default_dist).sort_values(["f1_chon", "_d"], ascending=[False, True], kind="stable").iloc[0]
    chosen = {k: type(v)(best[k]) for k, v in grid[0].items()}
    return {"bang_luoi": sdf, "chi_tiet": df, "chon": chosen,
            "f1_chon": float(best["f1_chon"]), "f1_kiem": None if pd.isna(best["f1_kiem"]) else float(best["f1_kiem"]),
            "rang_buoc_dat": bool(len(ok))}


def e23(seed: int, nhanh: bool, workers: int, params: dict, log):
    n_seed = 2 if nhanh else 10
    seeds = [seed * 1000 + 500 + i for i in range(n_seed)]
    jobs = [(name, s, params) for name in sc.TEN for s in seeds]
    log(f"E2/E3: {len(jobs)} lần sinh × {len(bl.PHUONG_PHAP)} phương pháp")
    res = _map(_job_e23, jobs, workers)
    d2 = pd.DataFrame([r for a, _ in res for r in a]).sort_values(["kich_ban", "phuong_phap", "seed"], kind="stable")
    d3 = pd.DataFrame([r for _, b in res for r in b]).sort_values(["kich_ban", "bien_the", "seed"], kind="stable")
    t2 = []
    for (kb, meth), g in d2.groupby(["kich_ban", "phuong_phap"], sort=True):
        lo, hi = m.bootstrap_ci(g["f1"].tolist(), seed=seed)
        t2.append({"kich_ban": kb, "phuong_phap": meth, "f1": g["f1"].mean(), "f1_ci_thap": lo, "f1_ci_cao": hi,
                   "precision": g["precision"].mean(), "recall": g["recall"].mean(), "fp_tb": g["fp"].mean(),
                   "f1_buong": g["f1_buong"].mean(), "so_buong_du_doan_tb": g["so_buong_du_doan"].mean(),
                   "so_buong_that": g["so_buong_that"].iloc[0],
                   **({"so_cd_dau_hieu_tb": g["so_cd_dau_hieu"].mean(),
                       "so_nguoi_trong_cd_dau_hieu_tb": g["so_nguoi_trong_cd_dau_hieu"].mean(),
                       "so_buong_that_ha_dau_hieu_tb": g["so_buong_that_ha_dau_hieu"].mean()}
                      if meth == "M2" and "so_cd_dau_hieu" in g.columns else {})})
    t2 = pd.DataFrame(t2)
    t3 = []
    for (kb, bt), g in d3.groupby(["kich_ban", "bien_the"], sort=True):
        t3.append({"kich_ban": kb, "bien_the": bt, "f1": g["f1"].mean(), "fp_tb": g["fp"].mean()})
    t3 = pd.DataFrame(t3)
    base = t3[t3["bien_the"] == "M2"].set_index("kich_ban")["f1"]
    t3["delta_f1"] = [r.f1 - base.get(r.kich_ban, np.nan) for r in t3.itertuples()]
    return t2, t3, d2


def e4_one(df, params, seed: int, n_null: int, log=None) -> dict:
    """Kiểm định null cho một dataset: số buồng, β₁ tổng, tỉ lệ nút lõi."""
    from .. import pipeline_core as pc
    from . import null_models as nm
    real = pc.run_headless(df, params, seed=seed)

    def stats(out):
        u = out["user_echo"]
        return {"so_buong": out["summary"]["so_echo_chamber"],
                "beta1_tong": sum(c.get("betti_1", 0) for c in out["classification"].values()),
                "ty_le_loi": float((u["nhan"] == "loi").mean()) if len(u) else 0.0}
    st_real = stats(real)
    out = {"thuc": st_real}
    for ten, make in (("cau_hinh", lambda i: nm.configuration_null(real["graph"], seed + i)),
                      ("bao_toan_cd", lambda i: nm.community_preserving_null(real["graph"], real["partition"], seed + i))):
        vals = []
        for i in range(n_null):
            h = make(i)
            vals.append(stats(pc.run_headless(nm.null_dataframe(real["df_annot"], h), params, seed=seed)))
        out[ten] = {k: {"tb": m.safe_mean([v[k] for v in vals]),
                        "dlc": float(np.std([v[k] for v in vals])) if vals else None,
                        "p": m.empirical_p(st_real[k], [v[k] for v in vals])} for k in st_real}
        if log:
            log(f"  đối chứng {ten}: {n_null} mẫu")
    return out


def e8_one(df, params, seed) -> dict:
    """So cộng đồng phe 'fake' với 'real': tỉ lệ nút lõi, β₁."""
    from .. import pipeline_core as pc
    from ..chamber_profile import build_community_topics
    out = pc.run_headless(df, params, seed=seed)
    topics = build_community_topics(out["df_annot"], out["partition"], out["params_dung"])
    u = out["user_echo"]
    loi = u.groupby("community_id")["nhan"].apply(lambda s: float((s == "loi").mean())).to_dict()
    grp = {"fake": {"loi": [], "b1": []}, "real": {"loi": [], "b1": []}}
    for cid, c in out["classification"].items():
        t = topics.get(cid) or {}
        if t.get("loai_phe") == "label" and t.get("phe_chu") in grp:
            grp[t["phe_chu"]]["loi"].append(loi.get(cid, 0.0))
            grp[t["phe_chu"]]["b1"].append(c.get("betti_1", 0))
    res = {"n_fake": len(grp["fake"]["loi"]), "n_real": len(grp["real"]["loi"])}
    for key in ("loi", "b1"):
        mw = m.mann_whitney(grp["fake"][key], grp["real"][key])
        res[f"{key}_fake_tb"] = m.safe_mean(grp["fake"][key])
        res[f"{key}_real_tb"] = m.safe_mean(grp["real"][key])
        res[f"{key}_p"] = mw["p"]
        res[f"{key}_cliffs_delta"] = m.cliffs_delta(grp["fake"][key], grp["real"][key])
    if res["n_fake"] < 2 or res["n_real"] < 2:
        res["ket_luan"] = "Chưa đủ cộng đồng mỗi phe để so sánh."
    elif res["loi_p"] is not None and res["loi_p"] < 0.05:
        res["ket_luan"] = "Có khác biệt về tỉ lệ nút lõi giữa cộng đồng tin giả và tin thật (p < 0,05)."
    else:
        res["ket_luan"] = "Không thấy khác biệt có ý nghĩa thống kê giữa cộng đồng tin giả và tin thật."
    return res


def run(exps: list, seed: int = 7, nhanh: bool = False, root: str = ROOT_DATA, out_root: str | None = None,
        dong_bang: bool = True, workers: int | None = None, log=print) -> str:
    t_start = time.time()
    workers = workers if workers is not None else min(4, os.cpu_count() or 1)
    run_id = f"{datetime.now():%Y%m%d_%H%M%S}_{seed}"
    out_dir = os.path.join(out_root or OUT_ROOT, run_id)
    tables = os.path.join(out_dir, "tables")
    os.makedirs(tables, exist_ok=True)
    results: dict = {"run_id": run_id, "thi_nghiem": exps}
    exps = [e.upper() for e in exps]

    if "E1" in exps:
        r1 = e1(seed, nhanh, workers, log)
        r1["bang_luoi"].to_csv(os.path.join(tables, "e1_grid.csv"), index=False, encoding="utf-8-sig")
        results["e1"] = {"chon": r1["chon"], "f1_chon": r1["f1_chon"], "f1_kiem": r1["f1_kiem"],
                         "rang_buoc_fpr_dat": r1["rang_buoc_dat"], "so_bo_tham_so": len(r1["bang_luoi"])}
        if dong_bang:
            ep.save_params(r1["chon"])
            results["e1"]["da_dong_bang"] = ep.PARAMS_PATH
        log(f"E1 chọn: {r1['chon']} (F1 chọn {r1['f1_chon']:.3f})")
    params = ep.get_params()

    if "E2" in exps or "E3" in exps:
        t2, t3, _ = e23(seed, nhanh, workers, params, log)
        if "E2" in exps:
            t2.to_csv(os.path.join(tables, "e2_prf.csv"), index=False, encoding="utf-8-sig")
            mean_f1 = t2[t2["kich_ban"].isin(KB_BUONG)].groupby("phuong_phap")["f1"].mean().to_dict()
            fp_bay = t2[t2["kich_ban"].isin(KB_BAY)].groupby("phuong_phap")["fp_tb"].mean().to_dict()
            m2 = mean_f1.get("M2", 0)
            results["e2"] = {"f1_tb_kich_ban_co_buong": mean_f1, "fp_tb_kich_ban_bay": fp_bay,
                             "m2_khong_kem_baseline": all(m2 >= v - 1e-9 for k, v in mean_f1.items()
                                                          if k.startswith("B")),
                             "bang": t2.to_dict("records")}
        if "E3" in exps:
            t3.to_csv(os.path.join(tables, "e3_ablation.csv"), index=False, encoding="utf-8-sig")
            results["e3"] = {"bang": t3.to_dict("records")}

    if "E9" in exps:
        from . import method_bench as mb
        log("E9: so sánh với phương pháp trong nghiên cứu")
        r9 = mb.run("nhanh" if nhanh else "day_du", "bai_bao", seed=seed, params=params,
                    on_progress=lambda t, f=None: None)
        pd.DataFrame(r9["tong"]).to_csv(os.path.join(tables, "e9_methods.csv"), index=False, encoding="utf-8-sig")
        pd.DataFrame(r9["theo_kich_ban"]).to_csv(os.path.join(tables, "e9_methods_by_scenario.csv"), index=False,
                                                 encoding="utf-8-sig")
        results["e9"] = {"tong": r9["tong"], "bang": r9["theo_kich_ban"], "nhan_xet": r9["nhan_xet"],
                         "nguong_chon": r9["nguong_chon"]}

    real_sets = None
    if any(e in exps for e in ("E4", "E5", "E6", "E7", "E8")):
        from . import dataset_report as dr
        budget_scale = 0.3 if nhanh else 1.0
        nguon = [(t, k, max(300, int(b * budget_scale))) for t, k, b in dr.NGUON_MAC_DINH]
        real_sets, loi = dr.load_sources(root, nguon, seed)
        results["nguon_loi"] = loi
        syn = sc.generate("S1", seed)
        all_sets = [("Tổng hợp S1", syn.df)] + real_sets
    report_extra: dict = {}

    if "E4" in exps:
        rows = []
        n_syn, n_real = (20, 10) if nhanh else (200, 50)
        for ten, df in all_sets:
            log(f"E4: {ten}")
            r = e4_one(df, params, seed, n_syn if ten.startswith("Tổng hợp") else n_real, log)
            for model in ("cau_hinh", "bao_toan_cd"):
                for k, v in r[model].items():
                    rows.append({"dataset": ten, "mo_hinh": model, "thong_ke": k, "thuc": r["thuc"][k],
                                 "null_tb": v["tb"], "null_dlc": v["dlc"], "p": v["p"]})
        t4 = pd.DataFrame(rows)
        t4["p_bh"] = m.bh(t4["p"].tolist())
        t4.to_csv(os.path.join(tables, "e4_null.csv"), index=False, encoding="utf-8-sig")
        results["e4"] = {"bang": t4.to_dict("records")}
        for ten in t4["dataset"].unique():
            sub = t4[(t4["dataset"] == ten) & (t4["thong_ke"] == "beta1_tong")]
            report_extra.setdefault(ten, {})
            for model, col in (("cau_hinh", "p_null_cau_hinh"), ("bao_toan_cd", "p_null_bao_toan_cd")):
                v = sub[sub["mo_hinh"] == model]["p_bh"]
                report_extra[ten][col] = None if v.empty or pd.isna(v.iloc[0]) else round(float(v.iloc[0]), 4)

    if "E5" in exps:
        from . import stability as stab
        rows = []
        n = 5 if nhanh else 30
        for ten, df in all_sets:
            log(f"E5: {ten}")
            r = stab.run(df, params, [seed * 100 + i for i in range(n)])
            rows.append({"dataset": ten, **r})
            report_extra.setdefault(ten, {})["ARI_median"] = None if r["ARI_median"] is None else round(r["ARI_median"], 4)
        t5 = pd.DataFrame(rows)
        t5.to_csv(os.path.join(tables, "e5_stability.csv"), index=False, encoding="utf-8-sig")
        results["e5"] = {"bang": t5.to_dict("records")}

    if "E6" in exps:
        from . import temporal as tmp
        rows = [{"dataset": ten, **tmp.run(df, params, seed)} for ten, df in all_sets]
        pd.DataFrame(rows).to_csv(os.path.join(tables, "e6_temporal.csv"), index=False, encoding="utf-8-sig")
        results["e6"] = {"bang": rows}

    if "E7" in exps:
        from . import polarization as pol
        rows = []
        for ten, df in all_sets:
            r = pol.run(df, params, seed, n_boot=200 if nhanh else 1000)
            r.pop("chi_tiet", None)
            rows.append({"dataset": ten, **r})
            if r.get("spearman_co_lap") is not None:
                report_extra.setdefault(ten, {})["tuong_quan_phan_cuc"] = round(r["spearman_co_lap"], 4)
        pd.DataFrame(rows).to_csv(os.path.join(tables, "e7_polarization.csv"), index=False, encoding="utf-8-sig")
        results["e7"] = {"bang": rows}

    if "E8" in exps:
        rows = [{"dataset": ten, **e8_one(df, params, seed)} for ten, df in all_sets
                if df["label"].nunique() >= 2]
        pd.DataFrame(rows).to_csv(os.path.join(tables, "e8_fake_vs_real.csv"), index=False, encoding="utf-8-sig")
        results["e8"] = {"bang": rows}

    if real_sets is not None:
        from . import dataset_report as dr
        rows = [dr.report_row(ten, df, params, seed, report_extra.get(ten)) for ten, df in all_sets]
        rep = pd.DataFrame(rows)
        rep[dr.COLUMNS + ["thoi_gian_giay"]].to_csv(os.path.join(tables, "bao_cao_dataset.csv"), index=False,
                                                     encoding="utf-8-sig")
        results["bao_cao_dataset"] = rows

    config = _config(seed, nhanh, params, exps)
    results["thoi_gian_giay"] = round(time.time() - t_start, 1)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(_clean(results), f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write(_report_md(results, config))
    log(f"Xong: {out_dir} ({results['thoi_gian_giay']} giây)")
    return out_dir


def _config(seed, nhanh, params, exps) -> dict:
    import networkx
    import scipy
    import sklearn
    return {"seed": seed, "nhanh": nhanh, "thi_nghiem": exps, "tham_so": params,
            "params_hash": ep.params_hash(params), "python": platform.python_version(),
            "thu_vien": {"networkx": networkx.__version__, "pandas": pd.__version__, "numpy": np.__version__,
                         "scikit-learn": sklearn.__version__, "scipy": scipy.__version__},
            "thoi_diem": datetime.now().isoformat(timespec="seconds")}


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if f != f else f
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _fmt(v):
    if v is None or (isinstance(v, float) and v != v):
        return "—"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def _md_table(rows: list, cols: list) -> str:
    if not rows:
        return "_(không có dữ liệu)_\n"
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "".join("| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |\n" for r in rows)


def _report_md(res: dict, cfg: dict) -> str:
    out = [f"# Báo cáo kiểm chứng {res['run_id']}\n",
           f"Seed {cfg['seed']} · tham số `{cfg['params_hash']}` · {'chế độ nhanh' if cfg['nhanh'] else 'đầy đủ'} · "
           f"{res.get('thoi_gian_giay')} giây\n"]
    if "e1" in res:
        e = res["e1"]
        out.append("## E1 — Hiệu chỉnh ngưỡng (dữ liệu tổng hợp)\n")
        out.append(f"Bộ chọn: `{json.dumps(e['chon'], ensure_ascii=False)}` — F1 tập chọn {_fmt(e['f1_chon'])}, "
                   f"tập kiểm {_fmt(e['f1_kiem'])}; ràng buộc FPR ≤ 0,05 trên S2/S3: "
                   f"{'đạt' if e['rang_buoc_fpr_dat'] else 'KHÔNG đạt (chọn bộ F1 cao nhất)'}.\n")
    if "e2" in res:
        out.append("## E2 — Độ chính xác (F1 mức nút, trung bình theo hạt giống)\n")
        out.append(_md_table(res["e2"]["bang"], ["kich_ban", "phuong_phap", "f1", "f1_ci_thap", "f1_ci_cao",
                                                  "precision", "recall", "fp_tb", "f1_buong"]))
        sig = [r for r in res["e2"]["bang"] if r.get("phuong_phap") == "M2" and r.get("so_cd_dau_hieu_tb") is not None]
        if sig:
            out.append("\n### Cộng đồng có dấu hiệu buồng (M2, không phải buồng — không tính vào F1)\n")
            out.append(_md_table(sig, ["kich_ban", "so_cd_dau_hieu_tb", "so_nguoi_trong_cd_dau_hieu_tb",
                                       "so_buong_that_ha_dau_hieu_tb"]))
        ok = res["e2"]["m2_khong_kem_baseline"]
        out.append(f"\nM2 {'không kém' if ok else 'KÉM HƠN ít nhất một'} phương pháp đối chứng về F1 trung bình trên kịch bản có buồng.\n")
    if "e3" in res:
        out.append("## E3 — Thử bỏ thành phần (ΔF1 so với M2)\n")
        out.append(_md_table(res["e3"]["bang"], ["kich_ban", "bien_the", "f1", "delta_f1", "fp_tb"]))
    if "e4" in res:
        out.append("## E4 — Kiểm định mô hình ngẫu nhiên đối chứng (p thực nghiệm, hiệu chỉnh BH)\n")
        out.append(_md_table(res["e4"]["bang"], ["dataset", "mo_hinh", "thong_ke", "thuc", "null_tb", "p", "p_bh"]))
    for key, title, cols in (("e5", "E5 — Độ ổn định theo hạt giống Louvain",
                              ["dataset", "so_lan_chay", "ARI_median", "Jaccard_median", "Spearman_median",
                               "so_loi_on_dinh", "canh_bao"]),
                             ("e6", "E6 — Dự đoán theo thời gian",
                              ["dataset", "bo_qua", "n_loi", "n_khac", "AUC", "p", "cliffs_delta", "ghi_chu"]),
                             ("e7", "E7 — Đồng thuận phân cực",
                              ["dataset", "bo_qua", "so_cong_dong", "spearman_co_lap", "ci_co_lap", "spearman_betti1"]),
                             ("e8", "E8 — Tin giả và tin thật",
                              ["dataset", "n_fake", "n_real", "loi_fake_tb", "loi_real_tb", "loi_p",
                               "loi_cliffs_delta", "ket_luan"])):
        if key in res:
            out.append(f"## {title}\n")
            out.append(_md_table(res[key]["bang"], cols))
    if "e9" in res:
        out.append("## E9 — So sánh với phương pháp trong nghiên cứu (ngưỡng theo bài báo)\n")
        out.append(_md_table(res["e9"]["tong"], ["pp", "ten", "ap_dung", "f1_tb", "f1_buong_tb", "fp_bay_tb",
                                                  "ty_le_ria_s4", "thoi_gian_tb", "ly_do"]))
        out.append("\n" + "".join(f"- {s}\n" for s in res["e9"]["nhan_xet"]))
    if "bao_cao_dataset" in res:
        from .dataset_report import COLUMNS
        out.append("## Báo cáo theo bộ dữ liệu\n")
        out.append(_md_table(res["bao_cao_dataset"], COLUMNS))
        out.append("\n## Cộng đồng có dấu hiệu buồng\n")
        out.append("Thông tin theo dõi, không phải phát hiện buồng.\n")
        out.append(_md_table(res["bao_cao_dataset"], ["dataset", "so_cong_dong", "so_buong", "so_dau_hieu"]))
    return "\n".join(out)


def latest_run(out_root: str | None = None) -> str | None:
    root = out_root or OUT_ROOT
    try:
        runs = sorted(d for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "results.json")))
    except OSError:
        return None
    return os.path.join(root, runs[-1]) if runs else None
