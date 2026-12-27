"""
Các phương pháp so sánh B0–B3 và biến thể M1, M2, M2−P5.

Mọi phương pháp dùng cùng phân hoạch Louvain (cùng seed). `prepare` tính phần chậm một lần (đồ thị, Louvain, homology, chỉ
số cá nhân), đổi ngưỡng hay biến thể chỉ chạy lại `predict_from`.

Giao diện chung: `predict(df, params, method, seed) -> DataFrame[nut, du_doan, buong]`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import echo_detector as ed
from .. import echo_params as ep
from .. import pipeline_core as pc
from .. import user_echo as ue

PHUONG_PHAP = ("B0", "B1", "B2", "B3", "M1", "M2", "M2-P5")
MO_TA = {
    "B0": "Ngẫu nhiên đúng tỉ lệ dương của M2",
    "B1": "Chỉ mật độ: cộng đồng có mật độ > α",
    "B2": "Mật độ + đóng kín: B1 và liên kết ngoài < β",
    "B3": "Đồng nhất nhãn: B2 và điều kiện 5 (tin giả / lập trường)",
    "M1": "Hệ thống cũ: đủ 5 điều kiện nhóm",
    "M2": "Hệ thống mới: 5 điều kiện nhóm + điều kiện 6, người Lõi",
    "M2-P5": "M2 bỏ P5 và điều kiện 4 (thử bỏ đồng điều đường)",
}


def prepare(df: pd.DataFrame, params: dict | None = None, seed: int = 42, partition: dict | None = None) -> dict:
    """Chạy phân tích M2 một lần; giữ những gì cần để gán nhãn lại với tham số khác."""
    out = pc.run_headless(df, {**(params or {}), "che_do_phat_hien": "M2"}, seed=seed,
                          partition_override=partition)
    return {"g": out["graph"], "partition": out["partition"], "metrics": out["community_metrics"],
            "user_raw": out["user_echo"], "seed": seed, "pipeline": out}


def _thresholds(prep, p):
    return ed.compute_percentile_thresholds(prep["metrics"], p["phan_vi"], p["kich_thuoc_toi_thieu_tinh_nguong"])


def relabel(prep: dict, params: dict, bo: tuple = ()) -> tuple[pd.DataFrame, dict]:
    """Gán nhãn lại (bước 4–6 của pipeline) với `params`. `bo`: chỉ số coi như luôn đạt (ablation),
    có thể chứa "C6" (bỏ điều kiện 6)."""
    p = ep.get_params(params)
    th = _thresholds(prep, p)
    cls_cu = ed.classify_echo_chambers(prep["metrics"], th)
    udf = prep["user_raw"]
    if p["che_do_phat_hien"] == "M1":
        udf = ue.minimal_user_table(prep["g"], prep["partition"])
    else:
        udf, _ = ue.apply_thresholds(udf, p)
        drop = [x for x in bo if x in ue.CHI_SO]
        if drop or "P5" in bo:
            udf = udf.copy()
            for x in drop:
                udf[f"dat_{x}"] = [True if v is not None else None for v in udf[f"dat_{x}"]]
            k = int(p["k_dat"])
            p5_free = "P5" in bo or p["che_do_phat_hien"] == "M2_bo_P5"
            so, dat = [], []
            for r in udf.to_dict("records"):
                n_ok = sum(1 for x in ue.CHI_SO if r[f"dat_{x}"] is True)
                so.append(n_ok)
                dat.append(None if r["dat_ca_nhan"] is None else bool((p5_free or r["P5"] == 1) and n_ok >= k))
            udf["so_chi_so_dat"] = pd.Series(so, index=udf.index, dtype=object)
            udf["dat_ca_nhan"] = pd.Series(dat, index=udf.index, dtype=object)
    cls = ed.apply_user_condition(cls_cu, udf, p)
    if "C6" in bo:
        for c in cls.values():
            c["la_echo_chamber"] = c["la_echo_chamber_cu"]
    udf = ue.assign_labels(udf, prep["g"], prep["partition"], cls, p)
    return udf, cls


def community_status(prep: dict, params: dict | None = None) -> dict:
    """Trạng thái cộng đồng (buong/dau_hieu/...) theo M2 với `params` — không đổi kết luận buồng."""
    p = ep.get_params({**(params or {}), "che_do_phat_hien": "M2"})
    udf, cls = relabel(prep, p)
    return ed.assign_community_status(cls, udf, _thresholds(prep, p), p)


def signal_stats(prep: dict, params: dict | None, truth_chambers: dict) -> dict:
    """Số cộng đồng có dấu hiệu, số người trong đó, và trạng thái của cộng đồng khớp nhất với mỗi buồng thật."""
    st = community_status(prep, params)
    mem = _members(prep)
    sig = [c for c, v in st.items() if v["trang_thai_cong_dong"] == "dau_hieu"]
    khop = {}
    for k, nodes in truth_chambers.items():
        best = max(st, key=lambda c: len(mem.get(c, set()) & nodes), default=None)
        khop[k] = st[best]["trang_thai_cong_dong"] if best is not None and mem.get(best, set()) & nodes else "khong_khop"
    return {"so_cd_dau_hieu": len(sig), "so_nguoi_trong_cd_dau_hieu": int(sum(len(mem.get(c, ())) for c in sig)),
            "trang_thai_buong_that": khop}


def _members(prep) -> dict:
    out: dict = {}
    for n, c in prep["partition"].items():
        out.setdefault(c, set()).add(n)
    return out


def predict_from(prep: dict, method: str, params: dict | None = None, bo: tuple = ()) -> pd.DataFrame:
    """DataFrame[nut, du_doan(bool), buong(id|None)] cho `method`."""
    params = dict(params or {})
    p = ep.get_params(params)
    nodes = list(prep["g"].nodes())
    part = prep["partition"]
    if method in ("M1", "M2", "M2-P5"):
        mode = {"M1": "M1", "M2": "M2", "M2-P5": "M2_bo_P5"}[method]
        udf, cls = relabel(prep, {**params, "che_do_phat_hien": mode}, bo)
        pos = set(udf.loc[udf["nhan"] == "loi", "node"])
        return pd.DataFrame({"nut": nodes, "du_doan": [n in pos for n in nodes],
                             "buong": [part.get(n) if n in pos else None for n in nodes]})
    th = _thresholds(prep, p)
    cls = ed.classify_echo_chambers(prep["metrics"], th)
    if method == "B0":
        udf, _ = relabel(prep, {**params, "che_do_phat_hien": "M2"})
        rate = float((udf["nhan"] == "loi").mean()) if len(udf) else 0.0
        rng = np.random.default_rng(prep["seed"])
        flags = rng.random(len(nodes)) < rate
        return pd.DataFrame({"nut": nodes, "du_doan": flags,
                             "buong": [part.get(n) if f else None for n, f in zip(nodes, flags)]})
    need = {"B1": ("dieu_kien_1_density",),
            "B2": ("dieu_kien_1_density", "dieu_kien_2_external_thap"),
            "B3": ("dieu_kien_1_density", "dieu_kien_2_external_thap", "dieu_kien_5")}[method]
    ok = {c for c, v in cls.items() if all(v["chi_tiet_dieu_kien"][k] for k in need)}
    return pd.DataFrame({"nut": nodes, "du_doan": [part.get(n) in ok for n in nodes],
                         "buong": [part.get(n) if part.get(n) in ok else None for n in nodes]})


def predict(df: pd.DataFrame, params: dict | None = None, method: str = "M2", seed: int = 42) -> pd.DataFrame:
    """Chạy một phương pháp từ dữ liệu thô."""
    return predict_from(prepare(df, params, seed), method, params)


def predicted_chambers(pred: pd.DataFrame) -> dict:
    out: dict = {}
    for n, f, b in zip(pred["nut"], pred["du_doan"], pred["buong"]):
        if f and b is not None:
            out.setdefault(b, set()).add(n)
    return out
