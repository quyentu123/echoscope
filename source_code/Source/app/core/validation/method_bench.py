"""
Đo độ chính xác của M2 và các phương pháp trong nghiên cứu (ec_methods) trên kịch bản tổng hợp S1–S8.

Đáp án là người Lõi thật (`nhan_dung.loai == "loi"`). Các kịch bản bẫy S2, S3, S5, S6 có đáp án rỗng.
Mỗi cặp (kịch bản, seed) chạy phân tích một lần rồi áp mọi phương pháp trên cùng đồ thị. Phần chia cộng đồng dựng một
lần, đổi ngưỡng chỉ áp lại ngưỡng.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd

from .. import ec_methods as ecm
from .. import echo_params as ep
from . import baselines as bl
from . import metrics as m
from . import scenarios as sc

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT_DIR = os.path.join(BASE_DIR, "data", "method_bench")
KB_BUONG = ("S1", "S4", "S7", "S8")
KB_BAY = ("S2", "S3", "S5", "S6")
MO_TA_KICH_BAN = {
    "S1": "Buồng sạch: cụm dày, nhiều vòng không bị lấp, một phe, một chủ đề",
    "S2": "Bẫy thác lan truyền: cụm dày dạng DAG, không có vòng có hướng",
    "S3": "Bẫy cụm mở: có vòng nhưng ~50% cạnh ra ngoài, nhãn hỗn hợp",
    "S4": "Buồng + người rìa: như S1, thêm người chỉ tương tác vào thành viên",
    "S5": "Bẫy cạnh hai chiều dày: đồ thị dây cung, mọi vòng bị lấp",
    "S6": "Bẫy cụm nhỏ: các cặp hai người tương tác qua lại",
    "S7": "Nhiễu: S1 + 10% cạnh ngẫu nhiên",
    "S8": "Hai phe: hai buồng lập trường đối lập",
}
PP_KHAC = ("CON", "MPR", "CIN", "RWC", "INF")


def seeds_for(che_do: str, seed: int = 7) -> list:
    n = 3 if che_do == "nhanh" else 10
    return [seed * 1000 + 800 + i for i in range(n)]


def seeds_choose(che_do: str, seed: int = 7) -> list:
    """Tập hạt giống “chọn” của E1 (nửa đầu): nhanh = 1 hạt giống, đầy đủ = 5 (giới hạn thời gian)."""
    return [seed * 1000 + i for i in range(1 if che_do == "nhanh" else 5)]


PHIEN_BAN_DO = 2


def cache_path(params: dict, che_do: str, che_do_nguong: str) -> str:
    return os.path.join(OUT_DIR, f"{ep.params_hash(params)}_{che_do}_{che_do_nguong}.json")


def _score(pos: set, chambers: dict, s, nodes: set) -> dict:
    truth = {n for n, v in s.nhan_dung.items() if v["loai"] == "loi"} & nodes
    r = m.prf(pos, truth)
    neg = nodes - truth
    r["fpr"] = len(pos - truth) / len(neg) if neg else 0.0
    ch = m.match_chambers(chambers, {k: v & nodes for k, v in s.buong_dung.items()})
    ria = {n for n, v in s.nhan_dung.items() if v["loai"] == "ria"} & nodes
    r.update(f1_buong=ch["f1"], so_buong_du_doan=ch["so_du_doan"],
             ty_le_ria_bi_goi=(len(pos & ria) / len(ria)) if ria else None)
    return r


def _one(name: str, seed: int, params: dict, grids: dict) -> list:
    """Mọi phương pháp × mọi bộ ngưỡng trong `grids` ({ma: [nguong,...]}) trên 1 kịch bản/hạt giống."""
    s = sc.generate(name, seed)
    t0 = time.time()
    prep = bl.prepare(s.df, params, seed)
    t_web = time.time() - t0
    out = prep["pipeline"]
    nodes = set(out["graph"].nodes())
    ctx = ecm._ctx(out, params)
    rows = []
    r = ecm.run_method("M2", out, params, ctx=ctx)
    rows.append({"kich_ban": name, "seed": seed, "pp": "M2", "luoi": 0, "ap_dung": True,
                 "thoi_gian": round(t_web, 2), **_score(ecm.in_chamber(r), ecm.chambers_for_match(r), s, nodes)})
    for ma in PP_KHAC:
        why = ecm.check_applicable(ma, ctx)
        if why:
            rows.append({"kich_ban": name, "seed": seed, "pp": ma, "luoi": 0, "ap_dung": False, "ly_do": why})
            continue
        t1 = time.time()
        built = ecm._build(ma, ctx)
        t_build = time.time() - t1
        for gi, ng in enumerate(grids[ma]):
            r = ecm.run_method(ma, out, params, nguong=ng, ctx=ctx, built=built)
            rows.append({"kich_ban": name, "seed": seed, "pp": ma, "luoi": gi, "ap_dung": True,
                         "thoi_gian": round(t_build + r["thoi_gian_giay"], 2), "phong_theo": r["phong_theo"],
                         **_score(ecm.in_chamber(r), ecm.chambers_for_match(r), s, nodes)})
    return rows


def _choose(rows: pd.DataFrame, ma: str, grid: list) -> tuple[dict, bool]:
    """Cùng tiêu chí như M2 ở E1: F1 cao nhất trên S1/S4/S7/S8 với FPR ≤ 0,05 trên S2/S3."""
    sub = rows[(rows["pp"] == ma) & rows["ap_dung"]]
    if sub.empty:
        return grid[0], False
    best, best_key, ok_any = 0, None, False
    for gi in range(len(grid)):
        g = sub[sub["luoi"] == gi]
        f1 = m.safe_mean(g[g["kich_ban"].isin(KB_BUONG)]["f1"]) or 0.0
        fpr = m.safe_mean(g[g["kich_ban"].isin(("S2", "S3"))]["fpr"]) or 0.0
        ok = fpr <= 0.05
        key = (ok, f1, -gi)
        ok_any = ok_any or ok
        if best_key is None or key > best_key:
            best, best_key = gi, key
    return grid[best], ok_any


def run(che_do: str = "nhanh", che_do_nguong: str = "bai_bao", seed: int = 7, params: dict | None = None,
        kich_ban: tuple = sc.TEN, on_progress=None, save: bool = True) -> dict:
    t_start = time.time()
    params = ep.get_params(params)
    prog = on_progress or (lambda text, frac=None: None)
    nguong_chon, rang_buoc = {ma: dict(ecm.NGUONG_BAI_BAO[ma]) for ma in PP_KHAC}, {}
    if che_do_nguong == "hieu_chinh":
        grids = {ma: ecm.LUOI_HIEU_CHINH[ma] for ma in PP_KHAC}
        ch_seeds = seeds_choose(che_do, seed)
        jobs = [(k, s) for k in sc.TEN for s in ch_seeds]
        rows = []
        for i, (k, s) in enumerate(jobs):
            prog(f"Hiệu chỉnh ngưỡng · {k} · hạt giống {i % len(ch_seeds) + 1}/{len(ch_seeds)}", i / max(1, len(jobs)) * 0.3)
            rows += _one(k, s, params, grids)
        cdf = pd.DataFrame(rows)
        for ma in PP_KHAC:
            nguong_chon[ma], rang_buoc[ma] = _choose(cdf, ma, grids[ma])
    seeds = seeds_for(che_do, seed)
    jobs = [(k, s) for k in kich_ban for s in seeds]
    base = 0.3 if che_do_nguong == "hieu_chinh" else 0.0
    rows = []
    for i, (k, s) in enumerate(jobs):
        prog(f"{k} · hạt giống {seeds.index(s) + 1}/{len(seeds)} · M2, {', '.join(PP_KHAC)}",
             base + (1 - base) * i / max(1, len(jobs)))
        rows += _one(k, s, params, {ma: [nguong_chon[ma]] for ma in PP_KHAC})
    df = pd.DataFrame(rows)
    res = summarize(df, seed)
    res.update({"che_do": che_do, "che_do_nguong": che_do_nguong, "seeds": seeds,
                "seeds_hieu_chinh": seeds_choose(che_do, seed) if che_do_nguong == "hieu_chinh" else None,
                "nguong_chon": nguong_chon, "rang_buoc_fpr_dat": rang_buoc or None,
                "params_hash": ep.params_hash(params), "tham_so_khac": tham_so_khac(params), "thoi_diem": datetime.now().strftime("%H:%M %d/%m/%Y"),
                "thoi_gian_giay": round(time.time() - t_start, 1), "mo_ta_kich_ban": MO_TA_KICH_BAN,
                "phien_ban_do": PHIEN_BAN_DO, "thu_vien": {"cdlib": ecm.co_goi("cdlib"), "pymetis": ecm.co_goi("pymetis"),
                             "infomap": ecm.co_goi("infomap")}})
    if save:
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(cache_path(params, che_do, che_do_nguong), "w", encoding="utf-8") as f:
            json.dump(_clean(res), f, ensure_ascii=False, indent=1)
    return _clean(res)


def tham_so_khac(params: dict) -> list:
    """Tham số phát hiện của EchoScope đang khác mặc định. Trang so sánh phải nêu, vì phương pháp kia dùng ngưỡng cố định."""
    return [{"ten": t, "gia_tri": params.get(k), "mac_dinh": ep.DEFAULTS[k]} for k, t in ep.TEN_HIEN.items()
            if not k.startswith(("dau_hieu", "toi_da_dau_hieu")) and params.get(k) != ep.DEFAULTS[k]]


def _bo_sung(r: dict) -> dict:
    """Bổ sung tham số cho kết quả đã lưu nhưng chưa ghi tham số, khi trùng bộ tham số đang dùng."""
    p = ep.get_params()
    if "tham_so_khac" not in r and r.get("params_hash") == ep.params_hash(p):
        r["tham_so_khac"] = tham_so_khac(p)
    return r


def summarize(df: pd.DataFrame, seed: int = 7) -> dict:
    ok = df[df["ap_dung"]]
    by_kb = []
    for (kb, pp), g in ok.groupby(["kich_ban", "pp"], sort=True):
        lo, hi = m.bootstrap_ci(g["f1"].tolist(), seed=seed)
        by_kb.append({"kich_ban": kb, "pp": pp, "f1": g["f1"].mean(), "f1_ci": [lo, hi],
                      "precision": g["precision"].mean(), "recall": g["recall"].mean(), "fp_tb": g["fp"].mean(),
                      "f1_buong": g["f1_buong"].mean(), "so_buong_du_doan_tb": g["so_buong_du_doan"].mean(),
                      "ty_le_ria_bi_goi": m.safe_mean(g["ty_le_ria_bi_goi"].tolist())})
    tbk = pd.DataFrame(by_kb)
    tong = []
    for pp in ("M2",) + PP_KHAC:
        g = ok[ok["pp"] == pp]
        if g.empty:
            why = df[df["pp"] == pp]["ly_do"].dropna()
            tong.append({"pp": pp, "ten": ecm.THONG_TIN[pp]["ten"], "ap_dung": False,
                         "ly_do": why.iloc[0] if len(why) else None})
            continue
        gb = g[g["kich_ban"].isin(KB_BUONG)]
        f1_per = gb.groupby(["kich_ban", "seed"])["f1"].mean().tolist()
        lo, hi = m.bootstrap_ci(f1_per, seed=seed)
        s4 = g[g["kich_ban"] == "S4"]["ty_le_ria_bi_goi"].tolist()
        pt = g["phong_theo"].dropna() if "phong_theo" in g.columns else []
        tong.append({"pp": pp, "ten": ecm.THONG_TIN[pp]["ten"], "ap_dung": True,
                     "f1_tb": m.safe_mean(gb["f1"].tolist()), "f1_ci": [lo, hi],
                     "f1_buong_tb": m.safe_mean(gb["f1_buong"].tolist()),
                     "fp_bay_tb": m.safe_mean(g[g["kich_ban"].isin(KB_BAY)]["fp"].tolist()),
                     "ty_le_ria_s4": m.safe_mean(s4), "thoi_gian_tb": m.safe_mean(g["thoi_gian"].tolist()),
                     "phong_theo": pt.iloc[0] if len(pt) else None})
    return {"tong": tong, "theo_kich_ban": tbk.to_dict("records"), "nhan_xet": comments(tbk, tong),
            "chi_tiet": df.drop(columns=[c for c in ("ly_do",) if c in df.columns]).to_dict("records")}


def _pct(v):
    return "—" if v is None else f"{v * 100:.0f}%"


def _n(v):
    return "—" if v is None else (f"{v:.1f}".rstrip("0").rstrip(".").replace(".", ",") if isinstance(v, float) else str(v))


def _d(v):
    """Số thập phân kiểu Việt (0,998) — giao diện tiếng Anh tự đổi lại thành 0.998."""
    return f"{v:.3f}".rstrip("0").rstrip(".").replace(".", ",")


def comments(tbk: pd.DataFrame, tong: list) -> list:
    """Nhận xét sinh từ số liệu (kể cả chỗ M2 thua)."""
    out = []
    if tbk.empty:
        return out
    cell = lambda kb, pp, k: (tbk[(tbk["kich_ban"] == kb) & (tbk["pp"] == pp)][k].tolist() or [None])[0]
    pps = sorted(set(tbk["pp"]))
    others = [p for p in pps if p != "M2"]
    for kb, desc in (("S5", "cụm cạnh hai chiều dày"), ("S2", "thác lan truyền dạng DAG"), ("S3", "cụm mở")):
        bad = [(p, cell(kb, p, "fp_tb")) for p in others if (cell(kb, p, "fp_tb") or 0) > 0]
        m2 = cell(kb, "M2", "fp_tb")
        if bad:
            avg = sum(v for _, v in bad) / len(bad)
            out.append(f"Ở {kb} ({desc}), {', '.join(p for p, _ in bad)} báo nhầm trung bình {_n(avg)} người; "
                       f"M2 báo nhầm {_n(m2)}.")
        elif m2:
            out.append(f"Ở {kb} ({desc}), các phương pháp khác không báo nhầm ai; M2 báo nhầm {_n(m2)} người.")
    r_m2 = cell("S7", "M2", "recall")
    best = max(((p, cell("S7", p, "recall")) for p in others if cell("S7", p, "recall") is not None),
               key=lambda t: t[1], default=None)
    if r_m2 is not None and best:
        if best[1] > r_m2 + 1e-9:
            out.append(f"Ở S7 (10% cạnh nhiễu), M2 có độ phủ {_d(r_m2)}, thấp hơn {best[0]} ({_d(best[1])}).")
        else:
            out.append(f"Ở S7 (10% cạnh nhiễu), M2 có độ phủ {_d(r_m2)}, không thấp hơn phương pháp nào khác "
                       f"(cao nhất trong số còn lại: {best[0]} {_d(best[1])}).")
    m2_ria = cell("S4", "M2", "ty_le_ria_bi_goi")
    for p in others:
        v = cell("S4", p, "ty_le_ria_bi_goi")
        if v:
            out.append(f"Ở S4, {p} gọi {_pct(v)} người rìa là thành viên buồng; M2 {_pct(m2_ria)}"
                       + (" — M2 tách được nhờ P5 (người rìa không nằm trên vòng)." if (m2_ria or 0) < v else "."))
    for kb in KB_BUONG:
        f_m2 = cell(kb, "M2", "f1")
        win = [(p, cell(kb, p, "f1")) for p in others if (cell(kb, p, "f1") or 0) > (f_m2 or 0) + 1e-9]
        if win:
            out.append(f"Ở {kb}, M2 có F1 {_d(f_m2)} thấp hơn " + ", ".join(f"{p} ({_d(v)})" for p, v in win) + ".")
    ok = [t for t in tong if t.get("ap_dung") and t.get("f1_tb") is not None]
    if ok:
        b = max(ok, key=lambda t: t["f1_tb"])
        out.append(f"F1 trung bình cao nhất trên S1, S4, S7, S8: {b['pp']} ({_d(b['f1_tb'])}).")
    return out


def load(params: dict | None, che_do: str, che_do_nguong: str) -> dict | None:
    p = cache_path(ep.get_params(params), che_do, che_do_nguong)
    try:
        with open(p, encoding="utf-8") as f:
            return _bo_sung(json.load(f))
    except (OSError, ValueError):
        return None


def can_do_lai(kq: dict) -> bool:
    """True nếu kết quả đã lưu không còn phù hợp: khác cách đo, hoặc lúc đo thiếu một thư viện mà máy hiện có (ví dụ infomap)."""
    if kq.get("phien_ban_do", 1) < PHIEN_BAN_DO:
        return True
    cu = kq.get("thu_vien") or {}
    return any(ecm.co_goi(g) and not cu.get(g) for g in ("cdlib", "pymetis", "infomap"))


def latest() -> dict | None:
    try:
        files = [os.path.join(OUT_DIR, f) for f in os.listdir(OUT_DIR) if f.endswith(".json")]
    except OSError:
        return None
    if not files:
        return None
    try:
        with open(max(files, key=os.path.getmtime), encoding="utf-8") as f:
            return _bo_sung(json.load(f))
    except (OSError, ValueError):
        return None


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if f != f else round(f, 4)
    if isinstance(o, np.bool_):
        return bool(o)
    return o
