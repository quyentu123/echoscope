"""
user_echo.py
============
Chấm điểm từng người dùng: 6 chỉ số P1–P6, ngưỡng kép, `dat_ca_nhan` và 6 nhãn cá nhân.

Cạnh u → v là u tương tác với nội dung của v, thông tin chảy v → u. "Nguồn của u" là hàng xóm ra, "khán giả của u" là
hàng xóm vào.

Chỉ số nằm trong [0,1], càng cao càng cô lập hoặc khép kín, không tính được thì là None:
  P1 tương tác nội nhóm (trọng số vào + ra)
  P2 cô lập khỏi cộng đồng khác (nguồn có thể gặp trong 2 bước so với nguồn thực tế)
  P3 cô lập khỏi tin trái chiều (độ đồng nhất phe của các tương tác)
  P4 cô lập khỏi chủ đề khác (1 − entropy chuẩn hoá)
  P5 thông tin quay vòng qua u (SCC ≥ 3, chu trình dài 3 đến 6, chu trình không bị lấp)
  P6 độ phủ vòng (tỉ lệ trọng số cạnh ra tới nút cùng SCC)
"""

from __future__ import annotations

import math
import os
from collections import Counter, defaultdict

import networkx as nx
import numpy as np
import pandas as pd

from . import path_homology as ph

CHI_SO = ("P1", "P2", "P3", "P4", "P6")
NHAN = ("loi", "ria", "bong_bong", "canh_buong", "ngoai", "thieu_du_lieu")
MUC_NGUY_CO = {"loi": "cao", "ria": "trung_binh", "bong_bong": "trung_binh", "canh_buong": "trung_binh",
               "ngoai": "thap", "thieu_du_lieu": "chua_danh_gia"}
NHAN_NGAN = {"loi": "loi", "ria": "ria", "bong_bong": "bb", "canh_buong": "cb", "ngoai": "ng", "thieu_du_lieu": "td"}
TEN_NHAN = {"loi": "Lõi buồng", "ria": "Rìa buồng", "bong_bong": "Bong bóng cá nhân",
            "canh_buong": "Đứng cạnh buồng", "ngoai": "Ngoài buồng", "thieu_du_lieu": "Thiếu dữ liệu"}
TEN_CHI_SO = {"P1": "Tương tác nội nhóm", "P2": "Cô lập cộng đồng khác", "P3": "Cô lập tin trái chiều",
              "P4": "Cô lập chủ đề", "P5": "Vòng thông tin qua người này", "P6": "Độ phủ vòng"}
POOL_MIN_COMMUNITIES = 50
USE_PROCESS_POOL = os.name != "nt"


def _adjacency(g: nx.DiGraph):
    adj_out: dict = defaultdict(dict)
    adj_in: dict = defaultdict(dict)
    for u, v, w in g.edges(data="weight", default=1):
        if u == v:
            continue
        adj_out[u][v] = w
        adj_in[v][u] = w
    return adj_out, adj_in


def _none_cols(df: pd.DataFrame, cols) -> None:
    """Giữ None (không đổi thành NaN) cho chỉ số không tính được."""
    for c in cols:
        df[c] = pd.Series([None if (v is None or v != v) else float(v) for v in df[c].tolist()],
                          index=df.index, dtype=object)


def _time_key(df: pd.DataFrame):
    """Cột thời gian so sánh được (số) hoặc None."""
    if "timestamp" not in df.columns:
        return None
    t = pd.to_numeric(df["timestamp"], errors="coerce")
    if t.notna().mean() >= 0.5:
        return t
    try:
        dt = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    except Exception:
        return None
    if dt.notna().mean() >= 0.5:
        return dt.astype("int64", errors="ignore").where(dt.notna())
    return None


def _p5_task(edges: list, n_members: int, cfg: dict) -> dict:
    """Trả {node: (P5, muc, so_chu_trinh, bi_cat)} cho các nút thuộc SCC ≥ 3.

    `edges`: cạnh (u, v) trong cộng đồng, đã giới hạn trong các SCC ≥ 3.
    Liệt kê chu trình lười và dừng sớm khi mọi nút đã có bằng chứng ở mức
    chính xác nhất (chu trình không bị lấp nếu kiểm được, không thì chu trình
    bất kỳ) — kết quả 0/1 không đổi so với liệt kê hết, chỉ nhanh hơn.
    `so_chu_trinh` = số chu trình đã liệt kê đi qua nút.
    """
    h = nx.DiGraph()
    h.add_edges_from(edges)
    nodes = list(h.nodes())
    if n_members > cfg["kich_thuoc_toi_da_P5b"]:
        return {v: (1, "a", 0, False) for v in nodes}
    use_c = cfg["tinh_P5c"] and n_members <= cfg["kich_thuoc_toi_da_P5c"]
    check = ph.make_cycle_checker(h, cfg["bien_the_homology"]) if use_c else None
    need = set(nodes)
    n_cyc: dict = {}
    cov_b, cov_c, unknown = set(), set(), set()
    count, cut = 0, False
    limit = cfg["gioi_han_chu_trinh"]
    for cyc in ph.iter_cycles(h, cfg["do_dai_chu_trinh_max"]):
        count += 1
        for v in cyc:
            n_cyc[v] = n_cyc.get(v, 0) + 1
        cov_b.update(cyc)
        if check is not None:
            f = check(cyc)
            if f is True:
                cov_c.update(cyc)
            elif f is None:
                unknown.update(cyc)
            if cov_c >= need:
                break
        elif cov_b >= need:
            break
        if count >= limit:
            cut = True
            break
    out = {}
    for v in nodes:
        k = n_cyc.get(v, 0)
        if check is not None and v in cov_c:
            out[v] = (1, "c", k, cut)
        elif check is not None and not cut and v not in unknown:
            out[v] = (0, "c", k, cut)
        elif v in cov_b:
            out[v] = (1, "b", k, cut)
        elif cut:
            out[v] = (1, "a", 0, True)
        else:
            out[v] = (0, "b", 0, False)
    return out


def _community_cycles(g, members_by_cid, params, on_progress=None):
    """P5/P6 đầu vào: scc_of (nút → id SCC ≥ 3) và kết quả P5 theo nút."""
    scc_of: dict = {}
    tasks = []
    next_id = 0
    for cid, members in members_by_cid.items():
        if len(members) < 3:
            continue
        h = g.subgraph(members)
        big = [c for c in nx.strongly_connected_components(h) if len(c) >= 3]
        if not big:
            continue
        keep = set()
        for comp in big:
            for v in comp:
                scc_of[v] = next_id
            next_id += 1
            keep |= comp
        edges = [(u, v) for u, v in h.subgraph(keep).edges() if u != v]
        tasks.append((cid, edges, len(members)))
    cfg = {k: params[k] for k in ("kich_thuoc_toi_da_P5b", "kich_thuoc_toi_da_P5c", "do_dai_chu_trinh_max",
                                  "gioi_han_chu_trinh", "tinh_P5c", "bien_the_homology")}
    p5: dict = {}
    total = len(tasks)
    if total >= POOL_MIN_COMMUNITIES and USE_PROCESS_POOL:
        try:
            from concurrent.futures import ProcessPoolExecutor
            workers = max(1, (os.cpu_count() or 2) - 1)
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_p5_task, e, n, cfg) for _, e, n in tasks]
                for i, f in enumerate(futs):
                    p5.update(f.result())
                    if on_progress:
                        on_progress((i + 1) / total)
            return scc_of, p5
        except Exception:
            p5 = {}
    for i, (_, e, n) in enumerate(tasks):
        p5.update(_p5_task(e, n, cfg))
        if on_progress:
            on_progress((i + 1) / total)
    return scc_of, p5


def compute_user_indicators(df_annot: pd.DataFrame, g: nx.DiGraph, partition: dict, params: dict,
                            on_progress=None) -> pd.DataFrame:
    """Bảng chỉ số P1–P6 cho mọi nút của g (index = node). Chưa có nhãn (xem assign_labels)."""
    def prog(frac, text):
        if on_progress:
            on_progress(max(0.0, min(1.0, frac)), text)

    nodes = list(g.nodes())
    n_nodes = len(nodes)
    adj_out, adj_in = _adjacency(g)
    members_by_cid: dict = defaultdict(list)
    for v in nodes:
        members_by_cid[partition.get(v)].append(v)
    min_n = int(params["toi_thieu_tuong_tac"])
    min_n34 = int(params["toi_thieu_tuong_tac_P3_P4"])

    d = df_annot[df_annot["source"] != df_annot["target"]]
    tkey = _time_key(d)
    phe_groups: dict = defaultdict(list)
    loai_vals: dict = defaultdict(set)
    if "loai_phe" in d.columns and len(d):
        dd = d[["source", "loai_phe", "phe"]].copy()
        dd["_t"] = tkey.values if tkey is not None else np.nan
        dd = dd[dd["loai_phe"].notna() & dd["phe"].notna()]
        for (lp, ph_), _ in dd.groupby(["loai_phe", "phe"], sort=False):
            loai_vals[lp].add(ph_)
        agg = dd.groupby(["source", "loai_phe", "phe"], sort=False)["_t"].agg(["size", "max"])
        for (src, lp, ph_), row in agg.iterrows():
            phe_groups[src].append((lp, ph_, int(row["size"]), row["max"]))
    topic_counts: dict = defaultdict(dict)
    all_topics = set()
    if "chu_de_dong" in d.columns and len(d):
        tc = d[d["chu_de_dong"].notna()].groupby(["source", "chu_de_dong"], sort=False).size()
        for (src, t), n in tc.items():
            topic_counts[src][t] = int(n)
            all_topics.add(t)
    T = len(all_topics)
    phe_multi = {lp for lp, vals in loai_vals.items() if len(vals) >= 2}
    prog(0.05, "Đã gom dữ liệu tương tác")

    def p5_prog(frac):
        prog(0.05 + 0.6 * frac, f"Vòng thông tin: {int(frac * 100)}% cộng đồng")
    scc_of, p5 = _community_cycles(g, members_by_cid, params, p5_prog)

    radius = int(params["ban_kinh_P2"])
    lim = int(params["gioi_han_hang_xom_P2"])

    def nbrs(v):
        a = adj_out.get(v, {})
        b = adj_in.get(v, {})
        if len(a) + len(b) <= lim:
            return set(a) | set(b)
        w = dict(b)
        for k, x in a.items():
            w[k] = w.get(k, 0) + x
        return {k for k, _ in sorted(w.items(), key=lambda kv: (-kv[1], str(kv[0])))[:lim]}

    nbr_cache: dict = {}

    def nb(v):
        r = nbr_cache.get(v)
        if r is None:
            r = nbr_cache[v] = nbrs(v)
        return r

    ncids: dict = {}

    def cids_near(v):
        r = ncids.get(v)
        if r is None:
            r = ncids[v] = {partition.get(x) for x in nb(v)}
        return r

    rows = []
    step = max(1, n_nodes // 50)
    for i, u in enumerate(nodes):
        cu = partition.get(u)
        out_w = adj_out.get(u, {})
        in_w = adj_in.get(u, {})
        n_tt = int(sum(out_w.values()))
        rec = {"node": u, "community_id": cu, "n_tuong_tac": n_tt,
               "n_nguon": len(out_w), "n_khan_gia": len(in_w),
               "P1": None, "P2": None, "P3": None, "P4": None, "P6": None,
               "P5": 0, "P5_muc": "khong", "P5_so_chu_trinh": 0, "P5_bi_cat": False,
               "co_lap_cau_truc": False, "chi_so_khong_tinh": [], "ly_do_khong_tinh": {},
               "phe_chu": None, "loai_phe": None, "chu_de_chinh": None, "n_chu_de": 0,
               "n_phe_chu": 0, "n_phe_tong": 0, "n_trai": 0, "n_chu_de_chinh": 0,
               "P2_n_kha_di": 0, "P2_n_thuc_te": 0}
        if u in p5:
            v5, muc, ncyc, cut = p5[u]
            rec.update(P5=int(v5), P5_muc=muc, P5_so_chu_trinh=int(ncyc), P5_bi_cat=bool(cut))
        ly_do = rec["ly_do_khong_tinh"]
        tcu = topic_counts.get(u, {})
        if tcu:
            top = max(tcu.values())
            rec["chu_de_chinh"] = sorted((t for t, c in tcu.items() if c == top), key=str)[0]
            rec["n_chu_de"] = len(tcu)
            rec["n_chu_de_chinh"] = int(top)
        if n_tt < min_n:
            for x in CHI_SO:
                ly_do[x] = "it_tuong_tac"
            rec["chi_so_khong_tinh"] = list(CHI_SO)
            if not out_w:
                rec["P5"] = 0
            rows.append(rec)
            continue
        tot = sum(out_w.values()) + sum(in_w.values())
        inn = sum(w for v, w in out_w.items() if partition.get(v) == cu) + \
            sum(w for v, w in in_w.items() if partition.get(v) == cu)
        if tot > 0:
            rec["P1"] = inn / tot
        else:
            ly_do["P1"] = "khong_co_canh"
        thuc_te = {partition.get(v) for v in out_w} - {cu}
        if radius <= 1:
            kha_di = {partition.get(v) for v in nb(u)}
        elif radius == 2:
            kha_di = {partition.get(v) for v in nb(u)}
            for v in nb(u):
                kha_di |= cids_near(v)
        else:
            seen = {u}
            frontier = {u}
            kha_di = set()
            for _ in range(radius):
                nxt = set()
                for v in frontier:
                    nxt |= nb(v)
                nxt -= seen
                seen |= nxt
                kha_di |= {partition.get(x) for x in nxt}
                frontier = nxt
        kha_di = (kha_di | thuc_te) - {cu}
        rec["P2_n_kha_di"], rec["P2_n_thuc_te"] = len(kha_di), len(thuc_te)
        if kha_di:
            rec["P2"] = min(1.0, max(0.0, 1 - len(thuc_te) / len(kha_di)))
        else:
            rec["P2"] = 1.0
            rec["co_lap_cau_truc"] = True
        groups = phe_groups.get(u, [])
        if groups:
            per_loai = Counter()
            for lp, _, n, _ in groups:
                per_loai[lp] += n
            best_n = max(per_loai.values())
            L = "label" if per_loai.get("label") == best_n else sorted(k for k, v in per_loai.items() if v == best_n)[0]
            gl = [(ph_, n, t) for lp, ph_, n, t in groups if lp == L]
            n_keep = sum(n for _, n, _ in gl)
            rec["loai_phe"] = L
            top_n = max(n for _, n, _ in gl)
            tied = [(ph_, t) for ph_, n, t in gl if n == top_n]
            if len(tied) > 1 and tkey is not None and any(t == t for _, t in tied):
                phe_chu = max(tied, key=lambda x: (x[1] if x[1] == x[1] else -math.inf))[0]
            else:
                phe_chu = sorted((p for p, _ in tied), key=str)[0]
            rec["phe_chu"] = phe_chu
            rec["n_phe_chu"], rec["n_phe_tong"] = int(top_n), int(n_keep)
            rec["n_trai"] = int(n_keep - top_n)
            if L not in phe_multi:
                ly_do["P3"] = "dataset_mot_phe"
            elif n_keep < min_n34:
                ly_do["P3"] = "it_tuong_tac"
            else:
                rec["P3"] = 1 - (n_keep - top_n) / n_keep
        else:
            ly_do["P3"] = "dataset_mot_phe" if not phe_multi else "it_tuong_tac"
        n_top = sum(tcu.values())
        if T < 2:
            ly_do["P4"] = "dataset_mot_chu_de"
        elif n_top < min_n34:
            ly_do["P4"] = "it_tuong_tac"
        else:
            ps = np.array(list(tcu.values()), dtype=float) / n_top
            H = float(-(ps * np.log(ps)).sum())
            rec["P4"] = max(0.0, 1 - H / math.log(T))
        if not out_w:
            ly_do["P6"] = "khong_co_canh_ra"
            rec["P5"] = 0
        else:
            sid = scc_of.get(u)
            same = sum(w for v, w in out_w.items() if sid is not None and scc_of.get(v) == sid
                       and partition.get(v) == cu)
            rec["P6"] = same / sum(out_w.values())
        rec["chi_so_khong_tinh"] = [x for x in CHI_SO if rec[x] is None]
        rows.append(rec)
        if i % step == 0:
            prog(0.65 + 0.3 * (i + 1) / n_nodes, f"Người dùng {i + 1:,} / {n_nodes:,}".replace(",", "."))

    user_df = pd.DataFrame(rows)
    if len(user_df):
        user_df.index = user_df["node"]
        _none_cols(user_df, CHI_SO)
        for c in ("phe_chu", "loai_phe", "chu_de_chinh"):
            user_df[c] = pd.Series([None if (v is None or (isinstance(v, float) and v != v)) else v
                                    for v in user_df[c].tolist()], index=user_df.index, dtype=object)
    if params.get("tinh_dong_gop_betti1"):
        user_df["dong_gop_betti1"] = None
        bt = params.get("bien_the_homology")
        for cid, members in members_by_cid.items():
            if 3 <= len(members) <= 150:
                h = g.subgraph(members)
                b_all = ph.compute_path_homology(h, bien_the=bt)
                if b_all.get("xap_xi"):
                    continue
                for v in members:
                    b_v = ph.betti_1_without_node(h, v, bt)
                    if b_v is not None:
                        user_df.at[v, "dong_gop_betti1"] = int(b_all["betti_1"] - b_v)
    prog(1.0, "Đã chấm điểm người dùng")
    return user_df


def compute_thresholds(user_df: pd.DataFrame, params: dict) -> dict:
    """Ngưỡng hiệu lực {X: {"phan_vi": float, "san": float, "n": int}} (ngưỡng kép)."""
    out = {}
    eligible = user_df[user_df["n_tuong_tac"] >= int(params["toi_thieu_tuong_tac"])] if len(user_df) else user_df
    q = float(params["phan_vi"])
    for x in CHI_SO:
        vals = [v for v in (eligible[x].tolist() if len(eligible) else []) if v is not None and v == v]
        pv = float(np.percentile(vals, q)) if (params.get("dung_phan_vi", True) and len(vals) >= 20) else 0.0
        out[x] = {"phan_vi": round(pv, 4), "san": float(params[f"san_{x}"]), "n": len(vals)}
    return out


def apply_thresholds(user_df: pd.DataFrame, params: dict, thresholds: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Thêm dat_P*, so_chi_so_dat, dat_ca_nhan, diem_ca_nhan, muc_chinh_xac. Trả (df, thresholds).
    `thresholds` cho trước (vd phản chứng "bỏ vá" dùng đúng ngưỡng của lần chạy cuối) -> không tính lại."""
    df = user_df.copy()
    th = thresholds if thresholds is not None else compute_thresholds(df, params)
    min_n = int(params["toi_thieu_tuong_tac"])
    k = int(params["k_dat"])
    need = int(params["so_chi_so_toi_thieu"])
    w5 = float(params["trong_so_P5"])
    bo_p5 = params.get("che_do_phat_hien") == "M2_bo_P5"
    dat_cols = {x: [] for x in CHI_SO}
    so_dat, dat_cn, diem, chinh_xac = [], [], [], []
    for rec in df.to_dict("records"):
        n_ok = 0
        n_tinh = 0
        vals = []
        for x in CHI_SO:
            v = rec[x]
            if v is None or v != v:
                dat_cols[x].append(None)
                continue
            n_tinh += 1
            vals.append((v, 1.0))
            ok = v >= th[x]["phan_vi"] and v >= th[x]["san"]
            dat_cols[x].append(bool(ok))
            n_ok += int(ok)
        p5 = 1 if bo_p5 else int(rec["P5"])
        if rec["n_tuong_tac"] < min_n:
            so_dat.append(None)
            dat_cn.append(None)
            diem.append(None)
        else:
            so_dat.append(n_ok)
            dat_cn.append(None if n_tinh < need else bool(p5 == 1 and n_ok >= k))
            vals.append((float(p5), w5))
            diem.append(round(sum(v * w for v, w in vals) / sum(w for _, w in vals), 4))
        chinh_xac.append("chinh_xac" if rec["P5_muc"] in ("c", "khong") else "xap_xi")
    for x in CHI_SO:
        df[f"dat_{x}"] = pd.Series(dat_cols[x], index=df.index, dtype=object)
    df["so_chi_so_dat"] = pd.Series(so_dat, index=df.index, dtype=object)
    df["dat_ca_nhan"] = pd.Series(dat_cn, index=df.index, dtype=object)
    df["diem_ca_nhan"] = pd.Series(diem, index=df.index, dtype=object)
    df["muc_chinh_xac"] = chinh_xac
    return df, th


def minimal_user_table(g: nx.DiGraph, partition: dict) -> pd.DataFrame:
    """Bảng tối thiểu cho chế độ M1 (không chấm điểm cá nhân)."""
    rows = []
    for u in g.nodes():
        out_w = sum(d.get("weight", 1) for v, d in g[u].items() if v != u)
        rows.append({"node": u, "community_id": partition.get(u), "n_tuong_tac": int(out_w),
                     "n_nguon": g.out_degree(u), "n_khan_gia": g.in_degree(u),
                     **{x: None for x in CHI_SO}, "P5": 0, "P5_muc": "khong", "P5_so_chu_trinh": 0,
                     "P5_bi_cat": False, "co_lap_cau_truc": False, "chi_so_khong_tinh": list(CHI_SO),
                     "ly_do_khong_tinh": {}, "phe_chu": None, "loai_phe": None, "chu_de_chinh": None,
                     "n_chu_de": 0, **{f"dat_{x}": None for x in CHI_SO}, "so_chi_so_dat": None,
                     "dat_ca_nhan": None, "diem_ca_nhan": None, "muc_chinh_xac": "xap_xi"})
    df = pd.DataFrame(rows)
    if len(df):
        df.index = df["node"]
    return df


def assign_labels(user_df: pd.DataFrame, g: nx.DiGraph, partition: dict, classification: dict,
                  params: dict) -> pd.DataFrame:
    """Thêm các cột `nhan`, `muc_nguy_co`, `la_buong`. Nhãn xét theo thứ tự ưu tiên cố định."""
    df = user_df.copy()
    if not len(df):
        for c in ("nhan", "muc_nguy_co", "la_buong"):
            df[c] = []
        return df
    m1 = params.get("che_do_phat_hien") == "M1"
    min_n = int(params["toi_thieu_tuong_tac"])
    la_buong = [bool(classification.get(c, {}).get("la_echo_chamber", False)) for c in df["community_id"]]
    first = []
    for rec, lb in zip(df.to_dict("records"), la_buong):
        dat = rec.get("dat_ca_nhan")
        dat = None if (dat is None or dat != dat) else bool(dat)
        if m1:
            if lb:
                first.append("loi")
            elif rec["n_tuong_tac"] < min_n:
                first.append("thieu_du_lieu")
            else:
                first.append(None)
            continue
        if rec["n_tuong_tac"] < min_n or dat is None:
            first.append("thieu_du_lieu")
        elif lb and dat:
            first.append("loi")
        elif lb:
            first.append("ria")
        elif dat:
            first.append("bong_bong")
        else:
            first.append(None)
    loi = {n for n, l in zip(df["node"], first) if l == "loi"}
    final = []
    for u, l in zip(df["node"], first):
        if l is not None:
            final.append(l)
            continue
        nb = (set(g.successors(u)) | set(g.predecessors(u))) - {u} if u in g else set()
        if len(nb) >= 2 and sum(1 for v in nb if v in loi) / len(nb) >= 0.5:
            final.append("canh_buong")
        else:
            final.append("ngoai")
    df["nhan"] = final
    df["muc_nguy_co"] = [MUC_NGUY_CO[x] for x in final]
    df["la_buong"] = la_buong
    return df


def count_labels(user_df: pd.DataFrame) -> dict:
    vc = user_df["nhan"].value_counts().to_dict() if len(user_df) else {}
    return {f"so_{k}": int(vc.get(k, 0)) for k in NHAN}


def _num(v):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if f != f else round(f, 4)


def indicator_detail(rec: dict, thresholds: dict) -> dict:
    """Dict `chi_so` cho API: {P1: {gia_tri, nguong_phan_vi, san, dat, tinh_duoc, ly_do_khong_tinh}, ..., P5: {...}}."""
    out = {}
    ly_do = rec.get("ly_do_khong_tinh") or {}
    for x in ("P1", "P2", "P3", "P4", "P5", "P6"):
        if x == "P5":
            out[x] = {"ten": TEN_CHI_SO[x], "gia_tri": int(rec.get("P5") or 0), "muc": rec.get("P5_muc"),
                      "so_chu_trinh": int(rec.get("P5_so_chu_trinh") or 0), "bi_cat": bool(rec.get("P5_bi_cat")),
                      "dat": bool(rec.get("P5")), "tinh_duoc": True, "ly_do_khong_tinh": None,
                      "muc_chinh_xac": rec.get("muc_chinh_xac")}
            if rec.get("dong_gop_betti1") is not None:
                out[x]["dong_gop_betti1_tham_khao"] = rec.get("dong_gop_betti1")
            continue
        v = _num(rec.get(x))
        th = thresholds.get(x, {})
        d = rec.get(f"dat_{x}")
        out[x] = {"ten": TEN_CHI_SO[x], "gia_tri": v, "nguong_phan_vi": th.get("phan_vi"), "san": th.get("san"),
                  "dat": None if d is None or d != d else bool(d), "tinh_duoc": v is not None,
                  "ly_do_khong_tinh": ly_do.get(x) if v is None else None}
    return out
