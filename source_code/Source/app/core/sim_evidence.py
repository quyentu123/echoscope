"""
sim_evidence.py
===============
Minh chứng cho từng buồng của dữ liệu mô phỏng.

- build_evidence: số liệu của 6 điều kiện (cạnh nội bộ theo loại dòng, cạnh ra ngoài, SCC, chu trình không bị lấp với
  từng cạnh ghi goc/muon/va, sự kiện tin giả, nhãn cá nhân).
- counterfactual_all: phản chứng "bỏ vá", chỉ giữ dòng goc và muon, cùng phân hoạch và cùng ngưỡng cuối.
- classify_chamber: tu_nhien / nho_va / tong_hop.

Dùng lại các hàm của phần phân tích chính, không có công thức riêng.
"""

from __future__ import annotations

from collections import Counter

from . import echo_detector as ed
from . import graph_builder as gb
from . import path_homology as ph
from . import user_echo as ue

DIEU_KIEN = [
    ("mat_do", "Mật độ nội bộ", "dieu_kien_1_density"),
    ("ket_noi_ngoai", "Kết nối ra ngoài", "dieu_kien_2_external_thap"),
    ("scc", "Thành phần liên thông mạnh (SCC)", "dieu_kien_3_scc"),
    ("beta_1", "β₁ (path homology)", "dieu_kien_4_betti1"),
    ("tin_gia", "Tin giả / đồng nhất quan điểm", "dieu_kien_5"),
    ("ca_nhan", "Thành viên đạt cấp cá nhân", None),
]
MAX_MA_SCC = 30
MAX_CHU_TRINH = 5


def edge_kind(data: dict) -> str:
    """Loại của 1 cạnh đồ thị theo các dòng tạo nên nó (ưu tiên: va > tong_hop > muon > goc)."""
    lo = data.get("loai") or {"goc"}
    for k in ("va", "tong_hop", "muon"):
        if k in lo:
            return k
    return "goc"


def members_of(partition: dict, cid) -> list:
    return sorted((n for n, c in partition.items() if c == cid), key=str)


def _cond_rows(comm: dict, thresholds: dict) -> dict:
    """{khoa: {gia_tri, nguong, so_sanh, dat}} cho 6 điều kiện — đọc thẳng từ classification."""
    cond = comm.get("chi_tiet_dieu_kien") or {}
    stance = comm.get("tieu_chi_5") == "dong_nhat_quan_diem"
    vals = {
        "mat_do": (comm.get("internal_density"), thresholds.get("alpha"), ">"),
        "ket_noi_ngoai": (comm.get("external_connectivity"), thresholds.get("beta"), "<"),
        "scc": (comm.get("scc_ratio"), thresholds.get("gamma_scc"), ">"),
        "beta_1": (comm.get("betti_1"), ed.nguong_beta1(thresholds, comm), ">"),
        "tin_gia": ((comm.get("stance_homogeneity") if stance else comm.get("fake_ratio")),
                    thresholds.get("delta_stance") if stance else thresholds.get("delta"), "≥" if stance else ">"),
    }
    out = {}
    for key, _, ck in DIEU_KIEN[:5]:
        v, t, op = vals[key]
        out[key] = {"gia_tri": v, "nguong": t, "so_sanh": op, "dat": bool(cond.get(ck))}
    c6 = comm.get("dat_dieu_kien_6")
    out["ca_nhan"] = {"gia_tri": comm.get("ty_le_thanh_vien_dat"), "nguong": None, "so_sanh": "≥",
                      "dat": None if c6 is None else bool(c6)}
    return out


def _so_dat(rows: dict) -> int:
    return sum(1 for k, r in rows.items() if r["dat"])


def build_evidence(out: dict, cid, code_map: dict, params: dict) -> dict:
    g, partition = out["graph"], out["partition"]
    comm = out["classification"][cid]
    thresholds = out["thresholds"]
    code = lambda x: code_map.get(x, str(x))
    mem = members_of(partition, cid)
    ms = set(mem)
    n = len(mem)
    rows = _cond_rows(comm, thresholds)
    rows["ca_nhan"]["nguong"] = float(params.get("rho", 0.5))

    internal = [(u, v, d) for u, v, d in g.subgraph(mem).edges(data=True) if u != v]
    by_kind = Counter(edge_kind(d) for _, _, d in internal)
    rows["mat_do"]["minh_chung"] = {"so_canh_noi_bo": len(internal), "n": n, "n_n_tru_1": n * (n - 1),
                                    "theo_loai_dong": dict(by_kind)}
    ra = vao = 0
    nhan = Counter()
    for u in mem:
        for v in g.successors(u):
            if v not in ms:
                ra += 1
                nhan[partition.get(v)] += 1
        for v in g.predecessors(u):
            if v not in ms:
                vao += 1
                nhan[partition.get(v)] += 1
    tong = len(internal) + ra + vao
    rows["ket_noi_ngoai"]["minh_chung"] = {
        "so_canh_ra": ra, "so_canh_vao": vao, "tong_canh_lien_quan": tong,
        "ty_le": round((ra + vao) / tong, 4) if tong else 0.0,
        "cong_dong_nhan_nhieu_nhat": [{"community_id": c, "so_canh": k} for c, k in nhan.most_common(5)]}
    import networkx as nx
    h = g.subgraph(mem).copy()
    h.remove_edges_from([(u, u) for u in list(h.nodes) if h.has_edge(u, u)])
    scc = max(nx.strongly_connected_components(h), key=len, default=set())
    rows["scc"]["minh_chung"] = {"kich_thuoc_scc": len(scc), "n": n,
                                 "thanh_vien_scc": [code(x) for x in sorted(scc, key=str)[:MAX_MA_SCC]],
                                 "bi_rut_gon": len(scc) > MAX_MA_SCC}
    cycles_out = []
    try:
        cycles, _ = ph.enumerate_cycles(h, max_len=int(params.get("do_dai_chu_trinh_max", 6)), max_cycles=400)
        cycles.sort(key=lambda c: (-len(c), [str(x) for x in c]))
        flags = ph.nontrivial_cycles(h, cycles, bien_the=params.get("bien_the_homology"))
        for cyc, ok in zip(cycles, flags):
            if ok is not True:
                continue
            canh = []
            for i in range(len(cyc)):
                a, b = cyc[i], cyc[(i + 1) % len(cyc)]
                d = g[a][b]
                canh.append({"tu": code(a), "den": code(b), "loai": edge_kind(d),
                             "ma_thao_tac": sorted(d.get("ma_thao_tac") or [])})
            cycles_out.append({"chuoi": [code(x) for x in cyc], "canh": canh})
            if len(cycles_out) >= MAX_CHU_TRINH:
                break
    except Exception:
        cycles_out = []
    rows["beta_1"]["minh_chung"] = {"beta_1": comm.get("betti_1"), "bien_the": params.get("bien_the_homology"),
                                    "chu_trinh_khong_bi_lap": cycles_out}
    da = out["df_annot"]
    inside = da[da["source"].isin(ms) & da["target"].isin(ms) & (da["source"] != da["target"])]
    n_fake = int((inside["label"] == "fake").sum())
    top = []
    if n_fake:
        fk = inside[inside["label"] == "fake"]
        ev_col = "su_kien_muon" if "su_kien_muon" in fk.columns else "event_id"
        evs = fk[ev_col].where(fk[ev_col].notna(), fk["event_id"]) if ev_col != "event_id" else fk["event_id"]
        for ev, k in Counter(evs.astype(str)).most_common(5):
            sub = fk[evs.astype(str) == ev]
            top.append({"su_kien": ev, "nguon_key": (sub["nguon_key"].iloc[0] if "nguon_key" in sub.columns else None),
                        "so_luot": int(k)})
    rows["tin_gia"]["minh_chung"] = {"n_fake": n_fake, "n_tuong_tac_noi_bo": int(len(inside)),
                                     "ty_le": round(n_fake / len(inside), 4) if len(inside) else 0.0,
                                     "su_kien_tin_gia_nhieu_nhat": top,
                                     "tieu_chi": comm.get("tieu_chi_5")}
    udf = out.get("user_echo")
    nhan_ct = {}
    if udf is not None and len(udf) and "nhan" in udf.columns:
        sub = udf[udf["node"].isin(ms)]
        nhan_ct = {str(k): int(v) for k, v in sub["nhan"].value_counts().items()}
    rows["ca_nhan"]["minh_chung"] = {"so_thanh_vien_dat": comm.get("so_thanh_vien_dat"),
                                     "so_thanh_vien_du_dl": comm.get("so_thanh_vien_du_dl"),
                                     "theo_nhan": nhan_ct}
    for key, ten, _ in DIEU_KIEN:
        rows[key]["ten"] = ten
    return {"dieu_kien": rows, "so_dieu_kien_dat": _so_dat(rows), "n": n}


def counterfactual_all(out: dict, cids, params: dict) -> dict:
    """Phản chứng "bỏ vá" cho các buồng `cids`: chỉ dòng goc + muon, cùng phân hoạch, cùng ngưỡng cuối."""
    da = out["df_annot"]
    if "loai_dong" not in da.columns:
        return {}
    keep = da["loai_dong"].fillna("goc").isin(["goc", "muon"])
    da_cf = da[keep].reset_index(drop=True)
    res = {}
    if da_cf.empty:
        for cid in cids:
            res[cid] = {"so_dieu_kien_dat": 0, "dieu_kien": {k: {"gia_tri": None, "dat": False} for k, _, _ in DIEU_KIEN},
                        "khong_con_thanh_vien": True}
        return res
    g_cf = gb.build_directed_graph(da_cf)
    part_cf = {n: out["partition"].get(n, -1) for n in g_cf.nodes()}
    internal, external = ed._count_edges_per_community(g_cf, part_cf)
    th = out["thresholds"]
    mode = params.get("che_do_phat_hien", "M2")
    c6_by_cid = {}
    if mode != "M1":
        try:
            udf_cf = ue.compute_user_indicators(da_cf, g_cf, part_cf, params)
            udf_cf, _ = ue.apply_thresholds(udf_cf, params, thresholds=out.get("user_thresholds") or None)
            for cid in cids:
                sub = udf_cf[udf_cf["community_id"] == cid]
                vals = [v for v in sub["dat_ca_nhan"].tolist() if v is not None and v == v]
                k = sum(1 for v in vals if v)
                ty_le = k / max(1, len(vals))
                c6_by_cid[cid] = (round(ty_le, 4), bool(ty_le >= float(params.get("rho", 0.5))
                                                       and k >= int(params.get("so_thanh_vien_dat_toi_thieu", 3))))
        except Exception:
            c6_by_cid = {}
    for cid in cids:
        mem = [n for n in members_of(out["partition"], cid) if n in g_cf]
        if len(mem) < 2:
            res[cid] = {"so_dieu_kien_dat": 0, "dieu_kien": {k: {"gia_tri": None, "dat": False} for k, _, _ in DIEU_KIEN},
                        "khong_con_thanh_vien": True}
            continue
        m = ed._community_metrics(g_cf, mem, internal_edges=internal.get(cid, 0), external_edges=external.get(cid, 0),
                                  bien_the=params.get("bien_the_homology"))
        comm = ed.classify_echo_chambers({cid: m}, th)[cid]
        if mode != "M1":
            ty_le, c6 = c6_by_cid.get(cid, (None, False))
            comm.update(ty_le_thanh_vien_dat=ty_le, dat_dieu_kien_6=c6)
        rows = _cond_rows(comm, th)
        res[cid] = {"so_dieu_kien_dat": _so_dat(rows), "dieu_kien": {k: {"gia_tri": r["gia_tri"], "dat": r["dat"]}
                                                                    for k, r in rows.items()}}
    return res


def node_origin(df) -> dict:
    """node -> {"nguon_key": nguồn chiếm đa số, "tong_hop": chỉ xuất hiện ở dòng tong_hop}."""
    if "nguon_key" not in df.columns:
        return {}
    lo = df["loai_dong"].fillna("goc") if "loai_dong" in df.columns else None
    keys, tong = {}, {}
    for col in ("source", "target"):
        for nd, k, l in zip(df[col].tolist(), df["nguon_key"].tolist(), (lo.tolist() if lo is not None else [None] * len(df))):
            keys.setdefault(nd, Counter())[k] += 1
            t = tong.get(nd, True)
            tong[nd] = t and (l == "tong_hop")
    return {nd: {"nguon_key": c.most_common(1)[0][0], "tong_hop": bool(tong.get(nd))} for nd, c in keys.items()}


def classify_chamber(out: dict, cid, evidence: dict, cf: dict | None, origin: dict) -> dict:
    mem = members_of(out["partition"], cid)
    n = len(mem) or 1
    n_tong = sum(1 for x in mem if (origin.get(x) or {}).get("tong_hop"))
    nguon = Counter((origin.get(x) or {}).get("nguon_key") or "khong_ro" for x in mem)
    by_kind = evidence["dieu_kien"]["mat_do"]["minh_chung"]["theo_loai_dong"]
    tong_canh = sum(by_kind.values())
    ty_le_va = by_kind.get("va", 0) / tong_canh if tong_canh else 0.0
    cf_ok = bool(cf) and cf.get("so_dieu_kien_dat", 0) >= 6 - (1 if evidence["dieu_kien"]["ca_nhan"]["dat"] is None else 0)
    if n_tong / n >= 0.5:
        loai, nho = "tong_hop", []
    elif cf is None or cf_ok:
        loai, nho = "tu_nhien", []
    else:
        loai = "nho_va"
        nho = [k for k, _, _ in DIEU_KIEN
               if evidence["dieu_kien"][k]["dat"] and not cf["dieu_kien"].get(k, {}).get("dat")]
    return {"phan_loai": loai, "dieu_kien_nho_va": nho, "ty_le_canh_va": round(ty_le_va, 4),
            "nguon_thanh_vien": {k: round(v / n, 4) for k, v in nguon.most_common()},
            "ty_le_thanh_vien_tong_hop": round(n_tong / n, 4)}


def member_hash(members) -> str:
    """Dấu vân tay tập thành viên — để nhận lại đúng buồng khi pipeline chạy lại (id cộng đồng có thể đổi)."""
    import hashlib
    return hashlib.sha1("\n".join(sorted(map(str, members))).encode("utf-8")).hexdigest()[:16]


def chamber_records(out: dict, df, code_map: dict, params: dict) -> list[dict]:
    """Hồ sơ mọi buồng của lần chạy cuối: phân loại + minh chứng + phản chứng bỏ vá."""
    cids = sorted((c for c, v in out["classification"].items() if v.get("la_echo_chamber")), key=str)
    if not cids:
        return []
    cf = counterfactual_all(out, cids, params) if "loai_dong" in df.columns else {}
    origin = node_origin(df)
    topics = out.get("community_topics") or {}
    recs = []
    for cid in cids:
        ev = build_evidence(out, cid, code_map, params)
        cls = classify_chamber(out, cid, ev, cf.get(cid) if cf else None, origin)
        for k, r in ev["dieu_kien"].items():
            r["khi_bo_va"] = (cf.get(cid) or {}).get("dieu_kien", {}).get(k, {}) if cf else None
        recs.append({"community_id": cid, **cls, "kich_thuoc": ev["n"],
                     "thanh_vien_hash": member_hash(members_of(out["partition"], cid)),
                     "chu_de_chinh": (topics.get(cid) or {}).get("chu_de_chinh"),
                     "minh_chung": ev, "phan_chung_bo_va": cf.get(cid) if cf else None})
    return recs
