"""
community_flow.py
=================
Luồng thông tin bên trong một cộng đồng, dùng cho trang Sơ đồ mạng: ai là nguồn tin, ai phát tán, ai chỉ nhận,
cạnh mang tin giả, tin thật hay hỗn hợp, và các vòng khép kín không bị lấp.

Cạnh dữ liệu u → v là u tương tác với nội dung của v, nên thông tin chảy v → u. Các cạnh trả về đã đổi sang chiều
thông tin: {"tu": người có nội dung, "den": người nhận}.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from . import path_homology as ph

MAX_EDGES = 2500
MAX_CYCLES = 8
VAI_TRO_TEN = {"nguon": "Nguồn tin ban đầu", "phat_tan": "Chỉ phát tán", "trung_gian": "Phát tán & nhận",
               "chi_nhan": "Chỉ nhận", "khong_luong": "Không có luồng trong cộng đồng"}
LOAI_TIN_TEN = {"fake": "Tin giả", "real": "Tin thật", "khac": "Hỗn hợp / khác"}


def edge_label(labels) -> str:
    """Loại tin của 1 cạnh theo nhãn các dòng tạo nên cạnh: ≥ 60% fake → tin giả, ≤ 40% → tin thật, còn lại hỗn hợp."""
    labs = [str(x).lower() for x in (labels or [])]
    known = [x for x in labs if x in ("fake", "real")]
    if not known:
        return "khac"
    r = sum(1 for x in known if x == "fake") / len(known)
    return "fake" if r >= 0.6 else ("real" if r <= 0.4 else "khac")


def compute(cid, graph, partition: dict, classification: dict, df_annot, code_map: dict, params: dict) -> dict:
    mem = sorted((n for n, c in partition.items() if c == cid), key=str)
    ms = set(mem)
    code = lambda x: code_map.get(x, str(x))
    h = graph.subgraph(mem)
    comm = classification.get(cid) or {}

    edges = []
    for u, v, d in h.edges(data=True):
        if u == v:
            continue
        edges.append({"tu": code(v), "den": code(u), "loai_tin": edge_label(d.get("labels")),
                      "hai_chieu": h.has_edge(v, u), "so_lan": int(d.get("weight", 1)),
                      "va": "va" in (d.get("loai") or ())})
    edges.sort(key=lambda e: -e["so_lan"])
    bi_cat = len(edges) > MAX_EDGES
    edges = edges[:MAX_EDGES]
    dem_tin = Counter(e["loai_tin"] for e in edges)

    out_info = {x: sum(1 for p in h.predecessors(x) if p != x) for x in mem}
    in_info = {x: sum(1 for s in h.successors(x) if s != x) for x in mem}
    goc = Counter()
    if df_annot is not None and len(df_annot):
        d = df_annot[df_annot["source"].isin(ms) & df_annot["target"].isin(ms) & (df_annot["source"] != df_annot["target"])]
        srcs, tgts = defaultdict(set), defaultdict(set)
        for s, t, ev in zip(d["source"], d["target"], d["event_id"]):
            srcs[ev].add(s)
            tgts[ev].add(t)
        for ev, ts in tgts.items():
            for r in ts - srcs[ev]:
                goc[r] += 1
    n_goc_min = 1
    nodes = []
    for x in mem:
        o, i = out_info[x], in_info[x]
        if goc.get(x, 0) >= n_goc_min and i == 0:
            vt = "nguon"
        elif o and i:
            vt = "trung_gian"
        elif o:
            vt = "phat_tan"
        elif i:
            vt = "chi_nhan"
        else:
            vt = "khong_luong"
        nodes.append({"ma": code(x), "vai_tro": vt, "so_nguoi_nhan": o, "so_nguon": i, "so_su_kien_khoi_phat": goc.get(x, 0)})
    dem_vt = Counter(n["vai_tro"] for n in nodes)
    nguon = sorted((n for n in nodes if n["so_su_kien_khoi_phat"] > 0),
                   key=lambda n: (n["vai_tro"] != "nguon", -n["so_su_kien_khoi_phat"], -n["so_nguoi_nhan"]))[:10]

    vong = []
    if (comm.get("betti_1") or 0) > 0 and len(mem) <= int(params.get("kich_thuoc_toi_da_P5c", 600)):
        try:
            cyc, _ = ph.enumerate_cycles(h, max_len=int(params.get("do_dai_chu_trinh_max", 6)), max_cycles=300)
            cyc.sort(key=lambda c: (-len(c), [str(x) for x in c]))
            flags = ph.nontrivial_cycles(h, cyc, bien_the=params.get("bien_the_homology"))
            for c, ok in zip(cyc, flags):
                if ok is True:
                    vong.append([code(x) for x in reversed(c)])
                    if len(vong) >= MAX_CYCLES:
                        break
        except Exception:
            vong = []

    st = comm.get("trang_thai_cong_dong") or ("buong" if comm.get("la_echo_chamber") else "binh_thuong")
    n_hai = sum(1 for e in edges if e["hai_chieu"]) // 2
    if st in ("buong", "dau_hieu"):
        cau = (f"{len(vong)} vòng khép kín tiêu biểu (thông tin quay lại người đã phát tán). "
               f"{sum(1 for n in nodes if n['so_su_kien_khoi_phat'])} người khởi phát tin (nguồn tin ban đầu của sự kiện), "
               f"{dem_vt['trung_gian']} người vừa phát tán vừa nhận.")
    else:
        cau = (f"Cộng đồng không có xu hướng khép kín như buồng: {dem_vt['nguon'] + dem_vt['phat_tan']} người chỉ phát tán, "
               f"{dem_vt['chi_nhan']} người chỉ nhận (không có chiều ngược lại), {n_hai} cặp tương tác hai chiều.")
    return {"community_id": cid, "trang_thai_cong_dong": st, "so_thanh_vien": len(mem), "canh": edges,
            "bi_cat_canh": bi_cat, "nut": nodes, "nguon_ban_dau": nguon, "vong_khep_kin": vong,
            "dem_vai_tro": dict(dem_vt), "dem_loai_tin": dict(dem_tin), "so_cap_hai_chieu": n_hai, "cau": cau}
