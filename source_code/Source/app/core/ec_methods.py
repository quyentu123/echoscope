"""
ec_methods.py
=============
Các phương pháp phát hiện buồng âm vang trong nghiên cứu, cài trên cùng đồ thị để so với M2.

    CON  Conover et al. (2011)              Label Propagation + đồng nhất quan điểm
    MPR  Morini, Pollacci & Rossetti (2021) Eva (thiếu cdlib thì dùng Louvain) + Purity > 0,7 và Conductance ≤ 0,5
    CIN  Cinelli et al. (2021)              điểm nghiêng cá nhân xᵢ và của hàng xóm xᵢᴺ
    RWC  Garimella et al. (2018)            chia đôi (METIS hoặc Kernighan–Lin) + Random Walk Controversy
    INF  Cossard et al. (2020)              Infomap có hướng + độ nghiêng + RWC (cần gói `infomap`)
    M2   EchoScope                          lấy từ kết quả phân tích, không chạy lại

Cạnh u → v là u tương tác với nội dung của v, tin đi v → u.
Mỗi phương pháp có hai phần: `_build_*` chia cộng đồng và tính chỉ số (chậm), `_decide_*` áp ngưỡng (nhanh). Nhờ vậy
method_bench thử nhiều ngưỡng mà không phải chia lại cộng đồng.
"""

from __future__ import annotations

import math
import importlib.util
import random
import time
from collections import Counter, defaultdict

import networkx as nx
import numpy as np

from . import path_homology as ph

MA = ("CON", "MPR", "CIN", "RWC", "INF", "M2")

THONG_TIN = {
    "CON": {"can_nhan": True, "hop_khi": "Cần xem nhanh mạng chia thành những phe nào, chưa cần kết luận buồng.",
            "ten": "Conover et al. (2011)", "nguon": "Conover et al., ICWSM 2011",
            "url": "https://doi.org/10.1609/icwsm.v5i1.14126",
            "chia": "Lan truyền nhãn (asyn_lpa, hạt giống 42) trên đồ thị vô hướng hoá",
            "buong": "Cộng đồng ≥ 3 người, phía chiếm đa số ≥ 0,7 trong số người có độ nghiêng",
            "ca_nhan": "Chỉ “trong buồng” / “ngoài”", "huong": False, "buoc": [3, 5]},
    "MPR": {"can_nhan": True, "hop_khi": "Có nhãn quan điểm rõ và chỉ cần danh sách cộng đồng đồng nhất, khép kín.",
            "ten": "Morini, Pollacci & Rossetti (2021)", "nguon": "Morini et al., Applied Sciences 2021",
            "url": "https://doi.org/10.3390/app11125390",
            "chia": "Eva (cân bằng độ mô-đun và đồng nhất nhãn)",
            "buong": "Độ thuần > 0,7 và Độ dẫn ≤ 0,5",
            "ca_nhan": "Chỉ “trong buồng” / “ngoài” (nhãn quan điểm −/trung lập/+ dùng để tính độ thuần)",
            "huong": False, "buoc": [3, 5]},
    "CIN": {"can_nhan": True, "hop_khi": "Có nhãn đầy đủ, cần kết quả rất nhanh và chấp nhận báo nhầm ở cụm lan truyền dày.",
            "ten": "Cinelli et al. (2021)", "nguon": "Cinelli et al., PNAS 2021",
            "url": "https://doi.org/10.1073/pnas.2023301118",
            "chia": "Louvain (giống EchoScope)",
            "buong": "≥ 50% thành viên đủ dữ liệu nằm trong vùng buồng (|xᵢ| ≥ τ, |xᵢᴺ| ≥ τ, cùng dấu) và |độ nghiêng TB| ≥ τ",
            "ca_nhan": "Vùng buồng / Lệch môi trường / Trung lập / Thiếu dữ liệu", "huong": True, "buoc": [5, 6, 7]},
    "RWC": {"can_nhan": True, "hop_khi": "Đo mức tranh cãi giữa hai phe của một chủ đề, không dùng để tìm nhiều buồng nhỏ.",
            "ten": "Garimella et al. (2018); Villa et al. (2021)", "nguon": "Garimella et al., ACM TSC 2018",
            "url": "https://doi.org/10.1145/3140565",
            "chia": "Chia đôi mỗi thành phần liên thông yếu ≥ 10 đỉnh bằng METIS",
            "buong": "RWC ≥ 0,5 và độ thuần của phía ≥ 0,7",
            "ca_nhan": "Chỉ “trong buồng” / “ngoài”", "huong": False, "buoc": [3, 5]},
    "INF": {"can_nhan": True, "hop_khi": "Muốn theo dòng chảy thông tin có hướng và có nhãn quan điểm rõ.",
            "ten": "Cossard et al. (2020)", "nguon": "Cossard et al., ICWSM 2020",
            "url": "https://doi.org/10.1609/icwsm.v14i1.7285",
            "chia": "Infomap trên mạng có hướng (theo chiều luồng tin v → u)",
            "buong": "Cộng đồng ≥ 3 người, |độ nghiêng TB| ≥ 0,5 và RWC (cộng đồng so với phần còn lại) ≥ 0,5",
            "ca_nhan": "Chỉ “trong buồng” / “ngoài”", "huong": True, "buoc": [3, 5]},
    "M2": {"can_nhan": False, "hop_khi": "Cần kết luận ít báo nhầm, cần biết từng người là lõi hay rìa, hoặc dữ liệu không có nhãn thật/giả.",
           "ten": "EchoScope", "nguon": "Phương pháp của EchoScope", "url": None,
           "chia": "Louvain",
           "buong": "5 điều kiện (mật độ, khép kín, SCC, β₁ đồng điều đường có hướng, đồng nhất nội dung) + điều kiện 6",
           "ca_nhan": "Lõi / Rìa / Bong bóng / Cạnh buồng / Ngoài / Thiếu dữ liệu", "huong": True,
           "buoc": [3, 4, 5, 6, 7]},
}

THAM_KHAO = [
    {"ten": "Del Vicario et al. (2016), PNAS", "url": "https://doi.org/10.1073/pnas.1517441113",
     "ly_do": "Người dùng phân cực (≥ 95% lượt thích ở một loại trang) và tính đồng nhất của chuỗi lan truyền. "
              "Dữ liệu dạng lượt thích trang Facebook không có trong các bộ dữ liệu đang dùng."},
    {"ten": "Minici et al. (2022), CIKM – ECD", "url": "https://arxiv.org/abs/2208.04620",
     "ly_do": "Mô hình sinh xác suất học đồng thời mạng và chuỗi lan truyền (Generalized EM). "
              "Không có mã sẵn, cài lại vượt phạm vi."},
    {"ten": "Pratelli, Saracco & Petrocchi (2024), PNAS Nexus", "url": "https://doi.org/10.1093/pnasnexus/pgae177",
     "ly_do": "Cộng đồng diễn ngôn và cộng đồng chia sẻ tin, lọc bằng mô hình ngẫu nhiên đối chứng BiCM rồi Louvain. "
              "Cần dữ liệu đường dẫn và tài khoản xác minh, không có trong các bộ dữ liệu hiện tại."},
]

KHAO_SAT = [
    {"ten": "Alatawi et al. (2021) — A survey on echo chambers on social media", "url": "https://arxiv.org/abs/2112.05084"},
    {"ten": "Hartmann et al. (2024) — A systematic review of echo chamber research", "url": "https://arxiv.org/abs/2407.06631"},
    {"ten": "Villa, Pasi & Viviani (2021) — Echo chamber detection and analysis", "url": "https://doi.org/10.1007/s13278-021-00779-3"},
    {"ten": "Ross Arguedas et al. (2022) — Echo chambers, filter bubbles, and polarisation: a literature review", "url": "https://doi.org/10.60625/risj-etxj-7k60"},
    {"ten": "Cinelli et al. (2020) — Echo chambers on social media: a comparative analysis", "url": "https://arxiv.org/abs/2004.09603"},
    {"ten": "Quattrociocchi, Scala & Sunstein (2016) — Echo chambers on Facebook", "url": "https://doi.org/10.2139/ssrn.2795110"},
]

NGUONG_BAI_BAO = {
    "CON": {"dong_nhat": 0.7},
    "MPR": {"purity": 0.7, "conductance": 0.5},
    "CIN": {"tau": 0.5},
    "RWC": {"rwc": 0.5, "purity": 0.7},
    "INF": {"nghieng": 0.5, "rwc": 0.5},
}
LUOI_HIEU_CHINH = {
    "MPR": [{"purity": p, "conductance": c} for p in (0.6, 0.7, 0.8) for c in (0.3, 0.5)],
    "CIN": [{"tau": t} for t in (0.3, 0.5, 0.7)],
    "RWC": [{"rwc": r, "purity": 0.7} for r in (0.3, 0.5, 0.7)],
    "CON": [{"dong_nhat": x} for x in (0.5, 0.7, 0.8)],
    "INF": [{"nghieng": x, "rwc": 0.5} for x in (0.5, 0.7, 0.8)],
}
NHAN_CA_NHAN_TEN = {"trong_buong": "Trong buồng", "ngoai": "Ngoài", "vung_buong": "Vùng buồng",
                    "lech_moi_truong": "Lệch môi trường", "trung_lap": "Trung lập", "thieu_du_lieu": "Thiếu dữ liệu",
                    "loi": "Lõi buồng", "ria": "Rìa buồng", "bong_bong": "Bong bóng cá nhân",
                    "canh_buong": "Đứng cạnh buồng"}
MIN_RWC_WCC = 10
KL_MAX_NODES = 2000


def co_goi(ten: str) -> bool:
    return importlib.util.find_spec(ten) is not None


def leaning(df_annot, tieu_chi_5: str | None = None) -> dict:
    """Độ nghiêng từng người: {"x": {node: float|None}, "che_do": "label"|"stance"|None, "phe": (+, −)}.
    Mỗi dòng (tương tác) có l = +1/−1; xᵢ = trung bình l trên các dòng người đó tham gia (2 đầu cạnh)."""
    if df_annot is None or not len(df_annot) or "loai_phe" not in df_annot.columns:
        return {"x": {}, "che_do": None, "phe": None}
    loai = df_annot["loai_phe"]
    co = {k: int((loai == k).sum()) for k in ("label", "stance")}
    want = "stance" if tieu_chi_5 == "dong_nhat_quan_diem" else "label"
    if not co.get(want):
        want = "stance" if want == "label" else "label"
    if not co.get(want):
        return {"x": {}, "che_do": None, "phe": None}
    sub = df_annot[loai == want]
    if want == "label":
        lab = sub["phe"].astype(str).str.lower()
        plus, minus = "fake", "real"
        sign = np.where(lab == "fake", 1.0, np.where(lab == "real", -1.0, np.nan))
    else:
        top = sub["phe"].value_counts().index.tolist()[:2]
        if len(top) < 2:
            return {"x": {}, "che_do": None, "phe": None}
        plus, minus = top
        sign = np.where(sub["phe"] == plus, 1.0, np.where(sub["phe"] == minus, -1.0, np.nan))
    tot, cnt = defaultdict(float), defaultdict(int)
    for s, t, l in zip(sub["source"], sub["target"], sign):
        if l != l:
            continue
        for n in (s, t):
            tot[n] += l
            cnt[n] += 1
    if not cnt:
        return {"x": {}, "che_do": None, "phe": None}
    return {"x": {n: tot[n] / cnt[n] for n in cnt}, "che_do": want, "phe": (str(plus), str(minus))}


def _side(x):
    return None if x is None else (1 if x > 0 else (-1 if x < 0 else 0))


def _morini_label(x):
    if x is None:
        return None
    y = (x + 1) / 2
    return "-" if y <= 0.3 else ("+" if y >= 0.7 else "0")


def purity(members, x: dict, kind: str = "morini") -> float | None:
    """Tỉ lệ nhãn chiếm đa số trong số thành viên có nhãn (Morini: −/trung lập/+; 'side': dấu của x)."""
    f = _morini_label if kind == "morini" else _side
    labs = [f(x.get(n)) for n in members]
    labs = [v for v in labs if v is not None]
    if not labs:
        return None
    return Counter(labs).most_common(1)[0][1] / len(labs)


def _dominant(members, x):
    labs = [_morini_label(x.get(n)) for n in members]
    labs = [v for v in labs if v is not None]
    return Counter(labs).most_common(1)[0][0] if labs else None


def conductance(ug: nx.Graph, members, vol_total: float | None = None) -> float | None:
    """cạnh cắt / min(vol(C), vol(V∖C)) trên đồ thị vô hướng có trọng số."""
    ms = set(members)
    vol_c = cut = 0.0
    for u in ms:
        for v, d in ug[u].items():
            w = d.get("weight", 1)
            vol_c += w
            if v not in ms:
                cut += w
    if vol_total is None:
        vol_total = 2.0 * ug.size(weight="weight")
    den = min(vol_c, vol_total - vol_c)
    return None if den <= 0 else cut / den


def _undirected(g: nx.DiGraph) -> nx.Graph:
    ug = nx.Graph()
    ug.add_nodes_from(g.nodes())
    for u, v, d in g.edges(data=True):
        if u == v:
            continue
        w = d.get("weight", 1)
        if ug.has_edge(u, v):
            ug[u][v]["weight"] += w
        else:
            ug.add_edge(u, v, weight=w)
    return ug


def _modularity(ug, comms) -> float | None:
    try:
        return round(float(nx.algorithms.community.modularity(ug, [set(c) for c in comms if c], weight="weight")), 4)
    except Exception:
        return None


_DEG_CACHE: dict = {"g": None, "deg": None, "rank": None}


def _wdeg(ug: nx.Graph) -> dict:
    """Bậc có trọng số của mọi đỉnh, tính một lần cho mỗi đồ thị."""
    if _DEG_CACHE["g"] is not ug:
        _DEG_CACHE.update(g=ug, deg=dict(ug.degree(weight="weight")), rank=None)
    return _DEG_CACHE["deg"]


def _rank(ug: nx.Graph) -> list:
    deg = _wdeg(ug)
    if _DEG_CACHE["rank"] is None:
        _DEG_CACHE["rank"] = sorted(ug.nodes(), key=lambda n: (-deg[n], str(n)))
    return _DEG_CACHE["rank"]


RWC_FAST_MIN = 20_000


def rwc(ug: nx.Graph, X, Y, seed: int = 42, n_walk: int = 300, max_steps: int = 60) -> float | None:
    """RWC = P_XX·P_YY − P_XY·P_YX (Garimella et al. 2018). Bước ngẫu nhiên xuất phát ngẫu nhiên ở mỗi phía,
    dừng khi chạm 10% đỉnh bậc cao nhất của một trong hai phía; P_AB = xác suất dừng ở B khi xuất phát ở A.
    Y=None nghĩa là "mọi đỉnh còn lại của ug" (phần bù của X)."""
    if Y is None:
        Xs = {n for n in X if n in ug}
        if ug.number_of_nodes() - len(Xs) >= RWC_FAST_MIN:
            return _rwc_complement(ug, Xs, seed, n_walk, max_steps)
        Y = set(ug.nodes()) - Xs
    X, Y = sorted((n for n in X if n in ug), key=str), sorted((n for n in Y if n in ug), key=str)
    if len(X) < 2 or len(Y) < 2:
        return None
    side = {n: 0 for n in X}
    side.update({n: 1 for n in Y})

    deg = _wdeg(ug)

    def top(nodes):
        k = max(1, int(round(0.1 * len(nodes))))
        return set(sorted(nodes, key=lambda n: (-deg[n], str(n)))[:k])
    absorb = top(X) | top(Y)
    rnd = random.Random(seed)
    P = [[0, 0], [0, 0]]
    ke: dict = {}
    for a, nodes in ((0, X), (1, Y)):
        for _ in range(n_walk):
            v = rnd.choice(nodes)
            for _ in range(max_steps):
                if v in absorb:
                    break
                nb = ke.get(v)
                if nb is None:
                    nb = ke[v] = sorted((w for w in ug.neighbors(v) if w in side), key=str)
                if not nb:
                    break
                v = rnd.choice(nb)
            if v in absorb:
                P[a][side[v]] += 1
    rows = []
    for a in (0, 1):
        s = P[a][0] + P[a][1]
        if not s:
            return None
        rows.append((P[a][0] / s, P[a][1] / s))
    (pxx, pxy), (pyx, pyy) = rows
    return round(pxx * pyy - pxy * pyx, 4)


def _rwc_complement(ug: nx.Graph, Xs: set, seed: int, n_walk: int, max_steps: int) -> float | None:
    """Như rwc() với Y = phần bù của X, nhưng không dựng danh sách/từ điển cỡ toàn đồ thị:
    chọn điểm xuất phát phía Y bằng rút ngẫu nhiên loại trừ X, lấy 10% đỉnh bậc cao nhất của Y
    từ thứ hạng toàn cục đã tính sẵn."""
    allnodes = list(ug.nodes()) if not hasattr(ug, "_rwc_nodes") else ug._rwc_nodes
    rank = _rank(ug)
    ny = len(allnodes) - len(Xs)
    if len(Xs) < 2 or ny < 2:
        return None
    deg = _wdeg(ug)
    kx = max(1, int(round(0.1 * len(Xs))))
    ky = max(1, int(round(0.1 * ny)))
    absorb = set(sorted(Xs, key=lambda n: (-deg[n], str(n)))[:kx])
    picked = 0
    for n in rank:
        if n not in Xs:
            absorb.add(n); picked += 1
            if picked >= ky:
                break
    rnd = random.Random(seed)
    Xl = sorted(Xs, key=str)
    P = [[0, 0], [0, 0]]
    for a in (0, 1):
        for _ in range(n_walk):
            if a == 0:
                v = rnd.choice(Xl)
            else:
                v = rnd.choice(allnodes)
                while v in Xs:
                    v = rnd.choice(allnodes)
            for _ in range(max_steps):
                if v in absorb:
                    break
                nb = list(ug.neighbors(v))
                if not nb:
                    break
                v = rnd.choice(nb)
            if v in absorb:
                P[a][0 if v in Xs else 1] += 1
    rows = []
    for a in (0, 1):
        s = P[a][0] + P[a][1]
        if not s:
            return None
        rows.append((P[a][0] / s, P[a][1] / s))
    (pxx, pxy), (pyx, pyy) = rows
    return round(pxx * pyy - pxy * pyx, 4)


def _bisect(ug_sub: nx.Graph, seed: int = 42):
    """Chia đôi: METIS (pymetis) nếu có, không thì Kernighan–Lin; đồ thị lớn dùng vector Fiedler."""
    nodes = list(ug_sub.nodes())
    if co_goi("pymetis"):
        try:
            import pymetis
            idx = {n: i for i, n in enumerate(nodes)}
            adj = [[idx[v] for v in ug_sub.neighbors(n)] for n in nodes]
            _, parts = pymetis.part_graph(2, adjacency=adj)
            a = {n for n, p in zip(nodes, parts) if p == 0}
            return a, set(nodes) - a, "METIS"
        except Exception:
            pass
    if len(nodes) <= KL_MAX_NODES:
        h = nx.Graph()
        h.add_nodes_from(sorted(nodes, key=str))
        h.add_edges_from(sorted(((*sorted((u, v), key=str), d) for u, v, d in ug_sub.edges(data=True)),
                                key=lambda e: (str(e[0]), str(e[1]))))
        ug_sub = h
        a, b = nx.algorithms.community.kernighan_lin_bisection(ug_sub, weight="weight", seed=seed)
        return set(a), set(b), "Kernighan–Lin"
    try:
        vec = nx.fiedler_vector(ug_sub, weight="weight", method="lanczos", seed=seed)
        med = float(np.median(vec))
        a = {n for n, v in zip(nodes, vec) if v <= med}
        return a, set(nodes) - a, "Fiedler (đồ thị > 2000 đỉnh)"
    except Exception:
        a = set(nodes[: len(nodes) // 2])
        return a, set(nodes) - a, "chia nửa"


def _ctx(st_like: dict, params: dict) -> dict:
    """Phần dùng chung cho mọi phương pháp trên một đồ thị (tính một lần)."""
    g = st_like["graph"]
    th = st_like.get("thresholds") or {}
    lean = leaning(st_like.get("df_annot"), th.get("tieu_chi_5"))
    ug = _undirected(g)
    return {"g": g, "ug": ug, "vol": 2.0 * ug.size(weight="weight"), "lean": lean, "x": lean["x"],
            "partition_web": st_like.get("partition"), "seed": int(params.get("seed", 42)),
            "min_size": int(params.get("kich_thuoc_toi_thieu_cong_dong", 3)), "st": st_like}


def _comms_from_partition(part: dict) -> dict:
    out = defaultdict(set)
    for n, c in part.items():
        out[c].add(n)
    return dict(out)


def _louvain(ctx) -> tuple[dict, str]:
    if ctx["partition_web"]:
        return _comms_from_partition(ctx["partition_web"]), "Louvain (phân hoạch của EchoScope)"
    cs = nx.algorithms.community.louvain_communities(ctx["ug"], weight="weight", seed=ctx["seed"])
    return {i: set(c) for i, c in enumerate(cs)}, "Louvain"


def _x_mean(members, x):
    v = [x[n] for n in members if x.get(n) is not None]
    return (math.fsum(v) / len(v)) if v else None


def _build(ma: str, ctx: dict) -> dict:
    x, ug = ctx["x"], ctx["ug"]
    if ma == "CON":
        cs = nx.algorithms.community.asyn_lpa_communities(ug, weight="weight", seed=ctx["seed"])
        comms = {i: set(c) for i, c in enumerate(sorted(cs, key=lambda c: (-len(c), sorted(map(str, c))[0])))}
        return {"cong_dong": comms, "phong_theo": "Ngưỡng 0,7 chọn theo MPR; bài gốc không nêu ngưỡng",
                "chi_so": {c: {"dong_nhat": purity(m, x, "side"), "nghieng_tb": _x_mean(m, x),
                               "so_co_du_lieu": sum(1 for n in m if x.get(n) is not None)} for c, m in comms.items()}}
    if ma == "MPR":
        eva = co_goi("cdlib")
        comms, how = None, None
        if eva:
            try:
                from cdlib import algorithms as cda
                lab = {n: {"q": _morini_label(x.get(n)) or "0"} for n in ug.nodes()}
                res = cda.eva(ug, lab, alpha=0.8)
                comms = {i: set(c) for i, c in enumerate(res.communities)}
                how = None
            except Exception:
                comms = None
        if comms is None:
            comms, _ = _louvain(ctx)
            how = "Eva → Louvain" + ("" if eva else " (thiếu gói cdlib)")
        how = (how + "; " if how else "") + "Độ dẫn dùng định nghĩa chuẩn cut/min(vol)"
        return {"cong_dong": comms, "phong_theo": how,
                "chi_so": {c: {"purity": purity(m, x, "morini"), "conductance": conductance(ug, m, ctx["vol"]),
                               "nghieng_tb": _x_mean(m, x), "nhan_chu_dao": _dominant(m, x)} for c, m in comms.items()}}
    if ma == "CIN":
        comms, _ = _louvain(ctx)
        g = ctx["g"]
        xn = {}
        for n in g.nodes():
            nb = [x[v] for v in g.successors(n) if v != n and x.get(v) is not None]
            xn[n] = (sum(nb) / len(nb)) if nb else None
        return {"cong_dong": comms, "xn": xn,
                "phong_theo": "Bài gốc đọc buồng từ bản đồ mật độ (x, xᴺ), không có ngưỡng; ngưỡng τ là phỏng theo",
                "chi_so": {c: {"nghieng_tb": _x_mean(m, x), "purity": purity(m, x, "side")} for c, m in comms.items()}}
    if ma == "RWC":
        comms, chi, how = {}, {}, set()
        k = 0
        for comp in sorted(nx.connected_components(ug), key=len, reverse=True):
            if len(comp) < MIN_RWC_WCC:
                for n in comp:
                    comms.setdefault("nho", set()).add(n)
                continue
            a, b, h = _bisect(ug.subgraph(comp), ctx["seed"])
            how.add(h)
            r = rwc(ug.subgraph(comp), a, b, ctx["seed"])
            for side, mem in ((0, a), (1, b)):
                cid = f"T{k}{'AB'[side]}"
                comms[cid] = mem
                chi[cid] = {"rwc": r, "purity": purity(mem, x, "side"), "nghieng_tb": _x_mean(mem, x)}
            k += 1
        pt = None if how == {"METIS"} else "METIS → " + " / ".join(sorted(how or {"Kernighan–Lin"}))
        _DEG_CACHE.update(g=None, deg=None, rank=None)
        return {"cong_dong": comms, "chi_so": chi, "phong_theo": pt}
    if ma == "INF":
        from infomap import Infomap
        g = ctx["g"]
        im = Infomap("--directed --two-level --silent", seed=ctx["seed"])
        ids = {n: i for i, n in enumerate(sorted(g.nodes(), key=str))}
        back = {i: n for n, i in ids.items()}
        for u, v, d in sorted(g.edges(data=True), key=lambda e: (ids[e[0]], ids[e[1]])):
            if u != v:
                im.add_link(ids[v], ids[u], float(d.get("weight", 1)))
        im.run()
        comms = defaultdict(set)
        for node, mod in im.get_modules().items():
            comms[mod].add(back[node])
        comms = dict(comms)
        allnodes = set(g.nodes())
        lon = len(allnodes) >= RWC_FAST_MIN
        chi = {}
        for c, m in comms.items():
            chi[c] = {"nghieng_tb": _x_mean(m, x), "purity": purity(m, x, "side"),
                      "rwc": rwc(ug, m, None if lon else allnodes - m, ctx["seed"]) if len(m) >= 3 and abs(_x_mean(m, x) or 0) >= 0.3 else None}
        _DEG_CACHE.update(g=None, deg=None, rank=None)
        return {"cong_dong": comms, "chi_so": chi, "phong_theo": None}
    raise ValueError(ma)


def _decide(ma: str, b: dict, ctx: dict, ng: dict) -> tuple[dict, dict]:
    """Trả (buong {cid: set}, nhan_ca_nhan {node: nhan})."""
    x, comms, chi = ctx["x"], b["cong_dong"], b["chi_so"]
    mins = ctx["min_size"]
    buong = {}
    if ma == "CON":
        buong = {c: m for c, m in comms.items() if len(m) >= mins and chi[c]["so_co_du_lieu"] >= mins
                 and (chi[c]["dong_nhat"] or 0) >= ng["dong_nhat"]}
    elif ma == "MPR":
        buong = {c: m for c, m in comms.items() if len(m) >= mins and chi[c]["purity"] is not None
                 and chi[c]["nhan_chu_dao"] in ("-", "+")
                 and chi[c]["purity"] > ng["purity"] and chi[c]["conductance"] is not None
                 and chi[c]["conductance"] <= ng["conductance"]}
    elif ma == "RWC":
        buong = {c: m for c, m in comms.items() if c in chi and chi[c]["rwc"] is not None
                 and chi[c]["rwc"] >= ng["rwc"] and (chi[c]["purity"] or 0) >= ng["purity"]}
    elif ma == "INF":
        buong = {c: m for c, m in comms.items() if len(m) >= mins and chi[c]["nghieng_tb"] is not None
                 and abs(chi[c]["nghieng_tb"]) >= ng["nghieng"] and chi[c]["rwc"] is not None
                 and chi[c]["rwc"] >= ng["rwc"]}
    elif ma == "CIN":
        tau, xn = ng["tau"], b["xn"]
        nhan = {}
        for n in ctx["g"].nodes():
            a, c = x.get(n), xn.get(n)
            if a is None or c is None:
                nhan[n] = "thieu_du_lieu"
            elif abs(a) >= tau and abs(c) >= tau and a * c > 0:
                nhan[n] = "vung_buong"
            elif abs(a) >= tau and a * c < 0:
                nhan[n] = "lech_moi_truong"
            else:
                nhan[n] = "trung_lap"
        for c, m in comms.items():
            ok = [n for n in m if nhan[n] != "thieu_du_lieu"]
            if len(m) < mins or not ok:
                continue
            share = sum(1 for n in ok if nhan[n] == "vung_buong") / len(ok)
            chi[c]["ty_le_vung_buong"] = round(share, 4)
            if share >= 0.5 and abs(chi[c]["nghieng_tb"] or 0) >= tau:
                buong[c] = m
        return buong, nhan
    inb = {n for m in buong.values() for n in m}
    return buong, {n: ("trong_buong" if n in inb else "ngoai") for n in ctx["g"].nodes()}


def _m2(ctx: dict) -> dict:
    st = ctx["st"]
    cls = st.get("classification") or {}
    udf = st.get("user_echo")
    nhan = dict(zip(udf["node"], udf["nhan"])) if udf is not None and len(udf) else {}
    comms = _comms_from_partition(st.get("partition") or {})
    buong = {c: comms.get(c, set()) for c, v in cls.items() if v.get("la_echo_chamber")}
    loi = defaultdict(set)
    for n, l in nhan.items():
        if l == "loi":
            loi[(st.get("partition") or {}).get(n)].add(n)
    chi = {c: {"betti_1": v.get("betti_1"), "trang_thai": v.get("trang_thai_cong_dong")} for c, v in cls.items()}
    return {"cong_dong": comms, "buong": buong, "buong_loi": dict(loi), "nhan_ca_nhan": nhan, "chi_so": chi}


def _not_applicable(ma, reason):
    return {"ma": ma, **_info(ma), "phong_theo": None, "ap_dung": False, "ly_do_khong_ap_dung": reason,
            "cong_dong": {}, "buong": {}, "nhan_ca_nhan": {}, "chi_so_cong_dong": {}, "chi_so_tong": {},
            "nguong_dung": {}, "thoi_gian_giay": 0.0}


def _info(ma):
    i = THONG_TIN[ma]
    return {"ten": i["ten"], "nguon": i["nguon"], "url": i["url"]}


def check_applicable(ma: str, ctx: dict) -> str | None:
    if ma == "M2":
        return None if ctx["st"].get("classification") is not None else "Chưa chạy phân tích của EchoScope"
    if not ctx["x"]:
        return "Bộ dữ liệu không có nhãn tin/phe — không tính được độ nghiêng nội dung"
    if ma == "INF" and not co_goi("infomap"):
        return "Thiếu gói infomap — cài `pip install infomap` để bật"
    return None


def run_method(ma: str, st_like: dict, params: dict, nguong: dict | None = None, on_detail=None,
               ctx: dict | None = None, built: dict | None = None) -> dict:
    """st_like: graph (u→v = u tương tác với nội dung v), df_annot, partition, classification, user_echo, thresholds."""
    t0 = time.time()
    ctx = ctx or _ctx(st_like, params)
    why = check_applicable(ma, ctx)
    if why:
        return _not_applicable(ma, why)
    if ma == "M2":
        r = _m2(ctx)
        return {"ma": ma, **_info(ma), "phong_theo": None, "ap_dung": True, "ly_do_khong_ap_dung": None,
                "cong_dong": r["cong_dong"], "buong": r["buong"], "buong_loi": r["buong_loi"],
                "nhan_ca_nhan": r["nhan_ca_nhan"], "chi_so_cong_dong": r["chi_so"], "chi_so_tong": {},
                "nguong_dung": {"phan_vi": params.get("phan_vi")}, "thoi_gian_giay": round(time.time() - t0, 2)}
    if on_detail:
        on_detail(f"{ma}: chia cộng đồng")
    b = built or _build(ma, ctx)
    ng = {**NGUONG_BAI_BAO[ma], **(nguong or {})}
    buong, nhan = _decide(ma, b, ctx, ng)
    return {"ma": ma, **_info(ma), "phong_theo": b.get("phong_theo"), "ap_dung": True, "ly_do_khong_ap_dung": None,
            "cong_dong": b["cong_dong"], "buong": buong, "nhan_ca_nhan": nhan, "chi_so_cong_dong": b["chi_so"],
            "chi_so_tong": {}, "nguong_dung": ng, "thoi_gian_giay": round(time.time() - t0, 2), "_built": b}


def in_chamber(r: dict) -> set:
    """Tập người “trong buồng” để so: M2 = Lõi; phương pháp khác = thành viên các cộng đồng được gọi là buồng."""
    if r["ma"] == "M2":
        return {n for n, l in r["nhan_ca_nhan"].items() if l == "loi"}
    return {n for m in r["buong"].values() for n in m}


def chambers_for_match(r: dict) -> dict:
    return r.get("buong_loi") if r["ma"] == "M2" else r["buong"]


def _jac(a, b):
    a, b = set(a), set(b)
    return None if not a and not b else round(len(a & b) / len(a | b), 4)


def _beta1(g, mem, cap=400):
    if len(mem) > cap:
        return None
    try:
        return ph.compute_betti(g.subgraph(mem))
    except Exception:
        return None


def summarize(results: dict, ctx: dict, web_cls: dict, topics: dict | None = None, code=None) -> dict:
    """Bảng tổng + danh sách buồng + ma trận Jaccard + cấp cá nhân."""
    code = code or (lambda n: str(n))
    g, ug, n_all = ctx["g"], ctx["ug"], ctx["g"].number_of_nodes()
    m2 = results.get("M2")
    m2_in = in_chamber(m2) if m2 and m2["ap_dung"] else set()
    m2_ch = chambers_for_match(m2) if m2 and m2["ap_dung"] else {}
    web_part = ctx["partition_web"] or {}
    rows, chambers = [], {}
    for ma, r in results.items():
        if not r["ap_dung"]:
            rows.append({"ma": ma, "ten": r["ten"], "ap_dung": False, "ly_do": r["ly_do_khong_ap_dung"]})
            continue
        inb = in_chamber(r)
        lst = []
        for cid, mem in sorted(r["buong"].items(), key=lambda kv: -len(kv[1])):
            chi = r["chi_so_cong_dong"].get(cid, {})
            pur = chi.get("purity", chi.get("dong_nhat")) if ma != "M2" else None
            cond = chi.get("conductance") if ma == "MPR" else conductance(ug, mem, ctx["vol"])
            b1 = chi.get("betti_1") if ma == "M2" else _beta1(g, mem)
            wc = Counter(web_part.get(n) for n in mem).most_common(1)
            wcid = wc[0][0] if wc else None
            wv = web_cls.get(wcid) or {}
            truot = [k for k, ok in (wv.get("chi_tiet_dieu_kien") or {}).items() if ok is False]
            lst.append({"id": str(cid), "so_thanh_vien": len(mem), "purity": None if pur is None else round(pur, 3),
                        "conductance": None if cond is None else round(cond, 3), "betti_1": b1,
                        "rwc": chi.get("rwc"), "chu_de": ((topics or {}).get(wcid) or {}).get("chu_de_chinh"),
                        "web_cong_dong": None if wcid is None else str(wcid),
                        "theo_web": wv.get("trang_thai_cong_dong") or ("buong" if wv.get("la_echo_chamber") else "binh_thuong"),
                        "web_truot": truot,
                        "thanh_vien": [{"ma": code(n), "nhan": {p: rr["nhan_ca_nhan"].get(n) for p, rr in results.items()
                                                                 if rr["ap_dung"]}}
                                       for n in sorted(mem, key=str)[:300]]})
        chambers[ma] = lst
        part_comms = [m for m in r["cong_dong"].values()]
        matched = 0
        if ma != "M2":
            from .validation.metrics import match_chambers
            matched = match_chambers(chambers_for_match(r), m2_ch)["so_khop"]
        else:
            matched = len(m2_ch)
        dist = Counter(r["nhan_ca_nhan"].values())
        rows.append({
            "ma": ma, "ten": r["ten"], "ap_dung": True, "phong_theo": r["phong_theo"],
            "so_cong_dong": len([c for c in r["cong_dong"] if c != "nho"]), "so_buong": len(r["buong"]),
            "so_nguoi_trong_buong": len(inb), "ty_le_nguoi": round(len(inb) / n_all, 4) if n_all else None,
            "modularity": _modularity(ug, part_comms),
            "purity_tb": _mean([c["purity"] for c in lst]), "conductance_tb": _mean([c["conductance"] for c in lst]),
            "betti_1_tb": _mean([c["betti_1"] for c in lst]), "rwc_tb": _mean([c["rwc"] for c in lst]),
            "jaccard_loi_m2": _jac(inb, m2_in) if m2_in or inb else None,
            "so_buong_trung_m2": matched, "so_nguoi_them": len(inb - m2_in), "so_nguoi_thieu": len(m2_in - inb),
            "phan_bo_nhan": dict(dist), "thoi_gian_giay": r["thoi_gian_giay"], "nguong_dung": r["nguong_dung"]})
    ok = [ma for ma, r in results.items() if r["ap_dung"]]
    sets = {ma: in_chamber(results[ma]) for ma in ok}
    mat = [[_jac(sets[a], sets[b]) for b in ok] for a in ok]
    cross = []
    if m2 and m2["ap_dung"]:
        for nh in ("ria", "bong_bong", "canh_buong"):
            ppl = sorted((n for n, l in m2["nhan_ca_nhan"].items() if l == nh), key=str)
            row = {"nhan_m2": nh, "so_nguoi": len(ppl), "theo_pp": {}, "vi_du": []}
            for ma in ok:
                if ma == "M2":
                    continue
                row["theo_pp"][ma] = dict(Counter(results[ma]["nhan_ca_nhan"].get(n, "ngoai") for n in ppl))
            for n in ppl[:20]:
                row["vi_du"].append({"ma": code(n), **{ma: results[ma]["nhan_ca_nhan"].get(n) for ma in ok if ma != "M2"}})
            cross.append(row)
    return {"bang": rows, "buong": chambers, "ma_tran": {"pp": ok, "jaccard": mat}, "ca_nhan_cheo": cross,
            "do_nghieng": {"che_do": ctx["lean"]["che_do"], "phe": ctx["lean"]["phe"],
                           "so_nguoi_co_x": len(ctx["x"])}}


def _mean(v):
    v = [a for a in v if a is not None]
    return round(sum(v) / len(v), 4) if v else None


def user_reasons(node, results: dict, ctx: dict, st: dict) -> list:
    """Nhãn 1 người theo mọi phương pháp + lý do."""
    x = ctx["x"].get(node)
    out = []
    for ma, r in results.items():
        if not r.get("ap_dung"):
            out.append({"ma": ma, "ten": r["ten"], "nhan": None, "ly_do": r.get("ly_do_khong_ap_dung")})
            continue
        nhan = r["nhan_ca_nhan"].get(node)
        cid = next((c for c, m in r["cong_dong"].items() if node in m), None)
        chi = r["chi_so_cong_dong"].get(cid, {}) if cid is not None else {}
        f = lambda v: "—" if v is None else f"{v:.2f}"
        if ma == "M2":
            udf = st.get("user_echo")
            row = udf[udf["node"] == node].to_dict("records") if udf is not None else []
            rr = row[0] if row else {}
            why = "P1–P6: " + ", ".join(f"{k}={f(rr.get(k)) if isinstance(rr.get(k), float) else rr.get(k, '—')}"
                                        for k in ("P1", "P2", "P3", "P4", "P5", "P6"))
        elif ma == "CIN":
            why = f"xᵢ = {f(x)}, xᵢᴺ = {f(r['_built']['xn'].get(node))} (τ = {r['nguong_dung']['tau']})"
        elif ma == "MPR":
            why = f"cộng đồng {cid}: độ thuần {f(chi.get('purity'))}, độ dẫn {f(chi.get('conductance'))}"
        elif ma == "RWC":
            why = f"phía {cid}: RWC {f(chi.get('rwc'))}, độ thuần {f(chi.get('purity'))}"
        elif ma == "CON":
            why = f"cộng đồng LPA {cid}: đồng nhất {f(chi.get('dong_nhat'))}, xᵢ = {f(x)}"
        else:
            why = f"mô-đun {cid}: độ nghiêng TB {f(chi.get('nghieng_tb'))}, RWC {f(chi.get('rwc'))}"
        out.append({"ma": ma, "ten": r["ten"], "nhan": nhan, "ten_nhan": NHAN_CA_NHAN_TEN.get(nhan, nhan),
                    "cong_dong": None if cid is None else str(cid), "ly_do": why})
    return out
