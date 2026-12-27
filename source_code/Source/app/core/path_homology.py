"""
path_homology.py
================
Tính Directed Path Homology bậc 0, 1, 2 theo lý thuyết của Grigor'yan, Lin, Muranov và Yau.

    C0 = tập đỉnh
    C1 = tập cạnh có hướng
    C2 = tập 2-path (a,b,c) với a->b và b->c đều là cạnh

    d1(a,b)   = (b) - (a)
    d2(a,b,c) = (b,c) - (a,c) + (a,b)

    Betti_0 = số đỉnh - rank(d1)      số thành phần liên thông yếu
    Z1      = số cạnh - rank(d1)      số chiều không gian chu trình
    Betti_1 = Z1 - rank(d2)           số chu trình độc lập không bị lấp

Betti_1 cao nghĩa là có nhiều vòng thông tin khép kín, dấu hiệu cấu trúc của buồng âm vang.

Cách tính:
- rank(d1) = số đỉnh - số thành phần liên thông yếu, tính bằng networkx nên không cần dựng ma trận.
- rank(d2) tính bằng khử Gauss thưa trên GF(2^31-1).
- Vượt max_edges hoặc max_dense_two_paths thì trả Betti_1 = Z1 (cận trên) và đặt cờ "xap_xi" = True.
  Mặc định chính xác tới khoảng 200 nghìn cạnh hoặc 2 triệu 2-path.

Hai biến thể (tham số `bien_the`):
- "chinh_quy" (mặc định): bỏ số hạng suy biến (a,a), nên cặp hai chiều a⇄b bị lấp (β₁ = 0).
- "khong_chinh_quy": mỗi cặp a⇄b được đếm là một chu trình (β₁ = 1), giữ để so sánh.

β₁ không đổi khi đảo hướng toàn bộ cạnh.
"""

from __future__ import annotations
import numpy as np
import networkx as nx


DEFAULT_MAX_EDGES = 200_000
DEFAULT_MAX_DENSE_TWO_PATHS = 2_000_000
DEFAULT_MAX_REDUCTION_OPS = 60_000_000
_PRIME = 2_147_483_647
BIEN_THE = ("chinh_quy", "khong_chinh_quy")


def _default_variant() -> str:
    try:
        from .echo_params import load_params
        return load_params()["params"]["bien_the_homology"]
    except Exception:
        return "chinh_quy"


def _check_variant(bien_the):
    if bien_the is None:
        return _default_variant()
    if bien_the not in BIEN_THE:
        raise ValueError(f"bien_the phải là một trong {BIEN_THE}, nhận {bien_the!r}")
    return bien_the


class _BudgetExceeded(Exception):
    pass


def _estimate_two_paths(g: nx.DiGraph) -> int:
    """Cận trên số 2-path (a,b,c) mà không phải liệt kê chúng."""
    total = 0
    for b in g.nodes():
        ip = g.in_degree(b)
        op = g.out_degree(b)
        if g.has_edge(b, b):
            ip -= 1
            op -= 1
        if ip > 0 and op > 0:
            total += ip * op
    return total


def _omega2_columns(g: nx.DiGraph, edge_idx: dict, max_two_paths: int, bien_the: str = "chinh_quy"):
    """Sinh các cột của d2 (dict hàng->hệ số) theo cơ sở tam giác/hình vuông
    (+ cạnh đôi a⇄b với biến thể chính quy)."""
    groups: dict = {}
    columns = []
    count = 0
    truncated = False
    for b in g.nodes():
        succs = [c for c in g.successors(b) if c != b]
        if not succs:
            continue
        for a in g.predecessors(b):
            if a == b:
                continue
            ab = edge_idx[(a, b)]
            for c in succs:
                if c == a:
                    if bien_the == "khong_chinh_quy":
                        groups.setdefault((a, a), []).append((ab, edge_idx[(b, c)]))
                    continue
                count += 1
                if count > max_two_paths:
                    truncated = True
                    break
                bc = edge_idx[(b, c)]
                ac = edge_idx.get((a, c))
                if ac is not None:
                    col = {bc: 1, ab: 1}
                    col[ac] = col.get(ac, 0) - 1
                    columns.append({k: v for k, v in col.items() if v})
                else:
                    groups.setdefault((a, c), []).append((ab, bc))
            if truncated:
                break
        if truncated:
            break
    dim_omega2 = len(columns)
    for members in groups.values():
        if len(members) < 2:
            continue
        ab0, bc0 = members[0]
        for ab_i, bc_i in members[1:]:
            col: dict = {}
            for r, v in ((ab0, 1), (bc0, 1), (ab_i, -1), (bc_i, -1)):
                col[r] = col.get(r, 0) + v
            col = {k: v for k, v in col.items() if v}
            if col:
                columns.append(col)
            dim_omega2 += 1
    if bien_the == "chinh_quy":
        for (a, b), i_ab in edge_idx.items():
            if a == b or not _node_key(a) < _node_key(b):
                continue
            i_ba = edge_idx.get((b, a))
            if i_ba is not None:
                columns.append({i_ab: 1, i_ba: 1})
                dim_omega2 += 1
    return columns, dim_omega2, count, truncated


def _rank_mod_p(columns, max_ops: int) -> int:
    """Rank của ma trận thưa (danh sách cột dict) trên GF(p) bằng khử cột."""
    return len(_pivot_basis(columns, max_ops))


def _pivot_basis(columns, max_ops: int) -> dict:
    """Cơ sở pivot {hàng thấp nhất: cột đã chuẩn hoá} của không gian cột trên GF(p)."""
    p = _PRIME
    pivots: dict = {}
    ops = 0
    for col in columns:
        c = {r: v % p for r, v in col.items() if v % p}
        while c:
            low = max(c)
            piv = pivots.get(low)
            if piv is None:
                inv = pow(c[low], p - 2, p)
                pivots[low] = {r: (v * inv) % p for r, v in c.items()}
                break
            f = c[low]
            for r, v in piv.items():
                nv = (c.get(r, 0) - f * v) % p
                if nv:
                    c[r] = nv
                else:
                    c.pop(r, None)
            ops += len(piv)
            if ops > max_ops:
                raise _BudgetExceeded()
    return pivots


def _in_span(vec: dict, pivots: dict, max_ops: int) -> bool:
    """vec có nằm trong không gian sinh bởi cơ sở pivot không (khử theo hàng thấp nhất)."""
    p = _PRIME
    c = {r: v % p for r, v in vec.items() if v % p}
    ops = 0
    while c:
        low = max(c)
        piv = pivots.get(low)
        if piv is None:
            return False
        f = c[low]
        for r, v in piv.items():
            nv = (c.get(r, 0) - f * v) % p
            if nv:
                c[r] = nv
            else:
                c.pop(r, None)
        ops += len(piv)
        if ops > max_ops:
            raise _BudgetExceeded()
    return True


def _approx_result(n0, n1, est, rank_d1, betti_0, z1, ly_do):
    return {"so_dinh": n0, "so_canh": n1, "so_2paths": est,
            "rank_d1": rank_d1, "rank_d2": None,
            "betti_0": betti_0, "betti_1": max(z1, 0),
            "bi_cat_bot": False, "xap_xi": True,
            "ly_do_xap_xi": f"Vượt giới hạn tính chính xác ({ly_do}); betti_1 là cận trên (= Z1)."}


def compute_path_homology(g: nx.DiGraph,
                          max_two_paths: int = DEFAULT_MAX_DENSE_TWO_PATHS,
                          max_edges: int = DEFAULT_MAX_EDGES,
                          max_dense_two_paths: int = DEFAULT_MAX_DENSE_TWO_PATHS,
                          max_ops: int = DEFAULT_MAX_REDUCTION_OPS,
                          bien_the: str | None = None) -> dict:
    """Tính Betti_0 và Betti_1 của đồ thị có hướng. `bien_the`: "chinh_quy" (mặc định) hoặc "khong_chinh_quy".

    Kết quả chính xác khi đồ thị nằm trong giới hạn. Vượt giới hạn thì trả cận trên Betti_1 = Z1 kèm cờ "xap_xi" = True.
    """
    bien_the = _check_variant(bien_the)
    res = _compute_path_homology(g, max_two_paths, max_edges, max_dense_two_paths, max_ops, bien_the)
    res["bien_the"] = bien_the
    return res


def _compute_path_homology(g, max_two_paths, max_edges, max_dense_two_paths, max_ops, bien_the):
    n0 = g.number_of_nodes()
    n1 = g.number_of_edges()
    if n0 == 0:
        return {"betti_0": 0, "betti_1": 0, "so_dinh": 0, "so_canh": 0,
                "so_2paths": 0, "rank_d1": 0, "rank_d2": 0,
                "bi_cat_bot": False, "xap_xi": False}

    betti_0 = nx.number_weakly_connected_components(g)
    rank_d1 = n0 - betti_0
    z1 = n1 - rank_d1

    if n1 == 0:
        return {"so_dinh": n0, "so_canh": 0, "so_2paths": 0,
                "rank_d1": 0, "rank_d2": 0, "betti_0": betti_0, "betti_1": 0,
                "bi_cat_bot": False, "xap_xi": False}

    est_two_paths = _estimate_two_paths(g)
    limit_2p = min(max_two_paths, max_dense_two_paths)
    if n1 > max_edges or est_two_paths > limit_2p:
        ly_do = (f"{n1} cạnh > {max_edges}" if n1 > max_edges
                 else f"~{est_two_paths} 2-path > {limit_2p}")
        return _approx_result(n0, n1, est_two_paths, rank_d1, betti_0, z1, ly_do)

    edge_idx = {e: i for i, e in enumerate(g.edges())}
    columns, dim_omega2, _, truncated = _omega2_columns(g, edge_idx, limit_2p, bien_the)
    try:
        rank_d2 = _rank_mod_p(columns, max_ops)
    except _BudgetExceeded:
        return _approx_result(n0, n1, est_two_paths, rank_d1, betti_0, z1,
                              "khử Gauss vượt ngân sách tính toán")
    betti_1 = max(z1 - rank_d2, 0)

    return {
        "so_dinh": n0,
        "so_canh": n1,
        "so_2paths": dim_omega2,
        "rank_d1": rank_d1,
        "rank_d2": rank_d2,
        "betti_0": betti_0,
        "betti_1": betti_1,
        "bi_cat_bot": truncated,
        "xap_xi": False,
    }


def compute_per_community_homology(g: nx.DiGraph, partition: dict,
                                    max_two_paths_per_community: int = 200_000,
                                    bien_the: str | None = None) -> dict:
    """Betti theo từng cộng đồng: {community_id: {...}}."""
    bien_the = _check_variant(bien_the)
    communities: dict = {}
    for node, cid in partition.items():
        communities.setdefault(cid, []).append(node)

    result = {}
    for cid, nodes in communities.items():
        subg = g.subgraph(nodes)
        result[cid] = compute_path_homology(subg, max_two_paths=max_two_paths_per_community, bien_the=bien_the)
        result[cid]["so_thanh_vien"] = len(nodes)
    return result


def compute_betti(g: nx.DiGraph, bien_the: str | None = None) -> int:
    """β₁ của g (tiện cho kiểm thử / bộ sinh kịch bản)."""
    return compute_path_homology(g, bien_the=bien_the)["betti_1"]


def _node_key(v):
    return (str(v), repr(v))


def _canonical_cycle(cyc) -> tuple:
    """Xoay chu trình để nút nhỏ nhất (theo str) đứng đầu; giữ chiều cạnh."""
    i = min(range(len(cyc)), key=lambda k: _node_key(cyc[k]))
    return tuple(cyc[i:]) + tuple(cyc[:i])


def enumerate_cycles(h: nx.DiGraph, max_len: int, max_cycles: int) -> tuple[list[tuple], bool]:
    """Liệt kê chu trình có hướng độ dài 3..max_len (không trùng, đã chuẩn hoá).

    Trả (danh_sach, bi_cat); bi_cat = True khi dừng vì chạm max_cycles.
    Chu trình (v0..vk-1) có cạnh vi -> v(i+1 mod k).
    """
    seen: set = set()
    out: list = []
    if max_cycles <= 0:
        return out, True
    for cyc in nx.simple_cycles(h, length_bound=max_len):
        if len(cyc) < 3:
            continue
        c = _canonical_cycle(cyc)
        if c in seen:
            continue
        seen.add(c)
        out.append(c)
        if len(out) >= max_cycles:
            return out, True
    return out, False


def cycles_by_node(cycles) -> dict:
    """{nút: [chỉ số chu trình đi qua nút]}."""
    idx: dict = {}
    for i, cyc in enumerate(cycles):
        for v in cyc:
            idx.setdefault(v, []).append(i)
    return idx


def make_cycle_checker(h: nx.DiGraph, bien_the: str | None = None,
                       max_two_paths: int = DEFAULT_MAX_DENSE_TWO_PATHS,
                       max_ops: int = DEFAULT_MAX_REDUCTION_OPS):
    """Hàm cyc -> True (không bị lấp) / False (bị lấp) / None (vượt ngân sách);
    trả None nếu không dựng được cơ sở ∂₂ trong ngân sách. Cơ sở dựng một lần."""
    bien_the = _check_variant(bien_the)
    if _estimate_two_paths(h) > max_two_paths:
        return None
    edge_idx = {e: i for i, e in enumerate(h.edges())}
    columns, _, _, truncated = _omega2_columns(h, edge_idx, max_two_paths, bien_the)
    if truncated:
        return None
    try:
        pivots = _pivot_basis(columns, max_ops)
    except _BudgetExceeded:
        return None

    def check(cyc):
        vec: dict = {}
        k = len(cyc)
        for i in range(k):
            j = edge_idx.get((cyc[i], cyc[(i + 1) % k]))
            if j is None:
                return None
            vec[j] = vec.get(j, 0) + 1
        try:
            return not _in_span(vec, pivots, max_ops)
        except _BudgetExceeded:
            return None
    return check


def nontrivial_cycles(h: nx.DiGraph, cycles, bien_the: str | None = None,
                      max_two_paths: int = DEFAULT_MAX_DENSE_TWO_PATHS,
                      max_ops: int = DEFAULT_MAX_REDUCTION_OPS) -> list:
    """Với mỗi chu trình: True nếu không bị lấp (vector chu trình ∉ ảnh ∂₂),
    False nếu bị lấp, None nếu vượt ngân sách. Dựng cơ sở pivot một lần."""
    cycles = list(cycles)
    if not cycles:
        return []
    check = make_cycle_checker(h, bien_the, max_two_paths, max_ops)
    if check is None:
        return [None] * len(cycles)
    return [check(c) for c in cycles]


def iter_cycles(h: nx.DiGraph, max_len: int):
    """Sinh lười các chu trình có hướng độ dài 3..max_len (mỗi chu trình một lần)."""
    for cyc in nx.simple_cycles(h, length_bound=max_len):
        if len(cyc) >= 3:
            yield tuple(cyc)


def betti_1_without_node(h: nx.DiGraph, node, bien_the: str | None = None,
                         max_two_paths: int = 200_000):
    """β₁ của h sau khi bỏ `node`, None nếu chỉ tính được xấp xỉ.
    Chỉ để tham khảo vì β₁ không đơn điệu, hiệu β₁(h) − β₁(h − u) có thể âm.
    """
    keep = [v for v in h.nodes() if v != node]
    res = compute_path_homology(h.subgraph(keep), max_two_paths=max_two_paths, bien_the=bien_the)
    return None if res.get("xap_xi") else res["betti_1"]
