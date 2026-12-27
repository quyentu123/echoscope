"""
baseline_methods.py
===================
Ba thuật toán chia cộng đồng kinh điển (Louvain, Label Propagation, Girvan-Newman) dùng làm mốc so sánh với
Directed Path Homology.

Cả ba không dùng hướng của cạnh nên chạy trên bản đồ thị vô hướng hoá (g.to_undirected()).
"""

from __future__ import annotations
import time
import networkx as nx
try:
    import community as community_louvain
except ImportError:
    community_louvain = None


def _louvain_once(ug: nx.Graph, resolution: float, seed: int | None = 42) -> dict:
    if community_louvain is not None:
        return community_louvain.best_partition(ug, random_state=seed, resolution=resolution)
    comms = nx.community.louvain_communities(ug, seed=seed, resolution=resolution)
    return {n: i for i, c in enumerate(comms) for n in c}


def run_louvain(g: nx.DiGraph, resolution: float = 1.0, per_component: bool = True,
                seed: int | None = 42) -> dict:
    """Louvain — tối ưu modularity.

    per_component=True: chạy riêng cho từng thành phần liên thông yếu rồi ghép
    lại. Tránh "giới hạn độ phân giải" của modularity: khi ghép nhiều nguồn dữ
    liệu rời nhau, các cộng đồng nhỏ nhưng rất dày ở một thành phần bị gộp mất
    chỉ vì tổng số cạnh của cả đồ thị lớn. resolution > 1 -> cộng đồng nhỏ hơn.
    """
    t0 = time.time()
    ug = g.to_undirected()
    partition: dict = {}
    if per_component:
        offset = 0
        for comp in sorted(nx.connected_components(ug), key=len, reverse=True):
            if len(comp) <= 2:
                for n in comp:
                    partition[n] = offset
                offset += 1
                continue
            order = [n for n in ug.nodes if n in comp]
            h = nx.Graph()
            h.add_nodes_from(order)
            h.add_edges_from((u, v, d) for u in order for v, d in ug.adj[u].items() if v in comp)
            sub = _louvain_once(h, resolution, seed)
            remap = {}
            for n, c in sub.items():
                if c not in remap:
                    remap[c] = offset + len(remap)
                partition[n] = remap[c]
            offset += len(remap)
    else:
        partition = _louvain_once(ug, resolution, seed)
    if community_louvain is not None:
        modularity = community_louvain.modularity(partition, ug)
    else:
        groups: dict = {}
        for n, c in partition.items():
            groups.setdefault(c, set()).add(n)
        modularity = nx.community.modularity(ug, list(groups.values()))
    return {
        "ten": "Louvain",
        "partition": partition,
        "so_cong_dong": len(set(partition.values())),
        "modularity": round(modularity, 4),
        "thoi_gian_giay": round(time.time() - t0, 4),
    }


def run_label_propagation(g: nx.DiGraph) -> dict:
    """Label Propagation — mỗi node đổi nhãn theo đa số hàng xóm."""
    t0 = time.time()
    ug = g.to_undirected()
    communities = list(nx.algorithms.community.asyn_lpa_communities(ug, seed=42))
    partition = {}
    for cid, nodes in enumerate(communities):
        for n in nodes:
            partition[n] = cid
    modularity = nx.algorithms.community.modularity(ug, communities)
    return {
        "ten": "Label Propagation",
        "partition": partition,
        "so_cong_dong": len(communities),
        "modularity": round(modularity, 4),
        "thoi_gian_giay": round(time.time() - t0, 4),
    }


def run_girvan_newman(g: nx.DiGraph, max_communities: int = 6, node_cap: int = 400) -> dict:
    """Girvan-Newman: cắt dần cạnh có betweenness cao nhất.
    Độ phức tạp O(m^2 n) nên chỉ chạy khi số đỉnh không quá node_cap, lớn hơn thì trả cảnh báo.
    """
    t0 = time.time()
    ug = g.to_undirected()
    if ug.number_of_nodes() > node_cap:
        return {
            "ten": "Girvan-Newman",
            "partition": {},
            "so_cong_dong": 0,
            "modularity": None,
            "thoi_gian_giay": 0.0,
            "canh_bao": (
                f"Đồ thị có {ug.number_of_nodes()} đỉnh, vượt ngưỡng an toàn "
                f"{node_cap} đỉnh cho Girvan-Newman (độ phức tạp rất cao). "
                f"Bỏ qua thuật toán này để tránh treo hệ thống — đây cũng là "
                f"nhược điểm thực tế của Girvan-Newman."
            ),
        }

    comp_gen = nx.algorithms.community.girvan_newman(ug)
    best_partition, best_modularity, best_communities = {}, -1, []
    for i, communities in enumerate(comp_gen):
        if i >= max_communities:
            break
        communities = [set(c) for c in communities]
        mod = nx.algorithms.community.modularity(ug, communities)
        if mod > best_modularity:
            best_modularity = mod
            best_communities = communities

    for cid, nodes in enumerate(best_communities):
        for n in nodes:
            best_partition[n] = cid

    return {
        "ten": "Girvan-Newman",
        "partition": best_partition,
        "so_cong_dong": len(best_communities),
        "modularity": round(best_modularity, 4) if best_modularity > -1 else None,
        "thoi_gian_giay": round(time.time() - t0, 4),
    }


def run_all_baselines(g: nx.DiGraph, skip_girvan_newman_over: int = 400) -> dict:
    """Chạy cả 3 baseline, trả về dict gộp — dùng cho trang So sánh thuật toán."""
    results = {
        "louvain": run_louvain(g),
        "label_propagation": run_label_propagation(g),
        "girvan_newman": run_girvan_newman(g, node_cap=skip_girvan_newman_over),
    }
    return results
