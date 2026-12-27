"""
Mô hình null: xáo cạnh ngẫu nhiên để kiểm tra buồng có phải do ngẫu nhiên hay không.

Hoán đổi đích của hai cạnh (u1→v1, u2→v2) thành (u1→v2, u2→v1), giữ nguyên bậc vào và bậc ra của mọi đỉnh. Bỏ qua lần đổi
tạo ra tự vòng hoặc cạnh trùng. Nhãn, chủ đề, sự kiện đi theo cạnh.

configuration_null          hoán đổi trên toàn đồ thị (nswap = 10·|E|)
community_preserving_null   chỉ hoán đổi giữa hai cạnh có cùng cộng đồng nguồn và cộng đồng đích, nên giữ số cạnh trong
                            và ngoài của từng cộng đồng

Không dùng networkx.directed_edge_swap vì hàm đó không cho biết cạnh nào đổi sang đâu.
"""

from __future__ import annotations

import random
import warnings

import networkx as nx
import pandas as pd


def _swap(edges: list, blocks: list | None, nswap: int, seed: int, max_tries: int) -> tuple[list, int]:
    rnd = random.Random(seed)
    edges = list(edges)
    present = set(edges)
    by_block: dict = {}
    for i, b in enumerate(blocks or [0] * len(edges)):
        by_block.setdefault(b, []).append(i)
    pools = [ids for ids in by_block.values() if len(ids) >= 2]
    done = tries = 0
    if not pools:
        return edges, 0
    weights = [len(p) for p in pools]
    while done < nswap and tries < max_tries:
        tries += 1
        pool = rnd.choices(pools, weights)[0]
        i, j = rnd.sample(pool, 2)
        (u1, v1), (u2, v2) = edges[i], edges[j]
        if u1 == v2 or u2 == v1 or v1 == v2 or (u1, v2) in present or (u2, v1) in present:
            continue
        present -= {(u1, v1), (u2, v2)}
        present |= {(u1, v2), (u2, v1)}
        edges[i], edges[j] = (u1, v2), (u2, v1)
        done += 1
    return edges, done


def _result(g: nx.DiGraph, old_edges, new_edges, done, nswap):
    h = nx.DiGraph()
    h.add_nodes_from(g.nodes(data=True))
    for (u, v), (a, b) in zip(old_edges, new_edges):
        h.add_edge(a, b, **g[u][v])
    h.graph["so_hoan_doi_thuc_te"] = done
    h.graph["anh_xa"] = dict(zip(old_edges, new_edges))
    if done < nswap:
        warnings.warn(f"Mô hình ngẫu nhiên đối chứng chỉ hoán đổi được {done}/{nswap} lần.")
    return h


def configuration_null(G: nx.DiGraph, seed: int, nswap: int | None = None) -> nx.DiGraph:
    edges = [(u, v) for u, v in G.edges() if u != v]
    g = G.edge_subgraph(edges)
    nswap = 10 * len(edges) if nswap is None else nswap
    new, done = _swap(edges, None, nswap, seed, max_tries=nswap * 20 + 100)
    return _result(g, edges, new, done, nswap)


def community_preserving_null(G: nx.DiGraph, partition: dict, seed: int, nswap: int | None = None) -> nx.DiGraph:
    edges = [(u, v) for u, v in G.edges() if u != v]
    g = G.edge_subgraph(edges)
    blocks = [(partition.get(u), partition.get(v)) for u, v in edges]
    nswap = 10 * len(edges) if nswap is None else nswap
    new, done = _swap(edges, blocks, nswap, seed, max_tries=nswap * 20 + 100)
    return _result(g, edges, new, done, nswap)


def null_dataframe(df: pd.DataFrame, null_g: nx.DiGraph) -> pd.DataFrame:
    """Viết lại dòng dữ liệu theo đồ thị null (các dòng của một cạnh gốc đi theo cạnh null tương ứng)."""
    mapping = null_g.graph["anh_xa"]
    d = df[df["source"] != df["target"]].copy()
    pairs = [mapping.get((s, t), (s, t)) for s, t in zip(d["source"], d["target"])]
    d["source"] = [a for a, _ in pairs]
    d["target"] = [b for _, b in pairs]
    return d.reset_index(drop=True)
