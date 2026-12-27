"""
graph_builder.py
================
Chuyển DataFrame thành đồ thị có hướng NetworkX.

Mỗi cạnh source -> target là một hành động (follow, retweet, reply, mention...), mang theo event_id và label để tính tỉ
lệ tin giả của cộng đồng.
"""

from __future__ import annotations
import networkx as nx
import pandas as pd


def build_directed_graph(df: pd.DataFrame) -> nx.DiGraph:
    """Dựng đồ thị có hướng từ bảng cạnh (source, target, relation, event_id, label).
    Cặp (source, target) xuất hiện nhiều lần được gộp thành một cạnh: "weight" là số lần, kèm danh sách event_id và label.
    """
    g = nx.DiGraph()

    sources = df["source"].tolist()
    targets = df["target"].tolist()
    relations = df["relation"].tolist()
    event_ids = df["event_id"].tolist()
    labels = df["label"].tolist()

    loai_col = df["loai_dong"].tolist() if "loai_dong" in df.columns else None
    ma_col = df["ma_thao_tac"].tolist() if "ma_thao_tac" in df.columns else None

    for k, (u, v, rel, ev, lab) in enumerate(zip(sources, targets, relations, event_ids, labels)):
        if g.has_edge(u, v):
            data = g[u][v]
            data["weight"] += 1
            data["events"].append(ev)
            data["labels"].append(lab)
        else:
            g.add_edge(
                u, v,
                weight=1,
                relation=rel,
                events=[ev],
                labels=[lab],
            )
            data = g[u][v]
        if loai_col is not None:
            lo = loai_col[k]
            data.setdefault("loai", set()).add(lo if isinstance(lo, str) and lo else "goc")
            ma = ma_col[k] if ma_col is not None else None
            if isinstance(ma, str) and ma:
                data.setdefault("ma_thao_tac", set()).add(ma)

    _annotate_node_fake_exposure(g)
    _annotate_node_stance(g, df)
    return g


def _annotate_node_stance(g: nx.DiGraph, df: pd.DataFrame) -> None:
    """Gắn thuộc tính "stance" cho node nếu dữ liệu có cột source_stance/target_stance."""
    for node_col, stance_col in (("source", "source_stance"), ("target", "target_stance")):
        if stance_col not in df.columns:
            continue
        for node, stance in zip(df[node_col].tolist(), df[stance_col].tolist()):
            if isinstance(stance, str) and stance and "stance" not in g.nodes[node]:
                g.nodes[node]["stance"] = stance


def _annotate_node_fake_exposure(g: nx.DiGraph) -> None:
    """Với mỗi node, tính tỉ lệ % nội dung Fake trong các sự kiện liên quan tới nó."""
    for node in g.nodes():
        labels = []
        for _, _, data in g.out_edges(node, data=True):
            labels.extend(data.get("labels", []))
        for _, _, data in g.in_edges(node, data=True):
            labels.extend(data.get("labels", []))
        if labels:
            fake_ratio = sum(1 for x in labels if x == "fake") / len(labels)
        else:
            fake_ratio = 0.0
        g.nodes[node]["fake_exposure_ratio"] = round(fake_ratio, 4)
        g.nodes[node]["n_interactions"] = len(labels)


def graph_basic_stats(g: nx.DiGraph) -> dict:
    """Thống kê nhanh về đồ thị — hiển thị ngay sau bước dựng đồ thị trên UI."""
    n_nodes = g.number_of_nodes()
    n_edges = g.number_of_edges()
    density = nx.density(g) if n_nodes > 1 else 0.0
    n_scc = nx.number_strongly_connected_components(g)
    largest_scc = max((len(c) for c in nx.strongly_connected_components(g)), default=0)
    return {
        "so_dinh": n_nodes,
        "so_canh": n_edges,
        "mat_do_toan_do_thi": round(density, 6),
        "so_thanh_phan_lien_thong_manh": n_scc,
        "kich_thuoc_scc_lon_nhat": largest_scc,
    }


def to_vis_json(g: nx.DiGraph, community_map: dict | None = None,
                 echo_flags: dict | None = None, anonymize: bool = True,
                 code_map: dict | None = None) -> dict:
    """
    Xuất đồ thị sang định dạng JSON phù hợp cho thư viện vis-network ở frontend.
    Mặc định ẩn danh: tên node thật sẽ được thay bằng mã dạng U0001, U0002...

    code_map: nếu truyền vào (từ core.user_codec.build_code_map), dùng chính
        bảng mã này để đảm bảo khớp với mã hiển thị ở trang xem dữ liệu. Nếu
        không truyền, tự đánh số theo thứ tự duyệt node của đồ thị (vẫn nhất
        quán nội bộ, chỉ không đảm bảo khớp với bảng dữ liệu bên ngoài).
    """
    id_map = {}
    nodes = []
    for i, node in enumerate(g.nodes()):
        if anonymize:
            anon_id = code_map.get(node, f"U{i:04d}") if code_map else f"U{i:04d}"
        else:
            anon_id = str(node)
        id_map[node] = anon_id
        comm = community_map.get(node) if community_map else None
        is_echo = bool(echo_flags.get(comm, False)) if (echo_flags and comm is not None) else False
        nodes.append({
            "id": anon_id,
            "real_id": str(node),
            "group": comm if comm is not None else -1,
            "fake_exposure_ratio": g.nodes[node].get("fake_exposure_ratio", 0.0),
            "n_interactions": g.nodes[node].get("n_interactions", 0),
            "is_echo_chamber": is_echo,
        })

    edges = []
    for u, v, data in g.edges(data=True):
        edges.append({
            "from": id_map[u],
            "to": id_map[v],
            "weight": data.get("weight", 1),
            "relation": data.get("relation", ""),
        })

    return {"nodes": nodes, "edges": edges, "id_map_size": len(id_map), "id_map": {str(k): v for k, v in id_map.items()}}