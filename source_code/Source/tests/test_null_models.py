"""Mô hình null: bảo toàn bậc và số cạnh trong/ngoài cộng đồng."""

from collections import Counter

from core import graph_builder as gb
from core.validation import null_models as nm
from core.validation import scenarios as sc


def _graph():
    df = sc.generate("S1", 2).df
    return df, gb.build_directed_graph(df)


def _blocks(g, part):
    return Counter((part[u], part[v]) for u, v in g.edges())


def test_configuration_preserves_degrees():
    _, g = _graph()
    h = nm.configuration_null(g, seed=1)
    g2 = g.edge_subgraph([(u, v) for u, v in g.edges() if u != v])
    for n in g2.nodes():
        assert h.in_degree(n) == g2.in_degree(n) and h.out_degree(n) == g2.out_degree(n)
    assert all(u != v for u, v in h.edges())
    assert h.number_of_edges() == g2.number_of_edges()
    assert h.graph["so_hoan_doi_thuc_te"] > 0
    assert set(h.edges()) != set(g2.edges())


def test_community_preserving():
    _, g = _graph()
    part = {n: (n.split("_")[0] if "_" in n else "nen") for n in g.nodes()}
    h = nm.community_preserving_null(g, part, seed=2)
    assert _blocks(h, part) == _blocks(g.edge_subgraph([(u, v) for u, v in g.edges() if u != v]), part)
    for n in h.nodes():
        assert h.in_degree(n) == g.in_degree(n) - int(g.has_edge(n, n))


def test_null_dataframe_keeps_rows():
    df, g = _graph()
    h = nm.configuration_null(g, seed=3)
    d = nm.null_dataframe(df, h)
    assert len(d) == int((df["source"] != df["target"]).sum())
    assert sorted(d["label"]) == sorted(df.loc[df["source"] != df["target"], "label"])
    assert set(zip(d["source"], d["target"])) == set(h.edges())
