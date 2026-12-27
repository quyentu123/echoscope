"""Luồng thông tin trong 1 cộng đồng cho trang Đồ thị (vai trò, loại tin của cạnh, vòng khép kín)."""

from conftest import DOC01_PARTITION, doc01_params
from core import community_flow as cf
from core import graph_builder as gb
from core import path_homology as ph
from core import topic_profile as tp


def _setup(doc01_df):
    d, _ = tp.annotate_basic(doc01_df)
    g = gb.build_directed_graph(d)
    h = g.subgraph([n for n, c in DOC01_PARTITION.items() if c == 0])
    b1 = ph.compute_betti(h)
    cls = {0: {"la_echo_chamber": True, "trang_thai_cong_dong": "buong", "betti_1": b1},
           2: {"la_echo_chamber": False, "trang_thai_cong_dong": "binh_thuong", "betti_1": 0}}
    return d, g, cls


def test_edge_label():
    assert cf.edge_label(["fake", "fake", "real"]) == "fake"
    assert cf.edge_label(["real", "real", "fake"]) == "real"
    assert cf.edge_label(["fake", "real"]) == "khac"
    assert cf.edge_label([]) == "khac"
    assert cf.edge_label(None) == "khac"


def test_edges_are_in_information_direction(doc01_df):
    d, g, cls = _setup(doc01_df)
    r = cf.compute(0, g, DOC01_PARTITION, cls, d, {}, doc01_params())
    mem = {n for n, c in DOC01_PARTITION.items() if c == 0}
    expect = {(v, u) for u, v in g.subgraph(mem).edges() if u != v}
    assert {(e["tu"], e["den"]) for e in r["canh"]} == expect
    assert all(e["loai_tin"] in ("fake", "real", "khac") for e in r["canh"])
    assert all(e["hai_chieu"] == ((e["den"], e["tu"]) in expect) for e in r["canh"])


def test_roles_match_degrees(doc01_df):
    d, g, cls = _setup(doc01_df)
    r = cf.compute(0, g, DOC01_PARTITION, cls, d, {}, doc01_params())
    sends = {e["tu"] for e in r["canh"]}
    gets = {e["den"] for e in r["canh"]}
    for n in r["nut"]:
        s, t = n["ma"] in sends, n["ma"] in gets
        if n["vai_tro"] == "trung_gian":
            assert s and t
        elif n["vai_tro"] == "phat_tan":
            assert s and not t
        elif n["vai_tro"] == "chi_nhan":
            assert t and not s
        elif n["vai_tro"] == "nguon":
            assert not t and n["so_su_kien_khoi_phat"] > 0
    assert sum(r["dem_vai_tro"].values()) == r["so_thanh_vien"] == 5
    assert all(s["so_su_kien_khoi_phat"] > 0 for s in r["nguon_ban_dau"])


def test_cycles_follow_information_edges(doc01_df):
    d, g, cls = _setup(doc01_df)
    r = cf.compute(0, g, DOC01_PARTITION, cls, d, {}, doc01_params())
    info = {(e["tu"], e["den"]) for e in r["canh"]}
    for c in r["vong_khep_kin"]:
        assert len(c) >= 3
        assert all((c[k], c[(k + 1) % len(c)]) in info for k in range(len(c)))


def test_non_chamber_sentence(doc01_df):
    d, g, cls = _setup(doc01_df)
    r = cf.compute(2, g, DOC01_PARTITION, cls, d, {}, doc01_params())
    assert r["vong_khep_kin"] == []
    assert "không có xu hướng khép kín" in r["cau"]
