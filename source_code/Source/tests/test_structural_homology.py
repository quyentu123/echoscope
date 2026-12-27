"""
Các đồ thị nhỏ có đáp án β₁ tính tay.

Mỗi ca ghi giá trị theo hai biến thể: (chinh_quy, khong_chinh_quy).
"""

import networkx as nx
import pytest

from core import path_homology as ph


def _bi(pairs):
    return [(a, b) for a, b in pairs] + [(b, a) for a, b in pairs]


CASES = {
    "cap_hai_chieu": ([("a", "b"), ("b", "a")], 0, 1),
    "vong_3": ([("a", "b"), ("b", "c"), ("c", "a")], 1, 1),
    "vong_4": ([("a", "b"), ("b", "c"), ("c", "d"), ("d", "a")], 1, 1),
    "vong_5": ([(i, (i + 1) % 5) for i in range(5)], 1, 1),
    "tam_giac_bac_cau": ([("a", "b"), ("b", "c"), ("a", "c")], 0, 0),
    "hinh_vuong": ([("a", "b"), ("b", "d"), ("a", "c"), ("c", "d")], 0, 0),
    "duong_hai_chieu": (_bi([("a", "b"), ("b", "c")]), 0, 1),
    "tam_giac_hai_chieu": (_bi([("a", "b"), ("b", "c"), ("c", "a")]), 0, 0),
    "hinh_vuong_hai_chieu": (_bi([("a", "b"), ("b", "c"), ("c", "d"), ("d", "a")]), 0, 1),
    "vong_3_co_canh_nguoc": ([("a", "b"), ("b", "c"), ("c", "a"), ("b", "a")], 0, 1),
    "ngoi_sao_ra": ([("a", "b"), ("a", "c"), ("a", "d")], 0, 0),
    "cay": ([("r", "a"), ("r", "b"), ("a", "c"), ("a", "d"), ("b", "e")], 0, 0),
    "dag": ([("a", "b"), ("a", "c"), ("b", "d"), ("c", "d"), ("d", "e"), ("b", "e")], 0, 0),
    "hai_vong_chung_canh": ([("a", "b"), ("b", "c"), ("c", "a"), ("b", "d"), ("d", "e"), ("e", "a")], 2, 2),
    "hai_vong_chung_canh_co_hinh_vuong": ([("a", "b"), ("b", "c"), ("c", "a"), ("b", "d"), ("d", "a")], 1, 1),
}


@pytest.mark.parametrize("bien_the", ["chinh_quy", "khong_chinh_quy"])
@pytest.mark.parametrize("name", sorted(CASES))
def test_betti1_table(name, bien_the):
    edges, b_cq, b_kcq = CASES[name]
    expect = b_cq if bien_the == "chinh_quy" else b_kcq
    g = nx.DiGraph(edges)
    rev = nx.DiGraph([(v, u) for u, v in edges])
    res = ph.compute_path_homology(g, bien_the=bien_the)
    assert res["betti_1"] == expect
    assert res["bien_the"] == bien_the
    assert ph.compute_betti(rev, bien_the) == expect


def test_invalid_variant():
    with pytest.raises(ValueError):
        ph.compute_path_homology(nx.DiGraph([(1, 2)]), bien_the="xyz")
