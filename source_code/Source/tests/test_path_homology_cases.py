"""Các hàm chu trình của path_homology."""

import networkx as nx

from core import path_homology as ph


def _ring(k):
    return nx.DiGraph([(i, (i + 1) % k) for i in range(k)])


def test_nontrivial_simple_cycles():
    for k in (3, 4, 5):
        h = _ring(k)
        cycles, cut = ph.enumerate_cycles(h, 6, 100)
        assert len(cycles) == 1 and not cut
        assert ph.nontrivial_cycles(h, cycles, "chinh_quy") == [True]


def test_shortcut_fills_cycle():
    h = nx.DiGraph([("a", "b"), ("b", "c"), ("c", "a"), ("b", "a")])
    cycles, _ = ph.enumerate_cycles(h, 6, 100)
    assert len(cycles) == 1
    assert ph.nontrivial_cycles(h, cycles, "chinh_quy") == [False]


def test_enumerate_no_length2_no_duplicates():
    h = nx.DiGraph([(a, b) for a in "abcd" for b in "abcd" if a != b])
    cycles, cut = ph.enumerate_cycles(h, 6, 10_000)
    assert not cut
    assert all(len(c) >= 3 for c in cycles)
    assert len(cycles) == len(set(cycles))
    assert len(cycles) == 14


def test_enumerate_cut_and_index():
    h = nx.DiGraph([(a, b) for a in range(6) for b in range(6) if a != b])
    cycles, cut = ph.enumerate_cycles(h, 6, 5)
    assert cut and len(cycles) == 5
    idx = ph.cycles_by_node(cycles)
    assert all(i < 5 for lst in idx.values() for i in lst)


def test_betti_without_node():
    h = _ring(4)
    assert ph.betti_1_without_node(h, 0, "chinh_quy") == 0
