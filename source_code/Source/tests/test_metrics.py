"""Chỉ số đánh giá — số tính tay."""

import pytest

from core.validation import metrics as m


def test_prf_hand_example():
    r = m.prf({"a", "b", "c"}, {"a", "b", "d"})
    assert (r["tp"], r["fp"], r["fn"]) == (2, 1, 1)
    assert r["precision"] == pytest.approx(2 / 3)
    assert r["recall"] == pytest.approx(2 / 3)
    assert r["f1"] == pytest.approx(2 / 3)


def test_jaccard_and_matching():
    assert m.jaccard({1, 2}, {2, 3}) == pytest.approx(1 / 3)
    assert m.jaccard(set(), set()) is None
    r = m.match_chambers({"p": {1, 2, 3}, "q": {9}}, {"t": {1, 2, 3, 4}})
    assert r["so_khop"] == 1 and r["precision"] == 0.5 and r["recall"] == 1.0


def test_ari_spearman():
    assert m.ari({1: "a", 2: "a", 3: "b"}, {1: 0, 2: 0, 3: 1}) == pytest.approx(1.0)
    assert m.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert m.spearman([1, 2], [1, 2]) is None


def test_bh_and_effect_sizes():
    adj = m.bh([0.01, 0.04, 0.03, None])
    assert adj[3] is None
    assert adj[0] == pytest.approx(0.03) and adj[1] == pytest.approx(0.04) and adj[2] == pytest.approx(0.04)
    assert m.cliffs_delta([3, 4], [1, 2]) == 1.0
    assert m.auc([3, 4], [1, 2]) == 1.0
    assert m.empirical_p(5, [1, 2, 3]) == pytest.approx(0.25)
