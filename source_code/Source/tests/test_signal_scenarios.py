"""Kết quả mong đợi trên kịch bản tổng hợp (chế độ nhanh, 2 seed)."""
import pytest

from core.validation import baselines as bl
from core.validation import scenarios as sc

SEEDS = (7500, 7501)


def _stats(name, seed):
    s = sc.generate(name, seed)
    prep = bl.prepare(s.df, None, seed)
    return bl.signal_stats(prep, None, s.buong_dung)


@pytest.mark.parametrize("name", ["S2", "S5", "S6"])
@pytest.mark.parametrize("seed", SEEDS)
def test_traps_never_marked(name, seed):
    assert _stats(name, seed)["so_cd_dau_hieu"] == 0


@pytest.mark.parametrize("name", ["S1", "S4", "S8"])
@pytest.mark.parametrize("seed", SEEDS)
def test_true_chambers_are_chamber_or_signal(name, seed):
    st = _stats(name, seed)["trang_thai_buong_that"]
    assert st and all(v in ("buong", "dau_hieu") for v in st.values()), st


@pytest.mark.parametrize("name", ["S3", "S7"])
def test_reported_only(name):
    st = _stats(name, SEEDS[0])
    assert st["so_cd_dau_hieu"] >= 0 and isinstance(st["trang_thai_buong_that"], dict)
