"""Bộ sinh kịch bản: tự kiểm β₁ và tất định theo seed."""

import pandas.testing as pdt
import pytest

from core.validation import scenarios as sc


@pytest.mark.parametrize("name", sc.TEN)
def test_invariants_five_seeds(name):
    for seed in range(5):
        s = sc.generate(name, seed)
        assert len(s.df) > 0 and set(s.nhan_dung) >= set(s.df["source"])
        for cid in s.buong_dung:
            assert s.ky_vong_beta1[cid] >= 1


@pytest.mark.parametrize("name", ("S1", "S2", "S5"))
def test_deterministic(name):
    pdt.assert_frame_equal(sc.generate(name, 3).df, sc.generate(name, 3).df)
    assert not sc.generate(name, 3).df.equals(sc.generate(name, 4).df)


def test_pipeline_deterministic():
    from core import pipeline_core as pc
    df = sc.generate("S4", 1).df
    a = pc.run_headless(df, seed=5)["user_echo"]
    b = pc.run_headless(df, seed=5)["user_echo"]
    assert a["nhan"].tolist() == b["nhan"].tolist()
