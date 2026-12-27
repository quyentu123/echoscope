"""Tham số tập trung."""

import pytest

from core import echo_params as ep


def test_defaults_and_hash():
    p = ep.get_params()
    assert p["bien_the_homology"] == "chinh_quy" and p["phan_vi"] == 70
    assert len(ep.params_hash(p)) == 8
    assert ep.params_hash(p) == ep.params_hash(dict(p))


def test_override_and_unknown():
    r = ep.load_params({"phan_vi": 80, "khong_ton_tai": 1})
    assert r["params"]["phan_vi"] == 80
    assert r["bo_qua"] == ["khong_ton_tai"]


def test_range_error_message():
    with pytest.raises(ValueError) as e:
        ep.load_params({"phan_vi": 20})
    assert "Ngưỡng phân vị" in str(e.value) and "50" in str(e.value)
    with pytest.raises(ValueError):
        ep.load_params({"che_do_phat_hien": "M9"})


def test_save_merges():
    ep.save_params({"k_dat": 4})
    ep.save_params({"rho": 0.6})
    p = ep.get_params()
    assert p["k_dat"] == 4 and p["rho"] == 0.6
    with pytest.raises(ValueError):
        ep.save_params({"rho": 5})
    assert ep.get_params()["rho"] == 0.6
