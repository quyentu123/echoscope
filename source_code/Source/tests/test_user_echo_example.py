"""Chỉ số cá nhân trên ví dụ tính tay."""

import pytest

from conftest import DOC01_PARTITION, doc01_params, run_user_echo

EXPECT = {
    "a1": (4, 0.889, 0.0, 0.75, 1.0, 1, 0.75, True, "loi"),
    "a2": (3, 1.0, 1.0, 1.0, 1.0, 1, 1.0, True, "loi"),
    "a3": (3, 1.0, 1.0, 1.0, 1.0, 1, 1.0, True, "loi"),
    "a4": (3, 1.0, 1.0, 1.0, 1.0, 1, 1.0, True, "loi"),
    "a5": (2, 1.0, 1.0, None, None, 0, 0.0, False, "ria"),
    "x": (0, None, None, None, None, 0, None, None, "thieu_du_lieu"),
}


def _cls(**kw):
    base = {"la_echo_chamber": True, "so_dieu_kien_dat": 5, "external_connectivity": 0.1,
            "chi_tiet_dieu_kien": {"dieu_kien_1_density": True, "dieu_kien_2_external_thap": True,
                                   "dieu_kien_3_scc": True, "dieu_kien_4_betti1": True, "dieu_kien_5": True}}
    return {0: {**base, **kw}}


def _close(a, b):
    if b is None:
        return a is None
    return a is not None and abs(a - b) < 0.01


def test_doc01_indicators_and_labels(doc01_df):
    _, _, udf, cls = run_user_echo(doc01_df, DOC01_PARTITION, doc01_params(), _cls())
    for node, (n, p1, p2, p3, p4, p5, p6, dat, nhan) in EXPECT.items():
        r = udf.loc[node]
        assert r["n_tuong_tac"] == n, node
        for name, exp in (("P1", p1), ("P2", p2), ("P3", p3), ("P4", p4), ("P6", p6)):
            assert _close(r[name], exp), (node, name, r[name], exp)
        assert r["P5"] == p5, node
        assert r["dat_ca_nhan"] == dat, node
        assert r["nhan"] == nhan, node
    assert udf.loc["a5"]["ly_do_khong_tinh"]["P3"] == "it_tuong_tac"
    assert udf.loc["a1"]["P5_muc"] == "c"
    c0 = cls[0]
    assert c0["ty_le_thanh_vien_dat"] == pytest.approx(0.8)
    assert c0["dat_dieu_kien_6"] is True and c0["la_echo_chamber"] is True and c0["la_echo_chamber_cu"] is True
    assert set(c0["chi_tiet_dieu_kien"]) == {"dieu_kien_1_density", "dieu_kien_2_external_thap", "dieu_kien_3_scc",
                                             "dieu_kien_4_betti1", "dieu_kien_5"}


def test_doc01_high_rho_makes_bubbles(doc01_df):
    _, _, udf, cls = run_user_echo(doc01_df, DOC01_PARTITION, doc01_params(rho=0.9), _cls())
    assert cls[0]["la_echo_chamber"] is False
    for node in ("a1", "a2", "a3", "a4"):
        assert udf.loc[node]["nhan"] == "bong_bong"


def test_m1_mode_keeps_group_result(doc01_df):
    _, _, udf, cls = run_user_echo(doc01_df, DOC01_PARTITION, doc01_params(che_do_phat_hien="M1"), _cls())
    assert cls[0]["la_echo_chamber"] == cls[0]["la_echo_chamber_cu"] is True
    assert cls[0]["dat_dieu_kien_6"] is None


def test_m1_mode_full_pipeline(doc01_df):
    from core import pipeline_core as pc
    out = pc.run_headless(doc01_df, {"che_do_phat_hien": "M1", "dung_phan_vi": False}, partition_override=DOC01_PARTITION)
    u = out["user_echo"]
    assert u.loc["a1", "n_tuong_tac"] == 4
    cls = out["classification"]
    for cid, c in cls.items():
        mem = u[u["community_id"] == cid]
        if c["la_echo_chamber"]:
            assert (mem["nhan"] == "loi").all()
