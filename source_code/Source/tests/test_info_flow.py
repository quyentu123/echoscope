"""Luồng thông tin & hồ sơ hành vi."""

import pandas as pd
import pytest

from conftest import DOC01_PARTITION, doc01_params, run_user_echo
from core import info_flow as ifl
from core import user_profile as up

CLS = {0: {"la_echo_chamber": True, "so_dieu_kien_dat": 5, "external_connectivity": 0.1,
           "chi_tiet_dieu_kien": {k: True for k in ("dieu_kien_1_density", "dieu_kien_2_external_thap",
                                                    "dieu_kien_3_scc", "dieu_kien_4_betti1", "dieu_kien_5")}}}


def _extended(doc01_df):
    extra = pd.DataFrame([
        {"source": "a2", "target": "m", "relation": "retweet", "event_id": "e7", "label": "fake",
         "timestamp": 18, "chu_de": "COVID-19"},
        {"source": "m", "target": "r", "relation": "retweet", "event_id": "e7", "label": "fake",
         "timestamp": 19, "chu_de": "COVID-19"},
    ])
    return pd.concat([doc01_df, extra], ignore_index=True), {**DOC01_PARTITION, "m": 4, "r": 5}


def test_flow_of_a2(doc01_df):
    df, part = _extended(doc01_df)
    params = doc01_params()
    d, g, udf, cls = run_user_echo(df, part, params, CLS)
    luong = ifl.explain_user_flow("a2", d, g, part, cls, udf, params)
    by_ev = {x["event_id"]: x for x in luong["duong_vao"]}
    e7 = by_ev["e7"]
    assert [x["node"] for x in e7["chuoi_thong_tin"]] == ["r", "m", "a2"]
    assert [x["vai_tro"] for x in e7["chuoi_thong_tin"]] == ["tac_gia_goc", "trung_gian", "nguoi_dung"]
    for ev in ("e1", "e2", "e3"):
        assert by_ev[ev]["chuoi_thong_tin"] is None
        assert by_ev[ev]["ly_do_khong_co"] == "khong_co_tac_gia_goc_ro_rang"
    assert len(luong["vong_qua_u"]) == 1
    v = luong["vong_qua_u"][0]
    assert v["so_lan_lap"] == 3 and v["chuoi_thong_tin_node"] == list(reversed(v["nut"]))
    assert luong["moc_thoi_gian"] is None and luong["ly_do_khong_co_moc"] == "khong_co_thoi_gian_that"
    assert luong["cong"] == {"nut_ngoai": "m", "nut_trong": "a2", "community_id_ngoai": 4}


def test_timeline_isolation_point():
    t0 = 1_700_000_000
    rows = []
    for i in range(20):
        if i < 10:
            tgt, lab = ("b", "fake") if i % 2 else ("z", "real")
        else:
            tgt, lab = "b", "fake"
        rows.append({"source": "u", "target": tgt, "relation": "retweet", "event_id": f"e{i}", "label": lab,
                     "timestamp": t0 + i * 3600})
    rows += [{"source": "b", "target": "c", "relation": "retweet", "event_id": "x1", "label": "fake",
              "timestamp": t0}, {"source": "c", "target": "u", "relation": "retweet", "event_id": "x2",
                                 "label": "fake", "timestamp": t0}]
    df = pd.DataFrame(rows)
    part = {"u": 0, "b": 0, "c": 0, "z": 1}
    params = doc01_params()
    d, g, udf, cls = run_user_echo(df, part, params, CLS)
    luong = ifl.explain_user_flow("u", d, g, part, cls, udf, params)
    moc = luong["moc_thoi_gian"]
    assert moc is not None and moc["co_thoi_gian_that"]
    assert t0 + 8 * 3600 <= moc["moc_co_lap"] <= t0 + 14 * 3600
    assert cls[0]["la_echo_chamber"] is False and moc["lan_dau_voi_thanh_vien_buong"] is None


def test_user_profile_a2(doc01_df):
    params = doc01_params()
    d, g, udf, cls = run_user_echo(doc01_df, DOC01_PARTITION, params, CLS)
    prof = up.build_user_profile("a2", d, g, DOC01_PARTITION, udf, params, classification=cls)
    assert prof["do_coi_mo"] == pytest.approx(0.2)
    assert prof["vai_tro"] == "tiep_nhan"
    assert prof["chu_de"] == [{"ten": "COVID-19", "n": 3, "ty_le": 1.0}]
    assert prof["nguon_thuong_xuyen"][0]["node"] == "a3" and prof["nguon_thuong_xuyen"][0]["cung_buong"]
    a1 = up.build_user_profile("a1", d, g, DOC01_PARTITION, udf, params, classification=cls)
    assert a1["vai_tro_ds"] == ["tiep_nhan"]
