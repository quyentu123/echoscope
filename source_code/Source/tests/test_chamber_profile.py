"""Kiểm tra hồ sơ buồng trên đồ thị ví dụ, buồng A = {a1..a5}."""

import pytest

from conftest import DOC01_PARTITION, doc01_params, run_user_echo
from core import chamber_profile as cp


def _cls():
    def c(ext, size, buong):
        return {"la_echo_chamber": buong, "so_dieu_kien_dat": 5 if buong else 1, "external_connectivity": ext,
                "so_thanh_vien": size, "chi_tiet_dieu_kien": {k: buong for k in (
                    "dieu_kien_1_density", "dieu_kien_2_external_thap", "dieu_kien_3_scc",
                    "dieu_kien_4_betti1", "dieu_kien_5")}}
    return {0: c(0.1, 5, True), 1: c(1.0, 1, False), 2: c(0.0, 2, False), 3: c(0.0, 2, False)}


@pytest.fixture
def profile(doc01_df):
    params = doc01_params()
    d, g, udf, cls = run_user_echo(doc01_df, DOC01_PARTITION, params, _cls())
    meta = {"nguon_chu_de": "cot_san_co"}
    topics = cp.build_community_topics(d, DOC01_PARTITION, params)
    return cp.build_chamber_profiles(d, g, DOC01_PARTITION, cls, udf, {}, params, topic_meta=meta,
                                     community_topics=topics)[0], topics


def test_topics_and_phe(profile):
    p, topics = profile
    assert p["chu_de_chinh"] == [{"ten": "COVID-19", "n": 14, "ty_le": 1.0}]
    assert p["phe_chi_phoi"] == {"loai_phe": "label", "phe": "fake", "ty_le": 1.0, "n": 14, "n_tong": 14}
    assert p["loai_buong"] == "buong_tin_gia"
    assert topics[0]["chu_de_chinh"] == "COVID-19"


def test_isolation(profile):
    p, _ = profile
    tt = p["co_lap"]["tin_trai_chieu"]
    assert tt["trai_buong"] == pytest.approx(1 / 15, abs=1e-3)
    assert tt["trai_nen"] == pytest.approx(2 / 17, abs=1e-3)
    assert tt["chi_so"] == pytest.approx(0.433, abs=1e-3)
    cd = p["co_lap"]["chu_de_khac"]
    assert cd["do_phu"] == pytest.approx(1 / 3, abs=1e-3) and cd["chi_so"] == pytest.approx(2 / 3, abs=1e-3)
    assert {v["ten"] for v in cd["vang_mat"]} == {"Chính trị", "Sức khoẻ"}


def test_gate_seed_amplifier_cycle(profile):
    p, _ = profile
    assert len(p["cong_vao"]) == 1
    g0 = p["cong_vao"][0]
    assert g0["nut_trong_node"] == "a1" and g0["nguon_ngoai"] == ["x"] and g0["so_tuong_tac"] == 1
    assert g0["ty_le_trai"] == 1.0
    assert [(k["node"], k["trong_buong"], k["so_thanh_vien_tuong_tac"]) for k in p["khoi_phat"]] == [("x", False, 1)]
    assert p["khuech_dai"][0]["node"] == "a1"
    assert len(p["vong_tieu_bieu"]) == 1
    v = p["vong_tieu_bieu"][0]
    assert len(v["nut"]) == 5 and v["so_lan_lap"] == 3
    assert v["chuoi_thong_tin_node"] == list(reversed(v["nut"]))
    assert (p["so_loi"], p["so_ria"], p["so_theo_cach_cu"]) == (4, 1, 5)
    assert p["tom_tat"].startswith("Trong các tương tác quan sát được, buồng #0 chủ yếu lan truyền tin giả về COVID-19")
