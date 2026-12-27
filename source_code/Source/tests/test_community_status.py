"""Trạng thái cộng đồng (buong / dau_hieu / binh_thuong / qua_nho)."""
import pandas as pd

from core import echo_detector as ed
from core.echo_params import get_params

TH = {"alpha": 0.1, "beta": 0.2, "gamma_scc": 0.3, "gamma": 47.8, "delta": 0.4, "tieu_chi_5": "fake_ratio"}
KEYS = ["dieu_kien_1_density", "dieu_kien_2_external_thap", "dieu_kien_3_scc", "dieu_kien_4_betti1", "dieu_kien_5"]


def comm(fail=(), c6=True, beta=50, size=20, xap_xi=False):
    cond = {k: k not in fail for k in KEYS}
    n5 = sum(cond.values())
    return {"so_thanh_vien": size, "internal_density": 0.2, "external_connectivity": 0.1, "scc_ratio": 0.6,
            "betti_1": beta, "betti_1_xap_xi": xap_xi, "fake_ratio": 0.6, "tieu_chi_5": "fake_ratio",
            "chi_tiet_dieu_kien": cond, "so_dieu_kien_dat": n5, "la_echo_chamber": n5 == 5 and c6,
            "dat_dieu_kien_6": c6, "so_thanh_vien_dat": 15 if c6 else 2, "so_thanh_vien_du_dl": 20,
            "ty_le_thanh_vien_dat": 0.75 if c6 else 0.1}


def users(n_p5=5, cid=0):
    return pd.DataFrame({"community_id": [cid] * 10, "P5": [1] * n_p5 + [0] * (10 - n_p5)})


def status(c, params=None, n_p5=5):
    p = params or get_params()
    return ed.assign_community_status({0: c}, users(n_p5), TH, p)[0]


def test_1_chamber():
    assert status(comm())["trang_thai_cong_dong"] == "buong"


def test_2_full_group_fails_c6_is_signal():
    r = status(comm(c6=False))
    assert r["trang_thai_cong_dong"] == "dau_hieu" and r["muc_thieu"] == ["dk6_ca_nhan"]
    assert "Chưa phải buồng âm vang theo định nghĩa" in r["ghi_chu_trang_thai"]


def test_3_missing_beta1_gap():
    r = status(comm(fail=["dieu_kien_4_betti1"], beta=42))
    assert r["trang_thai_cong_dong"] == "dau_hieu" and r["muc_thieu"] == ["dk4_beta1"]
    g = next(x for x in r["kiem_tra_dieu_kien"] if x["ma"] == "dk4_beta1")
    assert g["khoang_cach"] == 6 and "thiếu 6 vòng" in g["cau_giai_thich"] and "phân vị" in g["cau_giai_thich"]


def test_4_two_missing_is_normal():
    r = status(comm(fail=["dieu_kien_4_betti1"], c6=False))
    assert r["trang_thai_cong_dong"] == "binh_thuong" and "thiếu 2 mục" in r["ly_do_khong_danh_dau"]


def test_5_no_cycle_gate():
    r = status(comm(fail=["dieu_kien_1_density"], beta=0))
    assert r["trang_thai_cong_dong"] == "binh_thuong" and "không có vòng thông tin" in r["ly_do_khong_danh_dau"]


def test_5b_p5_gate():
    r = status(comm(c6=False), n_p5=2)
    assert r["trang_thai_cong_dong"] == "binh_thuong" and "nằm trên vòng" in r["ly_do_khong_danh_dau"]


def test_6_beta_upper_bound_not_marked():
    r = status(comm(c6=False, xap_xi=True))
    assert r["trang_thai_cong_dong"] != "dau_hieu" and "cận trên" in r["ly_do_khong_danh_dau"]


def test_7_tiny_community():
    assert status(comm(size=2))["trang_thai_cong_dong"] == "qua_nho"


def test_8_risk_level_from_status():
    assert status(comm(c6=False))["muc_do_nguy_co"] == "trung_binh"
    assert status(comm())["muc_do_nguy_co"] == "cao"
    assert status(comm(fail=["dieu_kien_4_betti1"], c6=False))["muc_do_nguy_co"] == "thap"


def test_9_signal_text_never_says_chamber():
    r = status(comm(c6=False))
    text = " ".join([r["ghi_chu_trang_thai"] or "", r["ly_do_khong_danh_dau"] or ""]
                    + [g["cau_giai_thich"] for g in r["kiem_tra_dieu_kien"]])
    assert "Buồng #" not in text and "buồng nghi ngờ" not in text.lower()


def test_10_mode_without_p5_skips_gates():
    p = get_params({"che_do_phat_hien": "M2_bo_P5"})
    c = comm(fail=["dieu_kien_1_density"], beta=0)
    c["la_echo_chamber"] = False
    r = status(c, p, n_p5=0)
    assert r["trang_thai_cong_dong"] == "dau_hieu" and not r["cong_bat_buoc"]
    assert "chế độ bỏ P5" in r["ghi_chu_trang_thai"]
    assert next(x for x in r["kiem_tra_dieu_kien"] if x["ma"] == "dk4_beta1")["ap_dung"] is False


def test_c6_gap_counts_missing_members():
    r = status(comm(c6=False))
    g = next(x for x in r["kiem_tra_dieu_kien"] if x["ma"] == "dk6_ca_nhan")
    assert g["khoang_cach"] == 8 and "còn thiếu 8 người" in g["cau_giai_thich"]


def test_two_missing_allowed_when_configured():
    r = status(comm(fail=["dieu_kien_4_betti1"], c6=False), get_params({"dau_hieu_so_muc_thieu_toi_da": 2}))
    assert r["trang_thai_cong_dong"] == "dau_hieu"
