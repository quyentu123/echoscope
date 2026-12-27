"""Mẫu câu giải thích: so với câu chuẩn đã lưu."""

from core import explain_text as et

BASE = {"hien_thi": "U0012", "nhan": "loi", "community_id": 3, "n_tuong_tac": 15, "chu_de_chinh": "COVID-19",
        "n_chu_de_chinh": 14, "phe_chu": "fake", "loai_phe": "label", "n_phe_chu": 13, "P2": 1.0, "P2_n_bo_qua": 4,
        "P2_co_lap_cau_truc": False, "P3": 0.87, "n_trai": 2, "n_phe_tong": 15, "P4": 0.8, "n_chu_de": 2,
        "ban_kinh": 2, "chuoi": "U0003 → U0017 → U0012", "n_vong": 3, "min_lap": 4}


def test_golden_loi():
    out = et.compose_user_summary(BASE)
    assert out["van_ban"] == (
        "U0012 là lõi của buồng #3 (mức nguy cơ cao). Trong 15 tương tác quan sát được, 14 là về COVID-19 và 13 "
        "thuộc tin giả. Người này không lấy tin từ 4 cộng đồng lân cận dù có đường tới họ (cô lập cộng đồng khác "
        "1,00). Tin tới U0012 theo đường U0003 → U0017 → U0012, và quay vòng qua 3 vòng khép kín, lặp lại tối "
        "thiểu 4 lần.")
    assert out["tieu_de"] == "U0012 là lõi của buồng #3 (mức nguy cơ cao)."
    assert len(out["cau"]) == 3


def test_golden_ria():
    ctx = {**BASE, "nhan": "ria", "P2": 0.2, "P3": 0.5, "P4": 0.3, "n_vong": 0}
    assert et.compose_user_summary(ctx)["van_ban"] == (
        "U0012 ở rìa buồng #3 (mức nguy cơ trung bình). Trong 15 tương tác quan sát được, 14 là về COVID-19 và 13 "
        "thuộc tin giả. Tin tới U0012 theo đường U0003 → U0017 → U0012.")


def test_golden_ngoai():
    ctx = {**BASE, "nhan": "ngoai", "n_cd_thuc_te": 3, "ty_le_trai": 0.4, "n_vong": 0, "chuoi": None}
    assert et.compose_user_summary(ctx)["van_ban"] == (
        "U0012 không thuộc buồng (mức nguy cơ thấp). Trong 15 tương tác quan sát được, 14 là về COVID-19 và 13 "
        "thuộc tin giả. Người này nhận tin từ 3 cộng đồng khác nhau, 40% tương tác thuộc phe trái chiều. "
        "Người này không nằm trên vòng thông tin nào.")


def test_golden_thieu_du_lieu():
    out = et.compose_user_summary({**BASE, "nhan": "thieu_du_lieu", "n_tuong_tac": 1})
    assert out["van_ban"] == "Chưa đủ dữ liệu để đánh giá U0012: chỉ có 1 tương tác trong bộ dữ liệu."
    assert out["cau"] == []


def test_formatters_and_chamber():
    assert et.fmt_ty_le(0.8) == "0,80"
    assert et.fmt_phan_tram(0.873) == "87%"
    prof = {"community_id": 3, "loai_buong": "buong_tin_gia", "phe_chi_phoi": {"phe": "fake"},
            "chu_de_chinh": [{"ten": "COVID-19", "ty_le": 0.71}], "tu_khoa": ["vaccine", "5g", "bill gates", "x"]}
    assert et.compose_chamber_summary(prof) == ("Trong các tương tác quan sát được, buồng #3 chủ yếu lan truyền "
                                                "tin giả về COVID-19 (71%), xoay quanh vaccine, 5g, bill gates.")
    assert et.compose_chamber_summary({"community_id": 1, "loai_buong": "buong_chua_xac_dinh"}) == \
        "Trong các tương tác quan sát được, buồng #1 chủ yếu lan truyền nội dung."
