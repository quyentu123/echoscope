"""Điều kiện 2, ngưỡng theo kích thước và chế độ M1 của echo_detector."""

from core import echo_detector as ed


def _m(size, ext, dens=0.5, scc=0.5, b1=1, fake=0.5):
    return {"so_thanh_vien": size, "internal_density": dens, "external_connectivity": ext, "scc_ratio": scc,
            "betti_1": b1, "fake_ratio": fake, "stance_homogeneity": 0.0, "nhom_quan_diem_chu_dao": None}


def test_closed_community_passes_when_beta_zero():
    metrics = {i: _m(10, 0.0) for i in range(4)}
    metrics[9] = _m(10, 0.3)
    th = ed.compute_percentile_thresholds(metrics, 70)
    assert th["beta"] == 0.0
    cls = ed.classify_echo_chambers(metrics, th)
    assert cls[0]["chi_tiet_dieu_kien"]["dieu_kien_2_external_thap"] is True
    assert cls[9]["chi_tiet_dieu_kien"]["dieu_kien_2_external_thap"] is False


def test_min_size_changes_percentile():
    metrics = {0: _m(3, 0.1, dens=1.0), 1: _m(3, 0.1, dens=1.0), 2: _m(20, 0.1, dens=0.1), 3: _m(30, 0.1, dens=0.2)}
    th_all = ed.compute_percentile_thresholds(metrics, 50, min_size=3)
    th_big = ed.compute_percentile_thresholds(metrics, 50, min_size=10)
    assert th_all["alpha"] > th_big["alpha"]
    assert abs(th_big["alpha"] - 0.15) < 1e-9


def test_m1_mode():
    metrics = {0: _m(10, 0.0, dens=0.9, scc=0.9, b1=5, fake=0.9), 1: _m(10, 0.5, dens=0.1, scc=0.1, b1=0, fake=0.1)}
    cls = ed.classify_echo_chambers(metrics, ed.compute_percentile_thresholds(metrics, 50))
    out = ed.apply_user_condition(cls, None, {"che_do_phat_hien": "M1"})
    for c in out.values():
        assert c["la_echo_chamber"] == c["la_echo_chamber_cu"]
        assert c["dat_dieu_kien_6"] is None
    assert out[0]["la_echo_chamber"] is True
