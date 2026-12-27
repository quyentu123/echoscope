"""Mạng xã hội mô phỏng quy mô lớn (core/social_world_sim.py, core/post_pool.py).

Chạy nhỏ (2.000 người) để nhanh; kiểm tra định dạng đầu ra, tính tất định, đáp án buồng và kho nội dung.
"""
from core import post_pool as pp
from core import real_post_sim as rps
from core import social_world_sim as sw

SMALL = {"n_users": 2000, "n_communities": 16, "n_chambers": 2, "junk_posts": 200, "variants_fake": 1,
         "variants_real": 1, "epochs": 2}


def _run(seed=3):
    return sw.simulate(rps.load_posts(), SMALL, seed=seed)


def test_kho_noi_dung_co_goc_bien_the_rac():
    pool = pp.build_pool(rps.load_posts()[:20], seed=1, variants_fake=2, variants_real=1, n_junk=30)
    loai = {p["loai_bai"] for p in pool}
    assert loai == {"goc", "bien_the", "rac"}
    assert all(p["tong_hop"] for p in pool if p["loai_bai"] != "goc")
    assert all(pp.direction(p) == 0 for p in pool if p["loai_bai"] == "rac")
    ids = {p["id"] for p in pool if p["loai_bai"] == "goc"}
    assert all(p["goc"] in ids for p in pool if p["loai_bai"] == "bien_the")


def test_dau_ra_dung_dinh_dang_pipeline():
    res = _run()
    df, rep = res["df"], res["report"]
    for c in ("source", "target", "relation", "event_id", "label", "content", "timestamp",
              "source_stance", "target_stance", "chu_de"):
        assert c in df.columns
    assert set(df["relation"]) <= {"reaction", "reply", "retweet", "quote", "follow"}
    assert set(df["label"]) <= {"fake", "real"}
    assert (df["source"] != df["target"]).all()
    assert rep["so_dong"] == len(df)
    assert len(rep["nut"]) == SMALL["n_users"]
    assert {"cam_xuc", "binh_luan", "tra_loi", "chia_se"} <= set(rep["theo_hanh_dong"])


def test_tat_dinh_theo_seed():
    sw._cache.clear()
    a = _run(5)["report"]
    sw._cache.clear()
    b = _run(5)["report"]
    assert a["so_dong"] == b["so_dong"] and a["dap_an_buong"] == b["dap_an_buong"]


def test_buong_thiet_ke_thanh_buong_dap_an():
    rep = _run()["report"]
    thiet_ke = [t for t in rep["dap_an_buong"] if t["buong_thiet_ke"]]
    assert len(thiet_ke) == SMALL["n_chambers"]
    assert all(t["la_buong"] for t in thiet_ke)
    assert not any(t["la_buong"] for t in rep["dap_an_buong"] if not t["buong_thiet_ke"])


def test_tham_so_bi_kep_gioi_han():
    p = sw.clean_params({"n_users": 10 ** 7, "n_chambers": 999, "homophily_main": 5})
    assert p["n_users"] == sw.PARAM_LIMITS["n_users"][1]
    assert p["n_chambers"] <= p["n_communities"] - 2
    assert p["homophily_main"] <= 0.99


def test_network_growth_behaviours():
    """Mạng tự lớn: người tham gia muộn, rời mạng, khép tam giác, gắn thẻ; tắt hết thì không ai tham gia muộn."""
    from core import social_world_sim as sw
    base = {"n_users": 2000, "n_communities": 12, "n_chambers": 2, "junk_posts": 200, "external_posts": 800,
            "variants_fake": 1, "variants_real": 0, "text": 0, "epochs": 4}
    rep = sw.simulate([], base, seed=3)["report"]
    ml = rep["mang_luoi"]
    assert ml["nguoi_tham_gia_muon"] > 0 and ml["nguoi_roi_mang"] > 0
    ep = rep["giai_doan"]
    assert ep[-1]["nguoi_hoat_dong"] > ep[0]["nguoi_hoat_dong"]
    assert sum(e["khep_tam_giac"] for e in ep) > 0
    assert sum(ml["gio_dang_bai"][19:23]) > sum(ml["gio_dang_bai"][1:5])
    off = dict(base, growth_frac=0, churn_frac=0, triadic_prob=0, tag_prob=0, interest_drift=0, diurnal=0)
    rep0 = sw.simulate([], off, seed=3)["report"]
    assert rep0["mang_luoi"]["nguoi_tham_gia_muon"] == 0 and rep0["mang_luoi"]["gan_the_ban_be"] == 0
    assert all(e["khep_tam_giac"] == 0 for e in rep0["giai_doan"])


def test_emergent_chambers_and_polarisation():
    """Cộng đồng dễ phân cực có thể tự thành buồng; tắt các cơ chế thì không có; cộng đồng thường không bị kéo cực."""
    from core import social_world_sim as sw
    base = {"n_users": 6000, "n_communities": 30, "n_chambers": 2, "junk_posts": 300, "external_posts": 1500,
            "variants_fake": 1, "variants_real": 0, "text": 0, "emergent_frac": 0.3}
    rep = sw.simulate([], base, seed=5)["report"]
    tr = rep["dap_an_buong"]
    em = [x for x in tr if x["kieu"] == "de_phan_cuc"]
    assert em and rep["so_buong_tu_hinh_thanh"] >= 1
    assert all(abs(x["quan_diem_tb"]) < 0.45 or not x["la_buong"] for x in tr if x["kieu"] == "thuong")
    off = dict(base, emergent_frac=0, conformity=0, group_polarization=0, backfire=0, algo_bias=0)
    rep0 = sw.simulate([], off, seed=5)["report"]
    assert rep0["so_buong_tu_hinh_thanh"] == 0
    assert all(x["kieu"] != "de_phan_cuc" for x in rep0["dap_an_buong"])


def test_random_chamber_count_varies_by_seed():
    """n_chambers = -1 ("Ngẫu nhiên"): số buồng thiết kế bốc theo seed, có cả 0, 1 và nhiều; cùng seed → cùng số."""
    from core import social_world_sim as sw
    p = sw.clean_params({"n_users": 20000, "n_communities": 80, "n_chambers": -1})
    assert p["n_chambers"] == -1
    counts = [sw.resolve_random_chambers(p, s)["n_chambers"] for s in range(1, 201)]
    assert 0 in counts and 1 in counts and max(counts) >= 2
    assert max(counts) <= round(0.12 * 80)
    assert sw.resolve_random_chambers(p, 7) == sw.resolve_random_chambers(p, 7)
    r = sw.resolve_random_chambers(p, 7)
    assert r["so_buong_ngau_nhien"] is True and 0 <= r["skeptic_chambers"] <= r["n_chambers"]
    fixed = sw.clean_params({"n_chambers": 4})
    assert sw.resolve_random_chambers(fixed, 7) is fixed
