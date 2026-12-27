"""Chọn chủ đề cho mạng xã hội mô phỏng: lọc kho bài, tỉ trọng quan tâm, buồng chỉ định, bật/tắt tin rác."""
import pytest

from core import real_post_sim as rps
from core import social_world_sim as sw
from tests.app_env import app_env

SMALL = {"n_users": 2000, "n_communities": 16, "n_chambers": 2, "junk_posts": 200, "variants_fake": 1,
         "variants_real": 1, "epochs": 2, "external_posts": 2000}


@pytest.fixture(scope="module")
def posts():
    return rps.load_posts()


@pytest.fixture(scope="module")
def catalog(posts):
    return sw.topic_catalog(posts)


def _two_topics(catalog, n=2):
    return [t["ten"] for t in catalog if t["so_bai"] >= 200][:n]


def test_catalog_lists_topics_with_counts(catalog):
    assert len(catalog) >= 5
    for t in catalog:
        assert t["so_bai"] >= t["so_bai_that"] and 0 <= t["ty_le_gia"] <= 1
    assert [t["so_bai"] for t in catalog] == sorted((t["so_bai"] for t in catalog), reverse=True)


def test_clean_params_topic_choice():
    p = sw.clean_params({"chu_de_chon": ["B", "A", "A", " "], "ty_trong": {"A": 99, "B": 1, "C": 2},
                         "buong_chi_dinh": [{"chu_de": "A", "kieu": "phan_bac"}, {"chu_de": "B", "kieu": "lạ"}]})
    assert p["chu_de_chon"] == ["A", "B"]
    assert p["ty_trong"] == {"A": sw.WEIGHT_LIMITS[1]}
    assert p["buong_chi_dinh"] == [{"chu_de": "A", "kieu": "phan_bac"}, {"chu_de": "B", "kieu": "de_tin"}]
    assert p["n_chambers"] == 2 and p["skeptic_chambers"] == 1
    assert "chu_de_chon" not in sw.clean_params({})


def test_filtered_run_only_has_chosen_topics(posts, catalog):
    chon = _two_topics(catalog, 3)
    res = sw.simulate(posts, {**SMALL, "chu_de_chon": chon, "tin_rac": 0}, seed=5)
    assert set(res["report"]["chu_de"][:-1]) == set(chon)
    assert set(res["df"]["chu_de"].dropna()) <= set(chon)
    assert res["report"]["kho_bai"]["theo_loai"].get("rac", 0) == 0


def test_specified_chambers_follow_user_choice(posts, catalog):
    a, b = _two_topics(catalog)
    bd = [{"chu_de": b, "kieu": "de_tin"}, {"chu_de": a, "kieu": "phan_bac"}, {"chu_de": b, "kieu": "phan_bac"}]
    rep = sw.simulate(posts, {**SMALL, "chu_de_chon": [a, b], "buong_chi_dinh": bd}, seed=5)["report"]
    ch = [(c["kieu"], c["chu_de_loi"][0]) for c in rep["cong_dong"] if c["buong_thiet_ke"]]
    assert ch == [("de_tin", b), ("phan_bac", a), ("phan_bac", b)]
    assert all(c["chu_de_loi"][0] != c["chu_de_loi"][1] for c in rep["cong_dong"] if c["buong_thiet_ke"])


def test_weight_raises_topic_share(posts, catalog):
    chon = _two_topics(catalog, 3)
    base = {**SMALL, "n_chambers": 0, "emergent_frac": 0, "chu_de_chon": chon, "include_follow": 0}
    share = lambda df: (df["chu_de"] == chon[-1]).mean()
    s0 = share(sw.simulate(posts, base, seed=4)["df"])
    s1 = share(sw.simulate(posts, {**base, "ty_trong": {chon[-1]: 5}}, seed=4)["df"])
    assert s1 > s0 * 1.5


@pytest.mark.parametrize("bad, msg", [
    ({"chu_de_chon": ["Thiên tai & mưa lũ"]}, "ít nhất 2 chủ đề"),
    ({"chu_de_chon": ["Không có thật 1", "Không có thật 2"]}, "ít nhất 20 bài"),
    ({"buong_chi_dinh": [{"chu_de": "Không có thật"}]}, "không có trong mô phỏng"),
])
def test_invalid_choice_explained(posts, bad, msg):
    with pytest.raises(ValueError, match=msg):
        sw.simulate(posts, {**SMALL, **bad}, seed=1)


def test_api_lists_topics_and_rejects_bad_choice(app_env):
    c = app_env["client"]
    r = c.get("/api/social_world").get_json()
    assert r["chu_de_mo_phong"] and r["gioi_han_chu_de"]["so_chu_de_toi_thieu"] == 2
    r = c.post("/api/social_world/build", json={"params": {**SMALL, "chu_de_chon": ["Chỉ một"]}})
    assert r.status_code == 400 and "ít nhất 2 chủ đề" in r.get_json()["loi"]
