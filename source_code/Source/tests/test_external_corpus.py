"""Kiểm tra kho bài ngoài (ViFN, VFND) và các chủ đề ứng viên buồng."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
from core import external_corpus as ec, post_pool as pp, social_world_sim as sw


def test_corpus_and_topics_load():
    bai = ec.load_corpus(); t = ec.load_topics()
    assert bai and t
    assert len(bai) >= 15000
    assert len({x["id"] for x in bai}) == len(bai)
    assert {x["label"] for x in bai} <= {"real", "fake", "that", "gia", 0, 1}
    assert t["so_chu_de"] >= 20
    ung = [x for x in t["chu_de"] if x["ung_vien_buong"]]
    assert 5 <= len(ung) <= 15
    for x in ung:
        assert x["so_bai"] >= 30 and x["ty_le_gia"] >= 0.20 and x["loai"] == "gieo"


def test_no_political_items():
    bai = ec.load_corpus()
    txt = " ".join(x["title"].lower() for x in bai)
    for kw in ("tổng bí thư", "bộ chính trị", "xhcn", "tự tử", "xâm hại", "thủ tướng", "trung quốc"):
        assert kw not in txt


def test_external_posts_in_pool():
    pool = pp.build_pool([], seed=1, n_junk=0, n_external=400)
    ng = [x for x in pool if x["loai_bai"] == "ngoai"]
    assert len(ng) == 400
    assert all(x["huong"] in (-1, 1) for x in ng)
    assert pp.summary(pool)["theo_loai"].get("ngoai") == 400


def test_candidate_topics_param():
    p = dict(sw.DEFAULT_PARAMS)
    assert p["external_posts"] > 0
    assert len(sw.candidate_topics(p)) >= 3


def test_sources_and_no_user_ids():
    bai = ec.load_corpus()
    nguon = {x["nguon"] for x in bai}
    assert {"ReINTEL", "ViFactCheck", "ViClickbait-2025"} <= nguon
    assert not any("user_name" in x or "user" in x for x in bai)
    reintel = [x for x in bai if x["nguon"] == "ReINTEL"]
    assert sum(1 for x in reintel if x.get("tuong_tac")) > 0.8 * len(reintel)
    assert not any("_" in x["title"] for x in reintel[:500])


def test_category_topics_never_candidates():
    t = ec.load_topics()
    for x in t["chu_de"]:
        if x["loai"] != "gieo":
            assert not x["ung_vien_buong"]
    assert sum(1 for x in t["chu_de"] if x["loai"] == "gieo") >= 25
