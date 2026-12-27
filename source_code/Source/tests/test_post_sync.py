"""Đồng bộ kho bài viết giữa các máy qua app/seed/real_posts.json (mọi tệp nằm trong tmp_path)."""
import json
import os
import time

import pytest

from core import real_post_sim as rps


@pytest.fixture
def paths(tmp_path, monkeypatch):
    for attr, name in [("POSTS_PATH", "local.json"), ("SEED_PATH", "seed/real_posts.json"), ("SEEN_PATH", "seen.json")]:
        monkeypatch.setattr(rps, attr, str(tmp_path / name))
    return tmp_path


def _post(pid, title="Bài", **kw):
    return rps.clean_post({"id": pid, "title": title, "topic": "Thử", "reactions": 10, **kw})


def _push_seed(posts):
    """Giả lập máy khác sửa kho rồi git pull về: ghi đè bản chung, đổi mtime."""
    os.makedirs(os.path.dirname(rps.SEED_PATH), exist_ok=True)
    with open(rps.SEED_PATH, "w", encoding="utf-8") as f:
        json.dump(posts, f, ensure_ascii=False)
    t = time.time() + 5
    os.utime(rps.SEED_PATH, (t, t))


def test_new_machine_takes_whole_shared_set(paths):
    _push_seed([_post("P1"), _post("P2"), _post("P3")])
    assert rps.sync_from_seed()["them"] == 3
    assert [p["id"] for p in rps.load_posts()] == ["P1", "P2", "P3"]


def test_no_seed_keeps_defaults(paths):
    assert rps.sync_from_seed() == {"them": 0, "sua": 0, "xoa": 0}
    assert len(rps.load_posts()) == len(rps.DEFAULT_POSTS)


def test_local_changes_write_shared_file_and_do_not_echo_back(paths):
    _push_seed([_post("P1")])
    rps.sync_from_seed()
    rps.upsert_post(_post("P2", "Bài máy này thêm"))
    seed = json.load(open(rps.SEED_PATH, encoding="utf-8"))
    assert [p["id"] for p in seed] == ["P1", "P2"]
    assert rps.sync_from_seed() == {"them": 0, "sua": 0, "xoa": 0}
    rps.delete_post("P1")
    assert [p["id"] for p in json.load(open(rps.SEED_PATH, encoding="utf-8"))] == ["P2"]
    assert rps.sync_from_seed() == {"them": 0, "sua": 0, "xoa": 0}


def test_merge_add_edit_delete_from_other_machine(paths):
    _push_seed([_post("P1"), _post("P2"), _post("P3")])
    rps.sync_from_seed()
    local = rps.load_posts() + [_post("L1", "Bài riêng")]
    json.dump(local, open(rps.POSTS_PATH, "w", encoding="utf-8"))
    _push_seed([_post("P1", "Đã sửa"), _post("P3"), _post("P4")])
    n = rps.sync_from_seed()
    assert n == {"them": 1, "sua": 1, "xoa": 1}
    got = {p["id"]: p for p in rps.load_posts()}
    assert set(got) == {"P1", "P3", "L1", "P4"}
    assert got["P1"]["title"] == "Đã sửa"


def test_local_edit_not_deleted_by_other_machine(paths):
    _push_seed([_post("P1"), _post("P2")])
    rps.sync_from_seed()
    local = [_post("P1", "Máy này sửa"), _post("P2")]
    json.dump(local, open(rps.POSTS_PATH, "w", encoding="utf-8"))
    _push_seed([_post("P2")])
    rps.sync_from_seed()
    assert "P1" in {p["id"] for p in rps.load_posts()}


def test_api_returns_synced_posts(app_env):
    _push_seed([_post("P9", "Từ máy khác")])
    r = app_env["client"].get("/api/real_posts").get_json()
    assert r["dong_bo"]["them"] == 1 and [p["id"] for p in r["posts"]] == ["P9"]


from tests.app_env import app_env
