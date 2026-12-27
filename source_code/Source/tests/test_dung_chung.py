"""Bộ dữ liệu dùng chung (chủ máy chọn, đi theo git) và đồng bộ mô hình: máy khác chỉ đọc / chỉ nhận."""
import json
import os

from tests.app_env import app_env


def _share_one(env):
    c = env["client"]
    stored = env["upload"]()["temp_id"]
    r = c.post("/api/shared_datasets/toggle", json={"stored_filename": stored, "chia_se": True}).get_json()
    assert r["ok"], r
    return stored


def _files(c):
    return {f["stored_filename"]: f for f in c.get("/api/input_files").get_json()["file"]}


def test_owner_share_blocks_delete_until_unshared(app_env):
    from core import shared_datasets as sds
    c = app_env["client"]
    stored = _share_one(app_env)
    assert os.path.isfile(os.path.join(sds.SEED_DIR, stored + ".xz"))
    assert _files(c)[stored]["dung_chung"] is True
    r = c.post("/api/delete_dataset_file", json={"stored_filename": stored})
    assert r.status_code == 403 and "Bỏ chia sẻ" in r.get_json()["loi"]
    assert c.post("/api/shared_datasets/toggle", json={"stored_filename": stored, "chia_se": False}).get_json()["ok"]
    assert not os.path.exists(os.path.join(sds.SEED_DIR, stored + ".xz"))
    assert c.post("/api/delete_dataset_file", json={"stored_filename": stored}).get_json()["ok"]


def test_other_machine_gets_read_only_copy(app_env):
    from core import file_registry as freg
    A, c = app_env["A"], app_env["client"]
    stored = _share_one(app_env)
    with open(os.path.join(A.UPLOAD_DIR, stored), "rb") as f:
        original = f.read()
    os.remove(os.path.join(A.UPLOAD_DIR, stored))
    os.remove(freg.REGISTRY_PATH)
    os.remove(A.OWNER_FLAG)
    f = _files(c)[stored]
    assert f["dung_chung"] and f["nguon"] == "dung_chung"
    with open(os.path.join(A.UPLOAD_DIR, stored), "rb") as fh:
        assert fh.read() == original
    assert c.post("/api/reuse_uploaded_file", json={"stored_filename": stored}).get_json()["ok"]
    assert freg.load_registry()[stored]["nguon"] == "dung_chung"
    assert c.post("/api/delete_dataset_file", json={"stored_filename": stored}).status_code == 403
    assert c.post("/api/shared_datasets/toggle", json={"stored_filename": stored, "chia_se": False}).status_code == 404
    assert c.post("/api/fs/delete_file", json={"path": __file__}).status_code == 404
    assert 'id="btn-del-file"' not in c.get("/upload").get_data(as_text=True)


def test_unshare_removes_copy_on_other_machine(app_env):
    from core import shared_datasets as sds
    A, c = app_env["A"], app_env["client"]
    stored = _share_one(app_env)
    from core import file_registry as freg
    reg = freg.load_registry()
    reg[stored]["nguon"] = "dung_chung"
    freg._save_registry(reg)
    sds.unshare(stored)
    assert stored not in _files(c)
    assert not os.path.exists(os.path.join(A.UPLOAD_DIR, stored))


def test_writes_go_to_private_copy(app_env):
    A = app_env["A"]
    stored = _share_one(app_env)
    path = os.path.join(A.UPLOAD_DIR, stored)
    st = {"pending_uploads": {stored: {"path": path, "filename": "x.csv"}}}
    new_id = A._tach_ban_rieng(st, stored)
    assert new_id != stored and stored not in st["pending_uploads"]
    assert st["pending_uploads"][new_id]["path"] == os.path.join(A.UPLOAD_DIR, new_id)
    assert A._tach_ban_rieng({"pending_uploads": {"khac.csv": {}}}, "khac.csv") == "khac.csv"


def _tiny_model():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    return make_pipeline(TfidfVectorizer(), LogisticRegression()).fit(["tin gia", "tin that", "gia mao", "that su"],
                                                                      ["fake", "real", "fake", "real"])


def test_model_published_by_owner_installed_elsewhere(app_env, monkeypatch):
    from core import learning_store as ls, model_seed as ms
    d = app_env["dir"]
    monkeypatch.setattr(ls, "REGISTRY", {})
    monkeypatch.setattr(ls, "LEARNING_DIR", str(d / "may_chu"))
    owner = ls.LearnedModel("thu_dong_bo")
    owner.commit(_tiny_model(), 0.9, None, 4, 1, "theo_mau")
    owner._write_json(owner.state_path, {**owner._state(), "dang_bat": True, "so_sanh": {"phien_ban": 1, "diem": 0.9}})
    assert ms.publish_learned(owner) and not ms.publish_learned(owner)

    monkeypatch.setattr(ls, "LEARNING_DIR", str(d / "may_khac"))
    other = ls.LearnedModel("thu_dong_bo")
    other.commit(_tiny_model(), 0.5, None, 4, 1, "theo_mau")
    monkeypatch.setattr(ls, "CHI_NHAN", True)
    assert other.maybe_retrain(lambda r: _tiny_model(), lambda m, r: 1.0, force=True) is None
    assert ms.install_learned(other) and not ms.install_learned(other)
    st = other.status()
    assert st["model_dang_dung"] == 2 and st["tu_may_chu"] and st["diem_moi_nhat"] == 0.9
    assert other._state()["so_sanh"]["phien_ban"] == 2
    assert other.predict(["tin gia"]) == ["fake"]
    with open(os.path.join(ms.SEED_DIR, "thu_dong_bo", "meta.json"), encoding="utf-8") as f:
        assert json.load(f)["phien_ban_may_chu"] == 1


def test_rollback_and_retrain_owner_only(app_env):
    A, c = app_env["A"], app_env["client"]
    os.remove(A.OWNER_FLAG)
    for url in ("/api/learning_rollback", "/api/learning_retrain", "/api/ml_classifiers_retrain",
                "/api/topic_models/benchmark_start"):
        assert c.post(url, json={}).status_code == 404, url
    html = c.get("/thong-tin-ai").get_data(as_text=True)
    assert "forceRetrainMl)" not in html and "const LA_CHU_MAY = false" in html
