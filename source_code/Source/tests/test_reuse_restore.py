"""Lưu kết quả phân tích chủ đề, dùng lại cùng cấu hình, đánh dấu đã lọc và khôi phục khi "Dùng lại"."""
from core import action_log as alog
from core import topic_analysis_store as tas

from app_env import app_env, make_csv_bytes

BODY = {"text_col": "content", "user_col": "source", "sample_size": 40}


def _analyze(c, temp_id, **kw):
    r = c.post("/api/ai_topic_analysis", json={**BODY, "temp_id": temp_id, **kw})
    assert r.status_code == 200, r.get_json()
    return r.get_json()


def test_upload_analyze_reuse_restores_without_model(app_env):
    c, calls = app_env["client"], app_env["calls"]
    up = app_env["upload"]("A.csv")
    sf = up["temp_id"]
    res = _analyze(c, sf)
    assert calls["n"] == 1 and res.get("analysis_id")
    log = [e for e in alog.load_log() if e["hanh_dong"] == "ai_topic_analysis"][-1]
    assert log["tep"]["stored_filename"] == sf and log["chi_tiet"]["analysis_id"] == res["analysis_id"]

    app_env["A"].SESSION_STORE.clear()
    with c.session_transaction() as s:
        s.clear()
    r = c.post("/api/reuse_uploaded_file", json={"stored_filename": sf}).get_json()
    assert r["phan_tich_cu"]["analysis_id"] == res["analysis_id"] and r["phan_tich_cu"]["trang_thai"] == "con_hieu_luc"
    page = c.get("/api/upload_page_state").get_json()
    assert page["ai_result"]["analysis_id"] == res["analysis_id"] and page["ai_result"]["tu_bo_nho"] is True
    assert page["ai_result"]["theo_chu_de"] == res["theo_chu_de"]
    assert calls["n"] == 1
    assert any(e["hanh_dong"] == "dung_lai_phan_tich_chu_de" for e in alog.load_log())


def test_same_config_hits_memory_force_reruns(app_env):
    c, calls = app_env["client"], app_env["calls"]
    sf = app_env["upload"]("A.csv")["temp_id"]
    first = _analyze(c, sf)
    again = _analyze(c, sf)
    assert again["tu_bo_nho"] is True and again["analysis_id"] == first["analysis_id"] and calls["n"] == 1
    start = c.post("/api/ai_topic_analysis_start", json={**BODY, "temp_id": sf}).get_json()
    assert start["tu_bo_nho"] is True and "job_id" not in start and calls["n"] == 1
    _analyze(c, sf, text_col="relation")
    assert calls["n"] == 2
    forced = _analyze(c, sf, force=True)
    assert calls["n"] == 3 and not forced.get("tu_bo_nho")


def test_filter_marks_da_loc_then_reuse_view_only(app_env):
    c = app_env["client"]
    sf = app_env["upload"]("A.csv")["temp_id"]
    res = _analyze(c, sf)
    r = c.post("/api/apply_ai_filter", json={"temp_id": sf, "selected_topics": ["Sức khoẻ"], "keep_only_correct": False})
    assert r.status_code == 200, r.get_json()
    assert tas.get_meta(res["analysis_id"])["trang_thai"] == "da_loc"
    r = c.post("/api/reuse_uploaded_file", json={"stored_filename": sf}).get_json()
    assert r["phan_tich_cu"]["trang_thai"] == "da_loc"
    page = c.get("/api/upload_page_state").get_json()
    assert page["ai_result"]["thong_tin_luu"]["trang_thai"] == "da_loc"
    assert page["ai_result"]["thong_tin_luu"]["da_loc"]["chu_de_da_chon"] == ["Sức khoẻ"]


def test_translations_are_saved_to_snapshot(app_env):
    c = app_env["client"]
    sf = app_env["upload"]("A.csv")["temp_id"]
    res = _analyze(c, sf)
    item = res["theo_chu_de"][0]["chi_tiet"][0]

    import core.fake_news_ai as fnai
    orig = fnai.translate_en_to_vi
    fnai.translate_en_to_vi = lambda texts: ["VI " + t for t in texts]
    try:
        r = c.post("/api/translate_batch", json={"texts": [item["noi_dung"]], "idx": [item["idx"]], "temp_id": sf})
        assert r.status_code == 200
    finally:
        fnai.translate_en_to_vi = orig
    snap, _, meta = tas.load(res["analysis_id"])
    got = [it for t in snap["theo_chu_de"] for it in t["chi_tiet"] if it["idx"] == item["idx"]][0]
    assert got["ban_dich"] == "VI " + item["noi_dung"] and meta["so_ban_dich"] >= 1


def test_delete_dataset_removes_snapshots(app_env):
    c = app_env["client"]
    sf = app_env["upload"]("A.csv")["temp_id"]
    _analyze(c, sf)
    assert tas.list_for(sf)
    r = c.post("/api/delete_dataset_file", json={"stored_filename": sf})
    assert r.status_code == 200, r.get_json()
    assert tas.list_for(sf) == []
    assert alog.load_log()[-1]["tep"]["stored_filename"] == sf


def test_corrupt_snapshot_does_not_500(app_env):
    c = app_env["client"]
    sf = app_env["upload"]("A.csv")["temp_id"]
    res = _analyze(c, sf)
    open(tas._blob_path(res["analysis_id"]), "wb").write(b"\x1f\x8b broken")
    r = c.post("/api/reuse_uploaded_file", json={"stored_filename": sf})
    assert r.status_code == 200 and r.get_json()["phan_tich_cu"] is None
