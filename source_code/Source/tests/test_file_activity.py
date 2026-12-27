"""Phần B: nhật ký hoạt động mang trường "tep" + chỉ mục data/file_activity.json."""
import json
import os
import subprocess
import sys

import pytest

from core import action_log as alog

from app_env import app_env, make_csv_bytes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def logdir(tmp_path, monkeypatch):
    monkeypatch.setattr(alog, "LOG_PATH", str(tmp_path / "log.json"))
    monkeypatch.setattr(alog, "ACTIVITY_PATH", str(tmp_path / "file_activity.json"))
    monkeypatch.setattr(alog, "DATA_DIR", str(tmp_path))
    return tmp_path


TEP = {"stored_filename": "a.csv", "ten_goc": "goc_a.csv", "so_dong": 10}


def test_log_with_tep_updates_index(logdir):
    e = alog.log_action("ai_topic_analysis", {"so_chu_de": 3, "tong_so_dong": 1000, "analysis_id": "abc"}, "s1", tep=TEP)
    assert e["tep"] == {**TEP, "suy_ra": False}
    idx = alog.load_file_activity()["a.csv"]
    assert idx["dem"] == {"ai_topic_analysis": 1} and idx["ten_goc"] == "goc_a.csv"
    last = idx["gan_nhat_theo_hanh_dong"]["ai_topic_analysis"]
    assert last["analysis_id"] == "abc" and "3 chủ đề" in last["tom_tat"]


def test_tep_none_not_indexed(logdir):
    e = alog.log_action("echo_params", {}, "s1", tep=None)
    assert e["tep"] is None
    assert alog.load_file_activity() == {}


def test_index_survives_log_truncation(logdir, monkeypatch):
    monkeypatch.setattr(alog, "MAX_LOG_ENTRIES", 5)
    for _ in range(12):
        alog.log_action("build_pipeline", {"so_cong_dong": 2, "so_echo_chamber": 0}, "s1", tep=TEP)
    assert len(alog.load_log()) == 5
    assert alog.load_file_activity()["a.csv"]["dem"]["build_pipeline"] == 12


def test_background_log_uses_job_state_without_request(app_env):
    A = app_env["A"]
    st = {"social_df_stored": "x.csv", "social_df_filename": "x_goc.csv"}
    with A.app.app_context():
        A._log("build_pipeline", {"so_cong_dong": 1, "so_echo_chamber": 0}, st=st, sid="job-sid")
    e = alog.load_log()[-1]
    assert e["tep"]["stored_filename"] == "x.csv" and e["session_id"] == "job-sid"


def test_action_log_filter_by_file(app_env):
    c = app_env["client"]
    a = app_env["upload"]("A.csv")
    app_env["upload"]("B.csv", make_csv_bytes() + b"u98,u99,retweet,e99,real,99,khac,post\n")
    r = c.get(f"/api/action_log?file={a['temp_id']}").get_json()
    assert r["nhat_ky"] and all(e["tep"]["stored_filename"] == a["temp_id"] for e in r["nhat_ky"])
    fa = c.get("/api/file_activity").get_json()["tep"]
    assert fa[a["temp_id"]]["dem"]["upload"] == 1
    one = c.get(f"/api/file_activity?stored_filename={a['temp_id']}").get_json()
    assert one["hoat_dong"]["ten_goc"] == "A.csv" and one["nhat_ky"]


def _run_backfill(tmp_path, entries, registry):
    log = tmp_path / "log.json"
    log.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
    reg = tmp_path / "reg.json"
    reg.write_text(json.dumps(registry, ensure_ascii=False), encoding="utf-8")
    out = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "backfill_file_activity.py"),
                          "--log", str(log), "--registry", str(reg), "--activity", str(tmp_path / "act.json")],
                         capture_output=True, text=True, encoding="utf-8")
    assert out.returncode == 0, out.stderr
    return json.loads(log.read_text(encoding="utf-8")), out.stdout


def test_backfill_infers_and_is_idempotent(tmp_path):
    E = lambda i, a, ct=None: {"id": str(i), "thoi_gian": f"2026-10-0{i}T00:00:00+00:00", "hanh_dong": a,
                               "nhan_hanh_dong": a, "chi_tiet": ct or {}, "session_id": "S"}
    entries = [E(1, "upload", {"ten_file": "A.csv"}), E(2, "ai_topic_analysis"),
               E(3, "reuse_uploaded_file", {"ten_file": "B.csv"}), E(4, "build_pipeline"), E(5, "echo_params")]
    registry = {"a1.csv": {"ten_goc": "A.csv", "them_luc": "2026-10-01T00:00:00"},
                "b1.csv": {"ten_goc": "B.csv", "them_luc": "2026-09-01T00:00:00"}}
    out1, report = _run_backfill(tmp_path, entries, registry)
    by = {e["id"]: e for e in out1}
    assert by["2"]["tep"]["stored_filename"] == "a1.csv" and by["2"]["tep"]["suy_ra"] is True
    assert by["4"]["tep"]["stored_filename"] == "b1.csv" and by["4"]["tep"]["suy_ra"] is True
    assert by["5"].get("tep") is None
    assert list(tmp_path.glob("log.json.bak-*"))
    act = json.loads((tmp_path / "act.json").read_text(encoding="utf-8"))
    assert act["a1.csv"]["dem"]["ai_topic_analysis"] == 1
    out2, _ = _run_backfill(tmp_path, out1, registry)
    assert out2 == out1


def test_backfill_unknown_new_file_is_not_guessed(tmp_path):
    E = lambda i, a, ct=None: {"id": str(i), "thoi_gian": f"2026-10-0{i}T00:00:00+00:00", "hanh_dong": a,
                               "nhan_hanh_dong": a, "chi_tiet": ct or {}, "session_id": "S"}
    entries = [E(1, "upload", {"ten_file": "A.csv"}), E(2, "mo_phong_dataset", {"so_dong": 5}), E(3, "build_pipeline")]
    out, _ = _run_backfill(tmp_path, entries, {"a1.csv": {"ten_goc": "A.csv", "them_luc": "2026-10-01T00:00:00"}})
    by = {e["id"]: e for e in out}
    assert by["1"]["tep"]["stored_filename"] == "a1.csv"
    assert by["2"]["tep"] is None and by["3"]["tep"] is None
