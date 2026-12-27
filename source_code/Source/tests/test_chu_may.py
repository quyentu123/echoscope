"""Mục "Lịch sử & tệp" chỉ dành cho chủ máy (tệp đánh dấu trong data/, chỉ truy cập từ chính máy đó)."""
import os

from tests.app_env import app_env

API = ["/luu-tru-du-lieu", "/api/action_log", "/api/deleted_backups"]


def test_owner_sees_history(app_env):
    c = app_env["client"]
    assert "Lịch sử &amp; tệp" in c.get("/upload").get_data(as_text=True)
    for u in API:
        assert c.get(u).status_code == 200, u


def test_other_machine_without_flag(app_env):
    os.remove(app_env["A"].OWNER_FLAG)
    c = app_env["client"]
    assert "Lịch sử &amp; tệp" not in c.get("/upload").get_data(as_text=True)
    for u in API:
        assert c.get(u).status_code == 404, u
    assert c.post("/api/restore_deleted_dataset", json={}).status_code == 404


def test_lan_visitor_hidden_even_on_owner_machine(app_env):
    c = app_env["client"]
    env = {"REMOTE_ADDR": "192.168.1.20"}
    assert "Lịch sử &amp; tệp" not in c.get("/upload", environ_base=env).get_data(as_text=True)
    assert c.get("/luu-tru-du-lieu", environ_base=env).status_code == 404


def test_env_override(app_env, monkeypatch):
    monkeypatch.setenv("ECHOSCOPE_CHU_MAY", "0")
    assert app_env["client"].get("/luu-tru-du-lieu").status_code == 404


def test_settings_tab_owner_only(app_env):
    c = app_env["client"]
    assert 'id="pane-settings"' in c.get("/thong-tin-ai").get_data(as_text=True)
    assert c.get("/api/settings").status_code == 200
    os.remove(app_env["A"].OWNER_FLAG)
    html = c.get("/thong-tin-ai").get_data(as_text=True)
    assert 'id="pane-settings"' not in html and "data-pane=\"settings\"" not in html
    assert c.get("/api/settings").status_code == 404
    assert c.post("/api/settings", json={"gemini_api_key": "x"}).status_code == 404


def test_remembered_folder_missing_is_forgotten(app_env, tmp_path):
    """Thư mục đã nhớ không còn trên máy (chép dự án sang máy khác) → không mở lại, không báo lỗi khi vào trang."""
    from core import app_settings as aps
    ton_tai = str(tmp_path)
    mat = str(tmp_path / "khong_con_nua")
    aps.save({"picker": {"folder": mat, "selected_file": mat + "/a.csv", "recent": [mat, ton_tai]},
              "dataset_root": mat})
    c = app_env["client"]
    st = c.get("/api/picker_state").get_json()["state"]
    assert st["folder"] is None and st["selected_file"] is None and st["recent"] == [ton_tai]
    assert c.get("/api/fs/roots").get_json()["dataset_root"] is None
