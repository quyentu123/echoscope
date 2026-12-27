"""Chặn yêu cầu từ trang web khác, khoá API đọc/xoá tệp với người ngoài máy, và dữ liệu mẫu phải ra đúng 2 buồng."""
import pytest

from tests.app_env import app_env

LAN = {"REMOTE_ADDR": "192.168.1.20"}


@pytest.mark.parametrize("headers", [
    {"Origin": "https://evil.example"}, {"Origin": "null"}, {"Origin": "http://localhost:3000"},
    {"Sec-Fetch-Site": "cross-site"}, {"Host": "evil.example"},
])
def test_trang_la_khong_xoa_duoc_tep(app_env, headers):
    f = app_env["dir"] / "quan_trong.csv"
    f.write_text("a,b\n1,2\n")
    r = app_env["client"].post("/api/fs/delete_file", data='{"path": "%s"}' % f.as_posix(),
                               content_type="text/plain", headers=headers)
    assert r.status_code == 403
    assert f.exists()


def test_cung_nguon_van_dung_binh_thuong(app_env):
    c = app_env["client"]
    ok = {"Origin": "http://localhost", "Sec-Fetch-Site": "same-origin"}
    assert c.post("/api/load_sample", json={}, headers=ok).status_code == 200
    ip = {"Host": "127.0.0.1:5000", "Origin": "http://127.0.0.1:5000"}
    assert c.post("/api/load_sample", json={}, headers=ip).status_code == 200


def test_doc_qua_ten_mien_la_bi_chan(app_env):
    assert app_env["client"].get("/api/fs/roots", headers={"Host": "evil.example:5000"}).status_code == 403


@pytest.mark.parametrize("method,url", [
    ("get", "/api/fs/roots"), ("get", "/api/fs/list?path=/"), ("get", "/api/picker_state"), ("get", "/api/stored_files"),
    ("post", "/api/fs/add_file"), ("post", "/api/fs/delete_file"), ("post", "/api/delete_dataset_file"),
])
def test_mang_lan_khong_cham_duoc_o_dia(app_env, method, url):
    r = getattr(app_env["client"], method)(url, environ_base=LAN, **({"json": {}} if method == "post" else {}))
    assert r.status_code in (403, 404)


def test_ten_mien_khai_bao_xem_duoc_nhung_khong_phai_may_nay(app_env, monkeypatch):
    monkeypatch.setenv("ECHOSCOPE_HOSTS", "demo.example")
    c, h = app_env["client"], {"Host": "demo.example"}
    assert c.get("/upload", headers=h).status_code == 200
    assert c.get("/api/fs/roots", headers=h).status_code == 403
    assert c.get("/luu-tru-du-lieu", headers=h).status_code == 404


def test_khong_co_co_chu_may_van_chon_duoc_thu_muc(app_env, monkeypatch):
    monkeypatch.setenv("ECHOSCOPE_CHU_MAY", "0")
    assert app_env["client"].get("/api/fs/roots").status_code == 200


def test_khoa_phien_khong_viet_cung(app_env):
    assert app_env["A"].app.secret_key != "echo-chamber-demo-secret-key"
    assert len(app_env["A"].app.secret_key) >= 32


def test_du_lieu_mau_ra_dung_2_buong(app_env):
    c = app_env["client"]
    assert c.post("/api/load_sample", json={"kich_ban": "minh_hoa"}).get_json()["ok"]
    r = c.post("/api/build_pipeline", json={}).get_json()
    assert r["so_echo_chamber"] == 2
