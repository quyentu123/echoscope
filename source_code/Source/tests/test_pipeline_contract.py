"""
Kiểm tra các API trả đủ khoá mà giao diện cần, chạy phân tích trên dữ liệu mẫu.
Mọi file ghi ra được chuyển vào thư mục tạm.
"""

import time

import pytest

OLD_COMMUNITY = {"so_thanh_vien", "internal_density", "external_connectivity", "scc_ratio", "betti_1", "fake_ratio",
                 "chi_tiet_dieu_kien", "so_dieu_kien_dat", "la_echo_chamber", "muc_do_nguy_co", "tieu_chi_5"}
NEW_COMMUNITY = {"la_echo_chamber_cu", "dat_dieu_kien_6", "ty_le_thanh_vien_dat", "so_thanh_vien_dat", "so_loi", "so_ria"}
OLD_NODE = {"id", "x", "y", "g", "f", "n", "d", "e", "s"}
OLD_GRAPH = {"ok", "nodes", "edges", "groups", "tong_so_nut", "so_nut_hien_thi", "truncated", "co_quan_diem"}
OLD_ANALYZE = {"ok", "handle", "node_stats", "echo_chamber_info",
               "ket_luan", "dieu_kien", "hang_xom", "tom_tat_hang_xom", "su_kien", "cong_dong", "ego", "hien_thi"}
NEW_ANALYZE = {"nhan", "muc_nguy_co_ca_nhan", "chi_so_ca_nhan", "ho_so", "luong_thong_tin", "tom_tat"}
OLD_SUMMARY = {"ok", "graph_stats", "homology_global", "so_cong_dong", "so_echo_chamber", "thresholds", "louvain"}
NEW_SUMMARY = {"so_loi", "so_ria", "so_bong_bong", "so_canh_buong", "so_thieu_du_lieu", "so_buong_cu", "huong_canh",
               "params_dung", "params_hash", "bien_the_homology", "so_chu_de", "ty_le_xac_dinh_chu_de", "nguon_chu_de"}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("app")
    from core import action_log, learning_store
    learning_store.LEARNING_DIR = str(tmp / "learning")
    action_log.LOG_PATH = str(tmp / "log.json")
    import app as A
    A.SESSION_CACHE_DIR = str(tmp / "sessions")
    (tmp / "sessions").mkdir()
    A.app.config["TESTING"] = True
    c = A.app.test_client()
    assert c.post("/api/load_sample", json={}).status_code == 200
    j = _run_pipeline(c)
    assert j["trang_thai"] == "done", j.get("loi")
    c.A = A
    return c


def _wait(c, jid, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = c.get(f"/api/job_status?job_id={jid}").get_json()["job"]
        if j["trang_thai"] != "running":
            return j
        time.sleep(0.1)
    raise AssertionError("pipeline quá lâu")


def _run_pipeline(c, **payload):
    r = c.post("/api/build_pipeline_start", json={"percentile": 70, **payload}).get_json()
    return _wait(c, r["job_id"])


def test_steps(client):
    assert len(client.A.PIPELINE_STEPS) == 10
    assert client.A.PIPELINE_STEPS[0] == "Chuẩn hoá hướng cạnh & gắn phe/chủ đề"


def test_summary_and_communities(client):
    tom = client.get("/api/pipeline_summary").get_json()["tom_tat"]
    assert OLD_SUMMARY <= set(tom) and NEW_SUMMARY <= set(tom)
    comms = client.get("/api/echo_communities").get_json()
    assert comms
    for c in comms.values():
        assert OLD_COMMUNITY <= set(c) and NEW_COMMUNITY <= set(c)
        assert len(c["chi_tiet_dieu_kien"]) == 5


def test_graph_json(client):
    gj = client.get("/api/graph_json").get_json()
    assert OLD_GRAPH <= set(gj) and "chu_de_ds" in gj
    assert all(OLD_NODE <= set(n) and {"l", "t"} <= set(n) for n in gj["nodes"])
    assert {n["l"] for n in gj["nodes"]} <= {"loi", "ria", "bb", "cb", "ng", "td"}
    assert all({"n_loi", "n_ria", "chu_de", "phe", "loai_buong"} <= set(g) for g in gj["groups"])


def _a_node(client):
    users = client.get("/api/account_users").get_json()["nguoi_dung"]
    return users[0]


def test_user_endpoints(client):
    u = _a_node(client)
    assert u["nhan"] is not None and u["hien_thi"].startswith("U")
    eu = client.get(f"/api/echo_user?node={u['hien_thi']}").get_json()
    assert {"node", "tim_thay", "community_id", "la_echo_chamber", "nhan", "muc_nguy_co_ca_nhan", "chi_so"} <= set(eu)
    ue = client.get(f"/api/user_echo?node={u['hien_thi']}").get_json()
    assert set(ue["chi_so"]) == {"P1", "P2", "P3", "P4", "P5", "P6"}
    an = client.get(f"/api/analyze_account?handle={u['node']}").get_json()
    assert OLD_ANALYZE <= set(an) and NEW_ANALYZE <= set(an)
    assert an["ket_luan"]["muc_do"] in ("cao", "trung_binh", "thap", "chua_danh_gia")
    fl = client.get(f"/api/user_flow?node={u['node']}").get_json()
    assert {"luong", "ho_so", "tom_tat"} <= set(fl)
    assert fl["tom_tat"]["van_ban"].startswith(u["hien_thi"]) or u["hien_thi"] in fl["tom_tat"]["van_ban"]
    for item in fl["luong"]["duong_vao"]:
        for x in item["chuoi_thong_tin"] or []:
            assert x["hien_thi"].startswith("U")
    assert client.get("/api/user_echo?node=khong_co").status_code == 404


def test_chamber_endpoints(client):
    r = client.get("/api/chamber_profiles").get_json()
    assert {"chamber", "meta"} <= set(r)
    cid = next(iter(client.get("/api/echo_communities").get_json()))
    p = client.get(f"/api/chamber_profile?id={cid}").get_json()
    assert {"community_id", "loai_buong", "thanh_vien"} <= set(p)
    for tv in p["thanh_vien"]:
        assert tv["hien_thi"].startswith("U")


def test_params_api(client):
    r = client.get("/api/echo_params").get_json()
    assert {"params", "mac_dinh", "khoang"} <= set(r)
    assert client.post("/api/echo_params", json={"phan_vi": 10}).status_code == 400
    ok = client.post("/api/echo_params", json={"k_dat": 2}).get_json()
    assert ok["can_chay_lai_pipeline"] is True and ok["params"]["k_dat"] == 2


def test_no_pipeline_409(client):
    c2 = client.A.app.test_client()
    assert c2.get("/api/user_echo?node=U0001").status_code == 409
    assert c2.get("/api/chamber_profiles").status_code == 409


def test_cancel_keeps_old_result(client, monkeypatch):
    A = client.A
    sid = next(iter(A.SESSION_STORE))
    st = A.SESSION_STORE[sid]
    before = st["classification"]
    orig = A.pcore.edir.detect_direction

    def slow(*a, **k):
        time.sleep(1.0)
        return orig(*a, **k)

    monkeypatch.setattr(A.pcore.edir, "detect_direction", slow)
    jid = client.post("/api/build_pipeline_start", json={"percentile": 70}).get_json()["job_id"]
    client.post("/api/job_cancel", json={"job_id": jid})
    j = _wait(client, jid)
    assert j["trang_thai"] == "cancelled"
    assert st["classification"] is before
