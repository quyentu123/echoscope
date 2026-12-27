"""Cách chia cộng đồng tuỳ chọn, kiểm vòng trước khi chạy và ước tính thời gian. Mặc định phải giữ đúng bản gốc."""
import pandas as pd
import pytest

from core import baseline_methods as bm
from core import echo_params as ep
from core import partitioner as pt
from core import pipeline_core as pc
from core import pre_check as pr
from core.validation import scenarios as kb
from tests.app_env import app_env

CD = {"kieu": "chu_de"}


def _so(out):
    return {c: (v["la_echo_chamber"], v["so_thanh_vien"], v["betti_1"]) for c, v in out["classification"].items()}


def test_mac_dinh_giu_nguyen_ban_goc():
    df = kb.generate("S4", 42).df
    a, b = pc.run_headless(df), pc.run_headless(df, chia={"kieu": "goc", "chia_nho": False})
    assert a["partition"] == b["partition"] == bm.run_louvain(a["graph"], seed=42)["partition"]
    assert _so(a) == _so(b) and "gamma_moi_nguoi" not in a["thresholds"]


def test_tuy_chon_la_thi_ve_ban_goc():
    for x in (None, "abc", {"kieu": "xoa_het"}, []):
        assert pt.chuan_hoa_tuy_chon(x) == {"kieu": "goc", "chia_nho": False}
    assert pt.chuan_hoa_tuy_chon(CD)["chia_nho"] is True


@pytest.mark.parametrize("chia", [{"kieu": "nhanh"}, {"kieu": "nhanh", "chia_nho": True}, CD])
def test_bo_nho_van_du_buong(chia):
    out = pc.run_headless(kb.generate("S4", 42, n_buong=2, n_nen=300).df, chia=chia)
    assert out["summary"]["so_echo_chamber"] == 2
    assert set(out["partition"]) == set(out["graph"].nodes())


@pytest.mark.skipif(not pt.co_igraph(), reason="cần igraph để chạy đủ nhanh")
@pytest.mark.parametrize("tron", [False, True])
def test_bo_lon_tim_lai_buong_bi_gop(tron):
    """5 buồng 35 người giữa 60.000 người: cách thường gộp mất, cách theo chủ đề phải tìm lại — kể cả khi
    mỗi buồng bàn lẫn nhiều chủ đề."""
    df = kb.generate("S4", 42, n_buong=5, n_nen=60000).df
    if tron:
        td = sorted(df["chu_de"].unique())
        df["chu_de"] = [td[i % len(td)] for i in range(len(df))]
    out = pc.run_headless(df, {"phan_vi": 60}, chia=CD)
    P, cls = out["partition"], out["classification"]
    trung = {P[f"c{c}_0"] for c in range(5) if cls[P[f"c{c}_0"]]["la_echo_chamber"]}
    assert len(trung) >= 4
    assert out["summary"]["so_echo_chamber"] <= len(trung) + 1


def test_ket_qua_on_dinh():
    df = kb.generate("S4", 7, n_buong=2, n_nen=2000).df
    assert pc.run_headless(df, chia=CD)["partition"] == pc.run_headless(df, chia=CD)["partition"]


def test_khong_co_chu_de_van_chay():
    df = kb.generate("S4", 42).df.drop(columns=["chu_de"])
    assert pc.run_headless(df, chia=CD)["louvain_result"]["theo_chu_de"][0]["chu_de"] == pt.KHONG_RO


def _canh(ds):
    return pd.DataFrame([{"source": a, "target": b, "relation": "retweet", "event_id": "e", "label": "fake"} for a, b in ds])


def test_kiem_vong():
    p = ep.get_params()
    khong = _canh([("a", "b"), ("b", "c"), ("a", "c"), ("c", "d"), ("d", "c")])
    co = _canh([("a", "b"), ("b", "c"), ("c", "a")])
    assert pr.ke_hoach(khong, p)["chac_chan_khong_buong"] is True
    assert pr.ke_hoach(co, p)["chac_chan_khong_buong"] is False
    assert pr.ke_hoach(khong, {**p, "che_do_phat_hien": "M1"})["chac_chan_khong_buong"] is False


def test_uoc_tinh_hoc_theo_may(tmp_path, monkeypatch):
    monkeypatch.setattr(pr, "TIMING_PATH", str(tmp_path / "t.json"))
    d = {"so_dong": 250000, "so_nguoi": 130000, "so_lien_ket": 209000, "so_nguoi_loi": 115000, "so_nguoi_tren_vong": 9}
    truoc = pr.uoc_tinh(d)
    pr.ghi_lan_chay(4 * pr.giay_chuan(d), pr.giay_chuan(d))
    sau = pr.uoc_tinh(d)
    assert sau["da_hoc"] and not truoc["da_hoc"] and sau["tu"] > truoc["tu"]
    assert sau["tu"] <= 4 * pr.giay_chuan(d) <= sau["den"]


def test_api_plan_va_chay_theo_chu_de(app_env, monkeypatch):
    monkeypatch.setattr(pr, "TIMING_PATH", str(app_env["dir"] / "t.json"))
    c = app_env["client"]
    assert c.get("/api/pipeline_plan").status_code == 400
    c.post("/api/load_sample", json={"kich_ban": "minh_hoa"})
    k = c.get("/api/pipeline_plan").get_json()
    assert not k["chac_chan_khong_buong"] and not k["lau"]
    r = c.post("/api/build_pipeline_start", json={"chia": CD}).get_json()
    import time
    for _ in range(200):
        j = c.get("/api/job_status?job_id=" + r["job_id"]).get_json()["job"]
        if j["trang_thai"] != "running":
            break
        time.sleep(0.1)
    assert j["trang_thai"] == "done", j.get("loi")
    assert j["ket_qua"]["cach_chia"]["kieu"] == "chu_de" and j["ket_qua"]["so_echo_chamber"] == 2
