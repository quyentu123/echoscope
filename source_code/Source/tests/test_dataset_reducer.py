"""Rút gọn dataset lớn (core/dataset_reducer.py + /api/reduce_dataset) và việc xoá kết quả cũ khi đổi dataset."""
import io

import numpy as np
import pandas as pd
import pytest

from core import dataset_reducer as dr
from app_env import app_env


def _df(n=40_000, users=4_000, seed=1, ts=True):
    rng = np.random.default_rng(seed)
    src = rng.integers(0, users, n)
    tgt = np.where(rng.random(n) < 0.8, (src // 100) * 100 + rng.integers(0, 100, n), rng.integers(0, users, n))
    d = pd.DataFrame({"source": [f"u{x}" for x in src], "target": [f"u{x}" for x in np.minimum(tgt, users - 1)],
                      "relation": "retweet", "event_id": [f"e{x}" for x in rng.integers(0, n // 20, n)],
                      "label": np.where(rng.random(n) < 0.3, "fake", "real")})
    if ts:
        d["timestamp"] = pd.date_range("2024-01-01", periods=n, freq="min").astype(str)
    return d


def test_thoi_gian_giu_dong_moi_nhat():
    d = _df()
    out, info = dr.rut_gon(d, "thoi_gian", 15_000)
    assert len(out) == 15_000
    assert out["timestamp"].min() == d["timestamp"].sort_values().iloc[-15_000]


def test_su_kien_giu_tron_su_kien():
    d = _df()
    out, info = dr.rut_gon(d, "su_kien", 15_000)
    assert 0.9 * 15_000 <= len(out) <= 15_000
    full = d["event_id"].value_counts()
    kept = out["event_id"].value_counts()
    assert (kept == full[kept.index]).all()


def test_snowball_chi_giu_dong_trong_tap_nguoi_dung():
    d = _df()
    out, info = dr.rut_gon(d, "snowball", 15_000)
    assert 15_000 <= len(out) <= 16_500
    users = set(out["source"]) | set(out["target"])
    inside = d[d["source"].isin(users) & d["target"].isin(users)]
    assert len(inside) == len(out)


@pytest.mark.parametrize("pp,n,msg", [("khong_co", 15_000, "không hợp lệ"), ("snowball", 500, "trở lên"),
                                      ("snowball", 10 ** 9, "nhỏ hơn")])
def test_tham_so_sai(pp, n, msg):
    with pytest.raises(ValueError, match=msg):
        dr.rut_gon(_df(), pp, n)


def test_phuong_phap_khong_kha_dung():
    d = _df(ts=False)
    d["event_id"] = [f"r{i}" for i in range(len(d))]
    kd = {p["ma"]: p["kha_dung"] for p in dr.phuong_phap_kha_dung(d)}
    assert kd == {"thoi_gian": False, "su_kien": False, "snowball": True}
    with pytest.raises(ValueError):
        dr.rut_gon(d, "thoi_gian", 15_000)


def test_api_rut_gon_tao_file_moi_va_xoa_ket_qua_cu(app_env):
    c, A = app_env["client"], app_env["A"]
    raw = _df().to_csv(index=False).encode()
    up = c.post("/api/upload", data={"file": (io.BytesIO(raw), "big.csv")}, content_type="multipart/form-data").get_json()
    goc = up["temp_id"]
    c.post("/api/upload", data={"file": (io.BytesIO(raw), "big 40.000 dòng.csv")}, content_type="multipart/form-data")
    info = c.get("/api/reduce_dataset/info").get_json()
    assert info["so_dong"] == 40_000 and not info["can_rut_gon"]
    sid = next(iter(A.SESSION_STORE))
    A.SESSION_STORE[sid]["classification"] = {"x": 1}
    r = c.post("/api/reduce_dataset", json={"phuong_phap": "snowball", "so_dong": 15_000})
    assert r.status_code == 200, r.get_json()
    j = r.get_json()
    assert j["stored_filename"] != goc and (app_env["dir"] / "uploads" / goc).exists()
    assert (app_env["dir"] / "uploads" / j["stored_filename"]).exists()
    st = A.SESSION_STORE[sid]
    assert len(st["social_df"]) == j["thong_tin"]["so_dong_sau"] and "classification" not in st
    assert c.get("/api/reduce_dataset/info").get_json()["tu_rut_gon"]["so_dong_truoc"] == 40_000
    assert j["ten_file"].startswith("big — rút gọn ") and "40.000" not in j["ten_file"]
    assert c.get("/api/pipeline_plan").get_json()["dac_trung"]["so_dong"] == j["thong_tin"]["so_dong_sau"]
    assert c.post("/api/reduce_dataset", json={"phuong_phap": "snowball", "so_dong": "abc"}).status_code == 400


def test_nap_dataset_moi_xoa_ket_qua_pipeline_cu(app_env):
    c, A = app_env["client"], app_env["A"]
    c.post("/api/load_sample", json={"n_communities": 4})
    sid = next(iter(A.SESSION_STORE))
    A.SESSION_STORE[sid].update({"classification": {"x": 1}, "pipeline_summary": {"y": 1}, "graph": object()})
    c.post("/api/load_sample", json={"n_communities": 5})
    st = A.SESSION_STORE[sid]
    assert not any(k in st for k in ("classification", "pipeline_summary", "graph"))


def test_timestamp_la_so_thu_tu_thi_khong_cat_theo_thoi_gian():
    d = _df(ts=False)
    d["timestamp"] = list(range(len(d)))
    kd = {p["ma"]: p for p in dr.phuong_phap_kha_dung(d)}
    assert not kd["thoi_gian"]["kha_dung"] and "số thứ tự" in kd["thoi_gian"]["ly_do"]
    d["timestamp"] = 1_700_000_000 + d.index
    out, info = dr.rut_gon(d, "thoi_gian", 15_000)
    assert len(out) == 15_000 and "/2023" in info["mo_ta"]


def test_chan_pipeline_khi_khong_du_ram(app_env, monkeypatch):
    c, A = app_env["client"], app_env["A"]
    c.post("/api/load_sample", json={"n_communities": 4})
    monkeypatch.setattr(dr, "ram_trong_mb", lambda: 50)
    monkeypatch.setattr(dr, "RAM_NEN_MB", 10 ** 7)
    r = c.post("/api/build_pipeline_start", json={})
    assert r.status_code == 409 and "RAM" in r.get_json()["loi"]
    monkeypatch.setattr(dr, "ram_trong_mb", lambda: None)
    r = c.post("/api/build_pipeline_start", json={})
    assert r.status_code == 200
    import time
    jid = r.get_json()["job_id"]
    for _ in range(600):
        if c.get(f"/api/job_status?job_id={jid}").get_json()["job"]["trang_thai"] != "running":
            break
        time.sleep(0.05)
