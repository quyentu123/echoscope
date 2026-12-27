"""Nhãn 0/1, true/false phải hỏi người dùng (đoán sai là đảo ngược tin giả/tin thật); tệp mẫu và nạp Excel."""
import io
import os

import pandas as pd
import pytest

from app_env import app_env, make_csv_bytes
from core import data_loader as dl

MAU = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app", "static", "mau", "tep_mau_echoscope.csv")


@pytest.mark.parametrize("gt,hoi", [
    ([0, 1], True), ([True, False], True), ([1.0, None, 0.0], True), (["TRUE", "FALSE", "unverified"], True), (["T", "F"], True),
    (["fake", "real"], False), (["f", "r"], False), (["giả", "thật"], False), (["1", "fake"], False), (["", None], False), (["khac"], False)])
def test_nhan_can_hoi(gt, hoi):
    assert bool(dl.nhan_can_hoi(pd.Series(gt))) is hoi


def test_doi_nhan_giu_gia_tri_khac():
    s = pd.Series([True, False, "unverified", None], dtype=object)
    assert dl.doi_nhan(s, "real").tolist()[:3] == ["real", "fake", "unverified"]
    assert dl.doi_nhan(pd.Series([1.0, 0.0]), "fake").tolist() == ["fake", "real"]


def _nap(c, noi_dung, ten):
    r = c.post("/api/upload", data={"file": (io.BytesIO(noi_dung), ten)}, content_type="multipart/form-data").get_json()
    assert r["ok"], r
    return r


def _client(env):
    import app as A
    return A.app.test_client()


def _bang(mot, khong):
    df = pd.read_csv(io.BytesIO(make_csv_bytes()), dtype=str)
    n = (df["label"].str.lower() == "fake").sum()
    df["label"] = df["label"].str.lower().map({"fake": mot, "real": khong})
    return df, int(n)


@pytest.mark.parametrize("duoi", ["csv", "xlsx"])
@pytest.mark.parametrize("mot_la", ["fake", "real"])
def test_hoi_roi_ghi_nhan(app_env, duoi, mot_la):
    c = _client(app_env)
    df, n = _bang("true", "false")
    buf = io.BytesIO()
    df.to_csv(buf, index=False) if duoi == "csv" else df.to_excel(buf, index=False)
    r = _nap(c, buf.getvalue(), "a." + duoi)
    assert r["summary"]["hoi_nhan"] == {"mot": "true", "khong": "false"}
    assert c.get("/api/upload_page_state").get_json()["social"]["hoi_nhan"]
    x = c.post("/api/xac_nhan_nhan", json={"mot_la": mot_la}).get_json()
    assert x["ok"], x
    s = c.get("/api/upload_page_state").get_json()
    dung = n if mot_la == "fake" else len(df) - n
    assert s["social"]["hoi_nhan"] is None
    assert abs(s["social"]["ty_le_fake"] - 100 * dung / len(df)) < 0.1
    luu = x["temp_id"]
    y = c.post("/api/reuse_uploaded_file", json={"stored_filename": luu}).get_json()
    assert y["ok"] and y["summary"]["hoi_nhan"] is None and y["summary"]["ty_le_fake"] == s["social"]["ty_le_fake"]


def test_nhan_ro_thi_khong_hoi(app_env):
    c = _client(app_env)
    assert _nap(c, make_csv_bytes(), "a.csv")["summary"]["hoi_nhan"] is None
    assert c.post("/api/xac_nhan_nhan", json={"mot_la": "fake"}).status_code == 400


def test_tep_mau_nap_thang(app_env):
    r = _nap(_client(app_env), open(MAU, "rb").read(), "tep_mau_echoscope.csv")
    assert r["can_dieu_chinh"] is False and r["so_dong"] == 10 and r["summary"]["hoi_nhan"] is None


def test_excel_anh_xa_cot_dung_lai_duoc(app_env):
    c = _client(app_env)
    df, _ = _bang("1", "0")
    df = df.rename(columns={"source": "nguoi_gui", "label": "nhan"})
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    r = _nap(c, buf.getvalue(), "a.xlsx")
    assert r["can_dieu_chinh"]
    f = c.post("/api/finalize_mapping", json={"temp_id": r["temp_id"], "mapping": {"source": "nguoi_gui", "label": "nhan"}}).get_json()
    assert f["ok"] and f["summary"]["hoi_nhan"]["mot"] == "1"
    assert c.post("/api/xac_nhan_nhan", json={"mot_la": "real"}).get_json()["ok"]
    import app as A
    from core import file_registry as freg
    luu = freg.get_last_active()["stored_filename"]
    assert luu.endswith(".csv") and os.path.isfile(os.path.join(A.UPLOAD_DIR, luu))
    assert c.post("/api/reuse_uploaded_file", json={"stored_filename": luu}).get_json()["ok"]
