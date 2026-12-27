"""Thêm nhiều file cùng lúc (gộp thành 1 dataset) — /api/fs/add_file {paths} và /api/upload nhiều file."""
import io

import pandas as pd

from app_env import app_env


def _csv(n, tag, extra=False):
    d = pd.DataFrame({"source": [f"{tag}{i}" for i in range(n)], "target": [f"{tag}{(i + 1) % n}" for i in range(n)],
                      "relation": "retweet", "event_id": [f"{tag}{i % 5}" for i in range(n)],
                      "label": ["fake" if i % 3 else "real" for i in range(n)]})
    if extra:
        d["them"] = 1
    return d


def test_gop_tu_thu_muc(app_env, tmp_path):
    c = app_env["client"]
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    _csv(120, "a").to_csv(a, index=False)
    _csv(80, "b", extra=True).to_csv(b, index=False)
    r = c.post("/api/fs/add_file", json={"paths": [str(a), str(b)]})
    assert r.status_code == 200, r.get_json()
    j = r.get_json()
    assert j["so_dong"] == 200 and j["gop"]["so_file"] == 2
    assert j["gop"]["so_dong_tung_file"] == [120, 80] and j["gop"]["cot_khong_chung"] == ["them"]
    assert "file_goc" in j["cot_hien_co"]
    st = next(iter(app_env["A"].SESSION_STORE.values()))
    assert st["social_df_filename"].startswith("Gộp 2 tệp")


def test_gop_qua_trinh_duyet_va_loi(app_env, tmp_path):
    c = app_env["client"]
    files = [(io.BytesIO(_csv(50, "x").to_csv(index=False).encode()), "x.csv"),
             (io.BytesIO(_csv(70, "y").to_csv(index=False).encode()), "y.csv")]
    r = c.post("/api/upload", data={"file": files}, content_type="multipart/form-data")
    assert r.status_code == 200, r.get_json()
    assert r.get_json()["so_dong"] == 120
    r = c.post("/api/fs/add_file", json={"paths": [str(tmp_path / "khong_co.csv"), str(tmp_path / "x.csv")]})
    assert r.status_code == 404
