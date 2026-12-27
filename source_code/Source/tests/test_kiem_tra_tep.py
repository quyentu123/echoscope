"""Tệp rỗng/trùng/hỏng, bộ không có nhãn, và đổi bộ dữ liệu khi đang phân tích."""
import io
import os
import time

import numpy as np
import pandas as pd
import pytest

from app_env import app_env, make_csv_bytes
from core import column_mapper as cm, data_loader as dl, file_checker as fc, pipeline_core as pc
from core.validation import scenarios as kb


def _bo(seed=42, **kw):
    return kb.generate("S4", seed, **{"n_buong": 2, "n_nen": 300, **kw}).df


def _csv(df):
    return df.to_csv(index=False).encode("utf-8")


def _so_tep(e):
    return len(os.listdir(e["dir"] / "uploads"))


def test_tep_chi_co_tieu_de_bi_tu_choi_va_khong_luu(app_env):
    r = app_env["upload"]("trong.csv", make_csv_bytes().split(b"\n")[0] + b"\n")
    assert "chỉ có dòng tiêu đề" in r["loi"] and "Cách sửa" in r["loi"]
    assert _so_tep(app_env) == 0
    assert app_env["client"].get("/api/upload_page_state").get_json()["last_active_file"] is None


def test_loi_khong_lo_thong_bao_ky_thuat(app_env):
    for ten, nd in [("a.csv", b"\xf4\x91\x80\x80\xff\xfe,1\n"), ("b.csv", b""), ("c.csv", b"\n"), ("d.pdf", b"x"),
                    ("e.xlsx", b"khong phai excel"), ("f.json", b"{sai"), ("g.csv", b'a,b\n1,2,3\n"4')]:
        r = app_env["client"].post("/api/upload", data={"file": (io.BytesIO(nd), ten)},
                                   content_type="multipart/form-data").get_json()
        assert "Cách sửa" in r["loi"], (ten, r)
        for lo in ("codec", "parse", "data_loader", "Traceback", "Errno", "zip", "tokeniz", "None"):
            assert lo not in r["loi"], (ten, r["loi"])


def test_nap_trung_thi_gop_va_bao(app_env):
    a = app_env["upload"]("A.csv")
    b = app_env["upload"]("ban sao cua A.csv")
    assert a["trung"] is None and b["trung"]["ten_goc"] == "A.csv"
    assert b["temp_id"] == a["temp_id"] and _so_tep(app_env) == 1


def test_don_tep_giu_lai_mot_ban_va_khong_dung_tep_dang_dung(app_env):
    A, c = app_env["A"], app_env["client"]
    from core import file_registry as fr
    up = app_env["dir"] / "uploads"
    dung = app_env["upload"]("A.csv")["temp_id"]
    for i in range(3):
        (up / f"cu{i}.csv").write_bytes(make_csv_bytes())
        fr.register(f"cu{i}.csv", "A cũ.csv", "social", "upload")
    (up / "hong.csv").write_bytes(b"a,b\n")
    fr.register("hong.csv", "hong.csv", "social", "upload")
    ds = c.get("/api/files/don_dep").get_json()
    assert {x["stored_filename"] for x in ds["trung"]} == {"cu0.csv", "cu1.csv", "cu2.csv"}
    assert [x["stored_filename"] for x in ds["hong"]] == ["hong.csv"]
    assert _so_tep(app_env) == 5
    ls = c.get("/api/input_files").get_json()["file"]
    assert len([f for f in ls if f.get("trung")]) == 1 and len(ls) == 2
    r = c.post("/api/files/don_dep", json={"tep": ["cu0.csv", "cu1.csv", "hong.csv", dung, "../app.py"]}).get_json()
    assert r["da_xoa"] == 3 and sorted(os.listdir(up)) == sorted([dung, "cu2.csv"])
    assert A.SESSION_STORE


def test_nhan_ngau_nhien_ban_cu_bi_nhan_ra(app_env):
    df = _bo()
    df["label"] = np.where(np.random.default_rng(99).random(len(df)) < 0.3, "fake", "real")
    assert fc.nhan_ngau_nhien(df)
    assert not fc.nhan_ngau_nhien(_bo())
    r = app_env["upload"]("cu.csv", _csv(df))
    assert r["nhan_ngau_nhien"] and r["summary"]["co_nhan"] is False and r["summary"]["ty_le_fake"] is None


def test_thieu_nhan_mac_dinh_la_khong_nhan():
    raw = _bo().drop(columns=["label"])
    df, auto, _ = cm.build_mapped_dataframe(raw, "social", {}, {})
    assert auto == ["label"] and dl.khong_co_nhan(dl.load_dataframe(df))
    df, _, _ = cm.build_mapped_dataframe(raw, "social", {}, {"label": {"strategy": "random_ratio", "params": {"fake_ratio": .5}}})
    assert set(df["label"]) == {dl.KHONG_NHAN}
    df, _, _ = cm.build_mapped_dataframe(raw, "social", {}, {"label": {"strategy": "constant", "params": {"value": "fake"}}})
    assert set(df["label"]) == {"fake"}


def test_khong_nhan_van_tim_dung_buong_theo_chu_de():
    df = _bo()
    goc = pc.run_headless(dl.load_dataframe(df))
    e = df.copy()
    e["label"] = dl.KHONG_NHAN
    kn = pc.run_headless(dl.load_dataframe(e))
    ds = lambda r: {frozenset(n for n, c in r["partition"].items() if c == cid)
                    for cid, c in r["classification"].items() if c["la_echo_chamber"]}
    assert len(ds(goc)) == 2 and ds(goc) == ds(kn)
    assert kn["summary"]["khong_nhan"] and kn["summary"]["tieu_chi_5"] == "dong_nhat_chu_de"


def test_khong_nhan_khong_chu_de_thi_khong_ket_luan_buong():
    e = _bo().drop(columns=[c for c in ("chu_de", "topic") if c in _bo().columns])
    e["label"] = dl.KHONG_NHAN
    r = pc.run_headless(dl.load_dataframe(e))["summary"]
    assert r["so_echo_chamber"] == 0 and r["so_dau_hieu"] == 2


def test_doi_bo_khi_dang_chay_thi_bo_ket_qua_cu(app_env, monkeypatch):
    A, c = app_env["A"], app_env["client"]
    goc = A.pcore.compute_pipeline

    def cham(*a, **k):
        out = goc(*a, **k)
        het = time.time() + 1.5
        while time.time() < het:
            time.sleep(0.02)
        return out
    monkeypatch.setattr(A.pcore, "compute_pipeline", cham)
    app_env["upload"]("lon.csv", _csv(_bo().drop(columns=["chu_de"], errors="ignore")))
    j = c.post("/api/build_pipeline_start", json={}).get_json()
    time.sleep(0.4)
    r = app_env["upload"]("moi.csv", _csv(_bo(7)))
    assert r["da_dung_lan_chay"] == "lon.csv"
    time.sleep(3)
    st = c.get(f"/api/job_status?job_id={j['job_id']}").get_json()["job"]
    assert st["trang_thai"] == "cancelled"
    assert not c.get("/api/pipeline_summary").get_json().get("tom_tat")


def test_so_nguoi_trong_buong_bang_loi_cong_ria(app_env):
    c = app_env["client"]
    app_env["upload"]("b.csv", _csv(_bo()))
    c.post("/api/build_pipeline", json={"percentile": 60})
    dem = c.get("/api/account_users").get_json()["dem"]
    buong = [x for x in c.get("/api/echo_communities").get_json().values() if x["la_echo_chamber"]]
    assert dem["trong_buong"] == dem["loi"] + dem["ria"] == sum(x["so_loi"] + x["so_ria"] for x in buong) > 0
    assert dem["trong_buong"] + dem["nguy_co"] + dem["khong"] + dem["qua_nho"] == dem["tat_ca"]
    assert c.get("/api/account_users?muc_do=trong_buong").get_json()["tong"] == dem["trong_buong"]


def test_mo_phong_khong_tron_tep_nhan_ngau_nhien(tmp_path):
    import pytest
    from core import dataset_simulator as ds
    df = _bo()
    df["label"] = np.where(np.random.default_rng(99).random(len(df)) < 0.3, "fake", "real")
    df.to_csv(tmp_path / "x.csv", index=False)
    with pytest.raises(dl.DataValidationError, match="không có nhãn thật/giả"):
        ds.load_uploaded(str(tmp_path / "x.csv"), "up_x", "x.csv", 100, {}, 1)
    df["source_stance"] = "trái"
    df.to_csv(tmp_path / "x.csv", index=False)
    assert set(ds.load_uploaded(str(tmp_path / "x.csv"), "up_x", "x.csv", 100, {}, 1)["label"]) == {"real"}


@pytest.mark.parametrize("ten,doi", [
    ("cham_phay.csv", lambda d: d.to_csv(index=False, sep=";").encode()),
    ("cham_phay_bom.csv", lambda d: d.to_csv(index=False, sep=";").encode("utf-8-sig")),
    ("tab.csv", lambda d: d.to_csv(index=False, sep="\t").encode()),
    ("phay.tsv", lambda d: d.to_csv(index=False).encode()),
    ("dong_sep.csv", lambda d: b"sep=;\r\n" + d.to_csv(index=False, sep=";").encode()),
])
def test_dau_ngan_cot_khac_dau_phay_van_doc_dung(app_env, ten, doi):
    d = _bo()
    d["ghi_chu"] = "một, hai; ba"
    chuan = app_env["upload"]("phay.csv", _csv(d))["summary"]
    r = app_env["upload"](ten, doi(d))
    assert not r["can_dieu_chinh"] and r["summary"] == chuan


def test_tep_dau_phay_khong_bi_doan_nham(tmp_path):
    p = tmp_path / "a.csv"
    for nd in ("source,target,\"a;b;c;d;e;f;g;h\"\nx,y,1\n", "chi_mot_cot\n1;2\n", "a,b;c\n1,2;3\n"):
        p.write_text(nd, encoding="utf-8")
        assert dl.nhan_dau_phan_cach(str(p)) == {"sep": ","}


def test_khong_cho_mot_cot_vua_la_nguoi_gui_vua_la_nguoi_nhan(app_env):
    tho = pd.DataFrame({"ai": list("abc") * 5, "voi_ai": list("bca") * 5})
    t = app_env["upload"]("x.csv", _csv(tho))
    gui = lambda m: app_env["client"].post("/api/finalize_mapping", json={"temp_id": t["temp_id"], "mapping": m}).get_json()
    assert "hai cột khác nhau" in gui({"source": "ai", "target": "ai"})["loi"]
    assert gui({"source": "ai", "target": "voi_ai"})["ok"]
    g = cm.suggest_column_sources(pd.DataFrame(columns=["source_to_target"]), ["source", "target"])
    assert g["source"]["de_xuat"] and g["target"]["de_xuat"] is None


def _nap(e, ten, nd, ma):
    return e["client"].post("/api/upload", data={"file": (io.BytesIO(nd), ten)}, headers={"X-Ma-Luot": ma},
                            content_type="multipart/form-data")


def test_huy_giua_chung_thi_giu_nguyen_bo_cu(app_env, monkeypatch):
    c = app_env["client"]
    app_env["upload"]("cu.csv", _csv(_bo()))
    truoc, so_tep = c.get("/api/upload_page_state").get_json()["social"], _so_tep(app_env)
    goc = dl.load_dataframe

    def doc(*a, **k):
        with c.session_transaction() as s:
            sid = s["sid"]
        app_env["A"]._LUOT_NAP[(sid, "m1")] = "huy"
        return goc(*a, **k)

    monkeypatch.setattr(app_env["A"].dl, "load_dataframe", doc)
    r = _nap(app_env, "moi.csv", _csv(_bo(seed=7)), "m1")
    assert r.status_code == 409 and "hủy" in r.get_json()["loi"]
    assert c.get("/api/upload_page_state").get_json()["social"] == truoc
    assert _so_tep(app_env) == so_tep and "moi.csv" not in str(app_env["A"].freg.load_registry())


def test_huy_som_va_huy_muon(app_env):
    c = app_env["client"]
    c.get("/upload")
    assert c.post("/api/huy_luot", json={"ma": "a"}).get_json()["huy_duoc"] is True
    assert _nap(app_env, "x.csv", _csv(_bo()), "a").status_code == 409
    assert _nap(app_env, "x.csv", _csv(_bo()), "b").status_code == 200
    assert c.post("/api/huy_luot", json={"ma": "b"}).get_json()["huy_duoc"] is False


def test_bao_so_dong_bi_bo_va_ly_do(app_env):
    d = _bo().reset_index(drop=True).astype({"label": object})
    n = len(d)
    d.loc[:4, "label"] = "???"
    d.loc[5:7, "source"] = "   "
    d = pd.concat([d, d.tail(2)], ignore_index=True)
    s = app_env["upload"]("ban.csv", _csv(d))["summary"]
    assert s["dong_bo"] == {"nhan_duoc": n + 2, "nhan_la": 5, "thieu_o": 3, "trung": 2} and s["so_dong"] == n - 8
    assert app_env["client"].get("/api/upload_page_state").get_json()["social"]["dong_bo"]["nhan_la"] == 5
    assert app_env["upload"]("sach.csv", _csv(_bo()))["summary"]["dong_bo"] is None


def test_ma_bo_doi_khi_doi_du_lieu(app_env):
    ma = lambda: app_env["client"].get("/api/current_summary").get_json()["ma_bo"]
    assert ma() is None
    app_env["upload"]("a.csv", _csv(_bo()))
    a = ma()
    assert a and a == ma()
    app_env["upload"]("b.csv", _csv(_bo(seed=7)))
    assert ma() not in (None, a)
    app_env["client"].post("/api/reset_data", json={})
    assert ma() is None


def test_duong_dan_sai_va_ten_dai(app_env):
    c = app_env["client"]
    r = c.get("/buong-am-vang")
    assert r.status_code == 404 and "Về trang Nạp dữ liệu" in r.get_data(as_text=True)
    assert c.get("/api/khong-co").get_json()["loi"]
    r = c.post("/api/echo_params", json={"k_dat": ""}).get_json()["loi"]
    assert "Số chỉ số phải đạt (k)" in r and "để trống" in r and "k_dat" not in r


def test_may_khac_trong_mang_khong_xoa_duoc_kho_bai(app_env):
    c = app_env["client"]
    lan = {"REMOTE_ADDR": "192.168.1.9", "HTTP_HOST": "192.168.1.2:5000"}
    assert c.delete("/api/real_posts/P1", environ_overrides=lan).status_code == 403
    assert c.post("/api/real_posts/reset", json={}, environ_overrides=lan).status_code == 403


def test_cau_hinh_mau_nam_trong_khoang_cua_o_nhap():
    """Ô nhập báo lỗi khi số ngoài khoảng, nên mọi cấu hình bấm sẵn phải lọt khoảng ghi trên trang."""
    import re
    from core import social_world_sim as sw
    html = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app", "templates", "sim_dataset.html"), encoding="utf-8").read()
    o = {k: (float(a), float(b)) for k, a, b in re.findall(r'id="sw-(\w+)" type="number" min="([\d.]+)" max="([\d.]+)"', html)}
    for ten, p in sw.PRESETS.items():
        for k, v in {**sw.DEFAULT_PARAMS, **p}.items():
            if k in o:
                assert o[k][0] <= v <= o[k][1], (ten, k, v)
