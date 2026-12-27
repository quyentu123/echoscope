"""Minh chứng và phản chứng của buồng trong dữ liệu mô phỏng."""
import pandas as pd

from core import column_mapper as cm
from core import data_loader as dl
from core import echo_params as ep
from core import pipeline_core as pcore
from core import sim_builder as sb
from core import sim_evidence as sev
from core import sim_manifest as sman
from core import user_codec as ucodec

from app_env import app_env
from sim_data import planted_real

KEY = {"mat_do": "internal_density", "ket_noi_ngoai": "external_connectivity", "scc": "scc_ratio", "beta_1": "betti_1"}


def _build(tmp_path, df, **kw):
    params = ep.load_params({"muc_tieu_buong": 1, "che_do_va": "khong_va", **kw})["params"]
    final = lambda d: pcore.run_headless(d, params, seed=42, profiles=True)
    return sb.run_build(df, params, 42, "", str(tmp_path / "x.csv"), final, allow_borrow=False), params


def test_8_evidence_matches_pipeline_on_reload(tmp_path):
    df, _ = sb.merge([planted_real()])
    res, params = _build(tmp_path, df)
    out = pcore.run_headless(dl.load_dataframe(cm.read_raw(str(tmp_path / "x.csv")), "social"), params, seed=42)
    assert res["manifest"]["ket_qua"]["buong"]
    for b in res["manifest"]["ket_qua"]["buong"]:
        c = out["classification"][b["community_id"]]
        assert c["la_echo_chamber"]
        for k, col in KEY.items():
            assert b["minh_chung"]["dieu_kien"][k]["gia_tri"] == c[col]
        assert b["minh_chung"]["dieu_kien"]["tin_gia"]["dat"] == c["chi_tiet_dieu_kien"]["dieu_kien_5"]


def test_9_cycles_are_real_and_patch_edges_marked(tmp_path):
    df, _ = sb.merge([planted_real()])
    out0 = pcore.run_headless(df, ep.get_params(), seed=42, profiles=False)
    cid = next(c for c, v in out0["classification"].items() if v["la_echo_chamber"])
    mem = {n for n, c in out0["partition"].items() if c == cid}
    inside = df.index[df["source"].isin(mem) & df["target"].isin(mem)]
    df.loc[inside[::4], ["loai_dong", "ma_thao_tac"]] = ["va", "B2-001"]
    res, _ = _build(tmp_path, df)
    g = res["out"]["graph"]
    rev = {v: k for k, v in ucodec.build_code_map(res["df"], "social").items()}
    seen_va = False
    for b in res["manifest"]["ket_qua"]["buong"]:
        for cyc in b["minh_chung"]["dieu_kien"]["beta_1"]["minh_chung"]["chu_trinh_khong_bi_lap"]:
            assert len(cyc["canh"]) >= 3
            for e in cyc["canh"]:
                u, v = rev[e["tu"]], rev[e["den"]]
                assert g.has_edge(u, v), "chu trình minh chứng phải là chu trình có hướng thật"
                assert e["loai"] == sev.edge_kind(g[u][v])
                if e["loai"] == "va":
                    seen_va = True
                    assert "B2-001" in e["ma_thao_tac"]
    assert seen_va


def test_11_manifest_current_detects_changed_data(app_env, tmp_path):
    A, c = app_env["A"], app_env["client"]
    up = app_env["upload"]("sim.csv")
    sf = up["temp_id"]
    path = app_env["dir"] / "uploads" / sf
    sman.MANIFEST_DIR = str(tmp_path / "man")
    st = next(iter(A.SESSION_STORE.values()))
    sman.save(sf, {"stored_filename": sf, "hash_du_lieu": sman.file_hash(str(path)), "so_dong": len(st["social_df"]),
                   "ket_qua": {"so_buong": 0, "buong": []}})
    r = c.get("/api/sim_manifest/current").get_json()
    assert r["co_ho_so"] and r["khop"] is True
    st["social_df"] = st["social_df"].head(5).copy()
    r = c.get("/api/sim_manifest/current").get_json()
    assert r["co_ho_so"] and r["khop"] is False and "không còn khớp" in r["ly_do"]
    with open(path, "a", encoding="utf-8") as f:
        f.write("x,y,retweet,e9,fake,1,COVID-19,more\n")
    st["social_df"] = pd.DataFrame()
    r = c.get("/api/sim_manifest/current").get_json()
    assert r["khop"] is False
