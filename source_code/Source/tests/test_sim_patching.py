"""Thang vá dữ liệu mô phỏng (sim_patcher)."""
import random

import networkx as nx
import pytest

from core import echo_params as ep
from core import path_homology as ph
from core import pipeline_core as pcore
from core import sim_builder as sb
from core import sim_patcher as sp

from sim_data import background, planted_real, tree_group


def _params(**kw):
    return ep.load_params({"muc_tieu_buong": 1, "che_do_va": "va_canh", **kw})["params"]


def _build(tmp_path, parts, name="x.csv", **kw):
    params = _params(**kw)
    df, _ = sb.merge(parts)
    final = lambda d: pcore.run_headless(d, params, seed=42, profiles=True)
    return df, sb.run_build(df, params, 42, "", str(tmp_path / name), final, allow_borrow=False), params


def _node_source(df):
    out = {}
    for c in ("source", "target"):
        for n, k in zip(df[c], df["nguon_key"]):
            out.setdefault(n, set()).add(k)
    return out


def test_1_no_patch_when_natural_chamber(tmp_path):
    _, res, _ = _build(tmp_path, [planted_real()])
    m = res["manifest"]
    assert not (res["df"]["loai_dong"] == "va").any() and not m["cac_buoc"]
    assert m["ket_qua"]["so_buong"] >= 1 and all(b["phan_loai"] == "tu_nhien" for b in m["ket_qua"]["buong"])


def test_2a_b2_closes_cycles_on_tree():
    df, _ = sb.merge([tree_group("a"), background("b")])
    out = pcore.run_headless(df, _params(), seed=42, profiles=False)
    ctx = sp._Ctx(out, df)
    mem = sorted(n for n in ctx.g.nodes if str(n).startswith("a:"))
    assert ph.compute_path_homology(ctx.g.subgraph(mem))["betti_1"] == 0
    rows = sp.patch_b2(ctx, mem, "a", "B2-001", cap=10, rnd=random.Random(1), th={"gamma": 0, "gamma_scc": 0})
    assert rows, "B2 phải thêm được cạnh khép vòng"
    assert ph.compute_path_homology(ctx.g.subgraph(mem))["betti_1"] >= 1
    for r in rows:
        assert r["source"].startswith("a:") and r["target"].startswith("a:") and r["nguon_key"] == "a"
        assert ctx.shared_events(r["source"], r["target"]), "cạnh vá phải nối hai người đã cùng một sự kiện thật"
        assert r["loai_dong"] == "va" and r["ma_thao_tac"] == "B2-001" and r["event_id"].startswith("va:B2-001:")


def test_2b_counterfactual_marks_nho_va(tmp_path):
    df, _ = sb.merge([planted_real()])
    out = pcore.run_headless(df, _params(), seed=42, profiles=False)
    cid = next(c for c, v in out["classification"].items() if v["la_echo_chamber"])
    mem = {n for n, c in out["partition"].items() if c == cid}
    inside = df.index[df["source"].isin(mem) & df["target"].isin(mem)]
    pick = inside[: int(len(inside) * 0.5)]
    df.loc[pick, "loai_dong"] = "va"
    df.loc[pick, "ma_thao_tac"] = "B3-001"
    params = _params(che_do_va="khong_va")
    final = lambda d: pcore.run_headless(d, params, seed=42, profiles=True)
    res = sb.run_build(df, params, 42, "", str(tmp_path / "v.csv"), final, allow_borrow=False)
    bs = [b for b in res["manifest"]["ket_qua"]["buong"] if b["ty_le_canh_va"] > 0]
    assert bs and all(b["phan_loai"] == "nho_va" and b["dieu_kien_nho_va"] for b in bs)
    b = bs[0]
    for k in b["dieu_kien_nho_va"]:
        d = b["minh_chung"]["dieu_kien"][k]
        assert d["dat"] and not d["khi_bo_va"]["dat"]


def test_3_no_cross_source_edges(tmp_path):
    _, res, _ = _build(tmp_path, [tree_group("a", n_events=3), background("b")], kich_thuoc_ung_vien_min=5)
    df = res["df"]
    src = _node_source(df[df["loai_dong"] != "va"])
    va = df[df["loai_dong"] == "va"]
    assert len(va)
    for u, v, k in zip(va["source"], va["target"], va["nguon_key"]):
        assert src[u] == {k} and src[v] == {k}


def test_4_original_rows_untouched(tmp_path):
    before, res, _ = _build(tmp_path, [tree_group("a", n_events=3), background("b")], kich_thuoc_ung_vien_min=5)
    after = res["df"]
    cols = ["source", "target", "relation", "event_id", "label", "nguon_key", "nguon_file", "loai_dong"]
    a = before[cols].astype(str).sort_values(cols).reset_index(drop=True)
    b = after[after["loai_dong"] == "goc"][cols].astype(str).sort_values(cols).reset_index(drop=True)
    assert a.equals(b)


def test_5_patch_limit_and_warning(tmp_path):
    _, res, _ = _build(tmp_path, [tree_group("a", n_events=3), background("b")], ty_le_va_toi_da=0.05,
                       kich_thuoc_ung_vien_min=5)
    m = res["manifest"]
    assert all(b["ty_le_canh_va"] <= 0.05 + 1e-9 for b in m["ket_qua"]["buong"])
    if m["ket_qua"]["so_buong"] < 1:
        assert m["ket_qua"]["dat_muc_tieu"] is False and any("Chưa đạt mục tiêu" in c for c in m["canh_bao"])


def test_6_khong_va(tmp_path):
    _, res, _ = _build(tmp_path, [tree_group("a"), background("b")], che_do_va="khong_va")
    df, m = res["df"], res["manifest"]
    assert not df["loai_dong"].isin(["va", "tong_hop"]).any() and not m["cac_buoc"]
    if not m["ket_qua"]["so_buong"]:
        assert any("không có buồng" in c for c in m["canh_bao"]) and m["chan_doan_ban_dau"]["ly_do_chinh"]


def test_7_b5_synthetic(tmp_path):
    _, res, _ = _build(tmp_path, [background("b", 4, 20, 6)], che_do_va="cho_phep_tong_hop")
    m = res["manifest"]
    assert any(b["bac"] == "B5" for b in m["cac_buoc"])
    tong = [b for b in m["ket_qua"]["buong"] if b["phan_loai"] == "tong_hop"]
    assert tong
    out = res["out"]
    mem = [n for n, c in out["partition"].items() if c == tong[0]["community_id"]]
    assert all(str(n).startswith("syn:") for n in mem)


def test_10_deterministic(tmp_path):
    _, r1, _ = _build(tmp_path, [planted_real(), tree_group("a")], name="a.csv")
    _, r2, _ = _build(tmp_path, [planted_real(), tree_group("a")], name="b.csv")
    assert r1["manifest"]["hash_du_lieu"] == r2["manifest"]["hash_du_lieu"]
    strip = lambda m: {k: v for k, v in m.items() if k != "tao_luc"}
    assert strip(r1["manifest"]) == strip(r2["manifest"])
