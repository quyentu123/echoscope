"""Các phương pháp phát hiện buồng trong nghiên cứu (core/ec_methods.py, method_bench.py)."""

import os
import time

import networkx as nx
import pandas as pd
import pytest

from core import ec_methods as ecm
from core import echo_params as ep
from core import graph_builder as gb
from core import topic_profile as tp

HERE = os.path.dirname(os.path.abspath(__file__))


def _rows(edges, label):
    return [{"source": u, "target": v, "relation": "retweet", "event_id": f"e{u}{v}", "label": label} for u, v in edges]


def _two_clusters(label_a="fake", label_b="real", stance=False):
    a = [f"a{i}" for i in range(6)]
    b = [f"b{i}" for i in range(6)]
    ring = lambda m: [(u, v) for u in m for v in m if u != v]
    df = pd.DataFrame(_rows(ring(a), label_a) + _rows(ring(b), label_b))
    if stance:
        df["label"] = "real"
        df["source_stance"] = df["target_stance"] = ["Phe A" if s.startswith("a") else "Phe B" for s in df["source"]]
    d, _ = tp.annotate_basic(df)
    g = gb.build_directed_graph(d)
    part = {n: (0 if n.startswith("a") else 1) for n in g.nodes()}
    return {"graph": g, "df_annot": d, "partition": part, "thresholds": {}}, set(a), set(b)


def test_two_separated_clusters_are_chambers():
    st, a, b = _two_clusters()
    params = ep.get_params()
    ctx = ecm._ctx(st, params)
    for ma in ("MPR", "CON", "CIN"):
        r = ecm.run_method(ma, st, params, ctx=ctx)
        assert r["ap_dung"], ma
        got = sorted(sorted(m) for m in r["buong"].values())
        assert got == sorted([sorted(a), sorted(b)]), (ma, got)
    r = ecm.run_method("MPR", st, params, ctx=ctx)
    for cid in r["buong"]:
        assert r["chi_so_cong_dong"][cid]["purity"] == 1.0
        assert r["chi_so_cong_dong"][cid]["conductance"] == pytest.approx(0.0, abs=1e-9)


def test_purity_and_conductance_by_hand():
    ug = nx.Graph()
    ug.add_edges_from([(1, 2), (2, 3), (1, 3), (4, 5), (5, 6), (4, 6), (3, 4)])
    assert ecm.conductance(ug, {1, 2, 3}) == pytest.approx(1 / 7)
    x = {1: 1.0, 2: 1.0, 3: -1.0, 4: 0.0}
    assert ecm.purity({1, 2, 3}, x, "side") == pytest.approx(2 / 3)
    assert ecm.purity({1, 2, 3, 4}, x, "morini") == pytest.approx(2 / 4)
    assert ecm.purity({5, 6}, x) is None


def test_rwc_extremes():
    a = nx.complete_graph(10)
    b = nx.relabel_nodes(nx.complete_graph(10), lambda n: n + 10)
    two = nx.union(a, b)
    assert ecm.rwc(two, set(range(10)), set(range(10, 20))) == pytest.approx(1.0)
    rnd = nx.gnp_random_graph(80, 0.2, seed=3)
    nodes = list(rnd.nodes())
    assert abs(ecm.rwc(rnd, set(nodes[::2]), set(nodes[1::2]))) < 0.25


def test_cinelli_individual_labels():
    g = nx.DiGraph()
    g.add_edges_from([("u", "v"), ("w", "z")])
    ctx = {"x": {"u": 1.0, "v": 1.0, "w": 1.0, "z": -1.0}, "g": g, "min_size": 3}
    built = {"cong_dong": {0: {"u", "v", "w", "z"}}, "chi_so": {0: {"nghieng_tb": 0.5}},
             "xn": {"u": 1.0, "v": None, "w": -1.0, "z": None}}
    _, nhan = ecm._decide("CIN", built, ctx, {"tau": 0.5})
    assert nhan["u"] == "vung_buong"
    assert nhan["w"] == "lech_moi_truong"
    assert nhan["v"] == "thieu_du_lieu"


def test_no_label_or_stance_not_applicable():
    df = pd.DataFrame(_rows([("a", "b"), ("b", "c"), ("c", "a")], "real"))
    df["label"] = None
    d, _ = tp.annotate_basic(df)
    st = {"graph": gb.build_directed_graph(d), "df_annot": d, "partition": {"a": 0, "b": 0, "c": 0}, "thresholds": {}}
    for ma in ("CON", "MPR", "CIN", "RWC", "INF"):
        r = ecm.run_method(ma, st, ep.get_params())
        assert r["ap_dung"] is False and "nhãn" in r["ly_do_khong_ap_dung"]


@pytest.mark.skipif(ecm.co_goi("infomap"), reason="đã cài infomap")
def test_infomap_missing():
    st, _, _ = _two_clusters()
    r = ecm.run_method("INF", st, ep.get_params())
    assert r["ap_dung"] is False and "infomap" in r["ly_do_khong_ap_dung"]


def test_stance_mode_leaning():
    st, a, _ = _two_clusters(stance=True)
    st["thresholds"] = {"tieu_chi_5": "dong_nhat_quan_diem"}
    lean = ecm.leaning(st["df_annot"], "dong_nhat_quan_diem")
    assert lean["che_do"] == "stance"
    assert {round(lean["x"][n]) for n in a} == {1 if lean["phe"][0] == "Phe A" else -1}


def test_bench_quick_s1():
    from core.validation import method_bench as mb
    t = time.time()
    res = mb.run("nhanh", "bai_bao", kich_ban=("S1",), save=False)
    assert time.time() - t < 60
    for k in ("tong", "theo_kich_ban", "nhan_xet", "nguong_chon", "seeds", "mo_ta_kich_ban"):
        assert k in res
    pps = {r["pp"] for r in res["tong"]}
    assert pps == set(ecm.MA)
    m2 = next(r for r in res["tong"] if r["pp"] == "M2")
    assert m2["ap_dung"] and m2["f1_tb"] is not None


def test_m2_matches_web_classification():
    from core import pipeline_core as pc
    from core.validation import scenarios as sc
    out = pc.run_headless(sc.generate("S1", 7500).df, ep.get_params(), seed=7500)
    r = ecm.run_method("M2", out, ep.get_params())
    assert set(r["buong"]) == {c for c, v in out["classification"].items() if v["la_echo_chamber"]}
    assert ecm.in_chamber(r) == set(out["user_echo"].loc[out["user_echo"]["nhan"] == "loi", "node"])


def test_no_hardcoded_scores_in_page():
    html = open(os.path.join(HERE, "..", "app", "templates", "baselines.html"), encoding="utf-8").read()
    assert "0,945" not in html and "0.945" not in html


def test_bench_do_lai_khi_vua_cai_thu_vien(monkeypatch):
    """Kết quả đo lúc thiếu infomap phải được đo lại sau khi cài infomap."""
    from core.validation import method_bench as mb
    monkeypatch.setattr(mb.ecm, "co_goi", lambda g: g == "infomap")
    assert mb.can_do_lai({"phien_ban_do": mb.PHIEN_BAN_DO, "thu_vien": {"cdlib": False, "pymetis": False, "infomap": False}})
    assert not mb.can_do_lai({"phien_ban_do": mb.PHIEN_BAN_DO, "thu_vien": {"cdlib": False, "pymetis": False, "infomap": True}})
    assert mb.can_do_lai({"thu_vien": {"cdlib": False, "pymetis": False, "infomap": True}})


@pytest.mark.skipif(not ecm.co_goi("infomap"), reason="cần gói infomap")
def test_inf_khong_doi_theo_lan_khoi_dong():
    """INF từng ra số khác nhau mỗi lần mở app vì thứ tự tập hợp của Python đổi theo PYTHONHASHSEED."""
    import subprocess, sys
    ma = ("import sys; sys.path.insert(0, 'app')\n"
          "from core.validation import method_bench as mb\n"
          "from core import echo_params as ep\n"
          "print([r['f1'] for sd in (7800, 7803, 7806) for r in mb._one('S8', sd, ep.get_params({}), {k: [v] for k, v in mb.ecm.NGUONG_BAI_BAO.items()}) if r['pp'] == 'INF'])")
    goc = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ra = {subprocess.run([sys.executable, "-c", ma], cwd=goc, capture_output=True, text=True,
                         env={**os.environ, "PYTHONHASHSEED": str(h)}).stdout.strip() for h in (1, 2, 3)}
    assert len(ra) == 1 and ra != {""}, ra
