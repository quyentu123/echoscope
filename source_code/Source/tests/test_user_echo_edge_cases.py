"""Trường hợp biên của chỉ số cá nhân."""

import networkx as nx
import pandas as pd

from conftest import doc01_params
from core import graph_builder as gb
from core import topic_profile as tp
from core import user_echo as ue


def _df(rows, **extra):
    df = pd.DataFrame(rows, columns=["source", "target", "event_id", "label"])
    df["relation"] = "retweet"
    for k, v in extra.items():
        df[k] = v
    return df


def _run(df, partition, **kw):
    params = doc01_params(**kw)
    d, _ = tp.annotate_basic(df)
    g = gb.build_directed_graph(d)
    udf = ue.compute_user_indicators(d, g, partition, params)
    udf, _ = ue.apply_thresholds(udf, params)
    return udf


def _ring_rows(nodes, reps=3, label="fake"):
    rows = []
    k = len(nodes)
    for i in range(k):
        for r in range(reps):
            rows.append((nodes[i], nodes[(i + 1) % k], f"e{r}", label))
    return rows


def test_one_phe_and_no_topic():
    rows = _ring_rows(["a", "b", "c", "d"])
    udf = _run(_df(rows), {n: 0 for n in "abcd"})
    r = udf.loc["a"]
    assert r["P3"] is None and r["ly_do_khong_tinh"]["P3"] == "dataset_mot_phe"
    assert r["P4"] is None and r["ly_do_khong_tinh"]["P4"] == "dataset_mot_chu_de"


def test_single_interaction_is_insufficient():
    rows = _ring_rows(["a", "b", "c"]) + [("z", "a", "e9", "real")]
    udf = _run(_df(rows), {"a": 0, "b": 0, "c": 0, "z": 1})
    assert udf.loc["z"]["n_tuong_tac"] == 1
    assert udf.loc["z"]["dat_ca_nhan"] is None
    assert udf.loc["z"]["P1"] is None


def test_two_node_community_no_p5():
    rows = [("a", "b", "e1", "fake"), ("b", "a", "e2", "fake"), ("a", "b", "e3", "real"), ("b", "a", "e4", "real")]
    udf = _run(_df(rows), {"a": 0, "b": 0})
    assert udf.loc["a"]["P5"] == 0 and udf.loc["b"]["P5"] == 0


def test_large_community_uses_level_a():
    nodes = [f"n{i}" for i in range(60)]
    rows = _ring_rows(nodes, reps=2)
    udf = _run(_df(rows), {n: 0 for n in nodes}, kich_thuoc_toi_da_P5b=50)
    r = udf.loc["n0"]
    assert r["P5"] == 1 and r["P5_muc"] == "a" and r["muc_chinh_xac"] == "xap_xi"


def test_cycle_limit_cut():
    nodes = list("abcdefg")
    rows = [(a, b, f"e{i}", "fake") for i, (a, b) in enumerate((a, b) for a in nodes for b in nodes if a != b)]
    udf = _run(_df(rows), {n: 0 for n in nodes}, gioi_han_chu_trinh=100)
    assert udf["P5_bi_cat"].all()
    assert (udf["P5"] == 1).all()
