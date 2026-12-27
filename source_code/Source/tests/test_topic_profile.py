"""Gán chủ đề & phe."""

import pandas as pd

from core import echo_params as ep
from core import topic_profile as tp


class FakeTopic:
    def __init__(self, table, conf=0.9):
        self.calls = 0
        self.table = table
        self.conf = conf

    def __call__(self, texts, langs=None):
        self.calls += 1
        return [{"chu_de": self.table.get(t.split()[0], "Khác"), "do_tin_cay": self.conf} for t in texts]


def _rows(n_events=4, per=3, content=True, chu_de=None):
    rows = []
    for e in range(n_events):
        for k in range(per):
            r = {"source": f"u{e}{k}", "target": f"a{e}", "relation": "retweet", "event_id": f"e{e}",
                 "label": "fake" if e % 2 else "real"}
            if content:
                r["content"] = f"{'vaccine' if e < 2 else 'election'} text {e} {k}"
            if chu_de is not None:
                r["chu_de"] = chu_de
            rows.append(r)
    return pd.DataFrame(rows)


P = ep.DEFAULTS


def test_existing_column_used():
    fn = FakeTopic({})
    d, meta = tp.assign_topics_and_phe(_rows(chu_de="COVID-19"), P, topic_fn=fn)
    assert fn.calls == 0 and meta["nguon_chu_de"] == "cot_san_co"
    assert set(d["chu_de_dong"]) == {"COVID-19"}
    assert set(d["loai_phe"]) == {"label"} and set(d["phe"]) == {"fake", "real"}


def test_classified_per_event():
    fn = FakeTopic({"vaccine": "Sức khoẻ", "election": "Chính trị"})
    d, meta = tp.assign_topics_and_phe(_rows(), P, topic_fn=fn)
    assert fn.calls == 4
    assert meta["nguon_chu_de"] == "phan_loai_su_kien" and meta["so_su_kien_phan_loai"] == 4
    assert d.loc[d["event_id"] == "e0", "chu_de_dong"].unique().tolist() == ["Sức khoẻ"]
    assert d.loc[d["event_id"] == "e3", "chu_de_dong"].unique().tolist() == ["Chính trị"]


def test_low_confidence_other():
    fn = FakeTopic({"vaccine": "Sức khoẻ", "election": "Chính trị"}, conf=0.1)
    d, _ = tp.assign_topics_and_phe(_rows(), P, topic_fn=fn)
    assert set(d["chu_de_dong"]) == {tp.KHAC}


def test_nothing_available():
    d, meta = tp.assign_topics_and_phe(_rows(content=False), P, topic_fn=FakeTopic({}))
    assert d["chu_de_dong"].isna().all() or all(x is None for x in d["chu_de_dong"])
    assert meta["nguon_chu_de"] == "khong_xac_dinh" and meta["ty_le_xac_dinh"] == 0


def test_merge_top_n():
    df = _rows(n_events=6, per=2, content=False)
    df["chu_de"] = [f"T{i % 6}" for i in range(len(df))]
    df.loc[df.index < 4, "chu_de"] = "T0"
    d, meta = tp.assign_topics_and_phe(df, {**P, "so_chu_de_toi_da": 3}, topic_fn=FakeTopic({}))
    names = [t["ten"] for t in meta["danh_sach_chu_de"]]
    assert tp.KHAC in names and len(names) == 4 and names[0] == "T0"


def test_stance_used_when_label_uninformative():
    df = _rows(content=False)
    df["label"] = "real"
    df["target_stance"] = ["Phe 1" if i % 2 else "Phe 2" for i in range(len(df))]
    d, meta = tp.annotate_basic(df)
    assert set(d["loai_phe"]) == {"stance"} and set(d["phe"]) == {"Phe 1", "Phe 2"}
