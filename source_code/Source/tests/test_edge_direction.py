"""Phát hiện / chuẩn hoá hướng cạnh."""

import pandas as pd
import pandas.testing as pdt

from core import edge_direction as edir


def _cascade(n_events=30, fan=6):
    rows = []
    for e in range(n_events):
        author = f"A{e}"
        for k in range(fan):
            rows.append({"source": f"R{e}_{k}", "target": author, "relation": "retweet",
                         "event_id": f"e{e}", "label": "fake", "source_stance": "s", "target_stance": "t"})
    return pd.DataFrame(rows)


def test_actor_to_author_kept():
    df = _cascade()
    kq = edir.detect_direction(df)
    assert kq["huong"] == "actor_to_author"
    out, info = edir.normalize_direction(df, "auto", kq)
    assert info["da_dao"] is False and out is df


def test_reversed_is_restored():
    df = _cascade()
    rev = df.rename(columns={"source": "target", "target": "source",
                             "source_stance": "target_stance", "target_stance": "source_stance"})[df.columns]
    before = rev.copy()
    kq = edir.detect_direction(rev)
    assert kq["huong"] == "author_to_actor"
    out, info = edir.normalize_direction(rev, "auto", kq)
    assert info["da_dao"] is True
    pdt.assert_frame_equal(out.reset_index(drop=True), df.reset_index(drop=True))
    pdt.assert_frame_equal(rev, before)


def test_few_events_unknown():
    df = _cascade(n_events=5)
    kq = edir.detect_direction(df)
    assert kq["huong"] == "khong_ro"
    out, info = edir.normalize_direction(df, "auto", kq)
    assert info["da_dao"] is False
    assert edir.direction_note(info)


def test_forced_modes():
    df = _cascade()
    out, info = edir.normalize_direction(df, "dao")
    assert info["da_dao"] and (out["source"] == df["target"]).all()
    out, info = edir.normalize_direction(df, "giu")
    assert not info["da_dao"] and out is df
