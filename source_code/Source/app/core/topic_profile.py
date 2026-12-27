"""
topic_profile.py
================
Gắn cho mỗi dòng tương tác 3 cột: `loai_phe`, `phe`, `chu_de_dong`.

Dòng `source → target` là source tương tác với nội dung của target, nên lập trường của tin lấy từ `target_stance` khi có.

Phe (xét theo từng nhóm `nguon_dataset`, không có cột này thì cả bảng là một nhóm):
  1. `label` có từ 2 giá trị, thiểu số ≥ 2% → loai_phe = "label".
  2. Cột stance có giá trị ở ≥ 50% dòng → loai_phe = "stance".
  3. Còn lại là None.

Chủ đề: dùng cột `chu_de`/`topic` nếu có, không thì phân loại theo sự kiện bằng mô hình (bỏ phiếu đa số trên vài nội dung
mẫu), không có nội dung thì None và chỉ số chủ đề bị tắt.
"""

from __future__ import annotations

import hashlib
from collections import Counter

import pandas as pd

KHAC = "Chủ đề khác"
MIN_MINORITY = 0.02
MIN_STANCE_COVER = 0.5


def _clean_str(series: pd.Series) -> pd.Series:
    s = series.astype("string").str.strip()
    s = s.mask(s.isin(["", "nan", "None", "none", "NaN", "<NA>"]))
    return s.astype(object).where(s.notna(), None)


def _phe_columns(df: pd.DataFrame) -> tuple[list, list, dict]:
    """Trả (loai_phe, phe, so_phe) theo quy tắc nhóm nguon_dataset."""
    n = len(df)
    loai = [None] * n
    phe = [None] * n
    groups = df.groupby("nguon_dataset", sort=False).indices if "nguon_dataset" in df.columns \
        else {None: range(n)}
    label = _clean_str(df["label"]) if "label" in df.columns else None
    tst = _clean_str(df["target_stance"]) if "target_stance" in df.columns else None
    sst = _clean_str(df["source_stance"]) if "source_stance" in df.columns else None
    for _, idx in groups.items():
        idx = list(idx)
        if not idx:
            continue
        if label is not None:
            vc = label.iloc[idx].value_counts()
            if len(vc) >= 2 and vc.iloc[-1] / max(1, vc.sum()) >= MIN_MINORITY:
                for i in idx:
                    v = label.iat[i]
                    if v is not None:
                        loai[i], phe[i] = "label", v
                continue
        col = None
        for cand in (tst, sst):
            if cand is not None and cand.iloc[idx].notna().mean() >= MIN_STANCE_COVER:
                col = cand
                break
        if col is not None:
            for i in idx:
                v = col.iat[i]
                if v is not None:
                    loai[i], phe[i] = "stance", v
    so_phe = {"label": sum(1 for x in loai if x == "label"), "stance": sum(1 for x in loai if x == "stance")}
    return loai, phe, so_phe


def _existing_topic(df: pd.DataFrame) -> pd.Series | None:
    out = None
    for c in ("chu_de", "topic"):
        if c in df.columns:
            s = _clean_str(df[c])
            out = s if out is None else out.where(out.notna(), s)
    return out


def annotate_basic(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Thêm loai_phe, phe, chu_de_dong trên bản sao (chủ đề chỉ từ cột có sẵn)."""
    d = df.reset_index(drop=True)
    loai, phe, so_phe = _phe_columns(d)
    d["loai_phe"] = loai
    d["phe"] = phe
    topic = _existing_topic(d)
    d["chu_de_dong"] = topic if topic is not None else None
    n_top = int(pd.Series(d["chu_de_dong"]).dropna().nunique())
    meta = {"nguon_chu_de": "cot_san_co" if n_top else "khong_xac_dinh",
            "so_chu_de": n_top, "so_phe": so_phe}
    return d, meta


def _default_topic_fn(texts, langs=None):
    from .topic_classifier import classify_topics
    try:
        return classify_topics(texts, langs)
    except ValueError:
        return []


def _sample_hash(texts: list[str]) -> str:
    return hashlib.sha1("\x1f".join(texts).encode("utf-8", "ignore")).hexdigest()


def assign_topics_and_phe(df: pd.DataFrame, params: dict, topic_fn=None, on_progress=None,
                          cache: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Gán chủ đề và phe đầy đủ: chủ đề có sẵn, phân loại theo sự kiện, rồi None. Chỉ giữ N chủ đề lớn nhất, gộp phần còn lại.

    `cache`: dict {hash nội dung mẫu: (chu_de, do_tin_cay)} dùng lại giữa các lần chạy.
    """
    d = df.reset_index(drop=True)
    loai, phe, so_phe = _phe_columns(d)
    d["loai_phe"] = loai
    d["phe"] = phe
    n = len(d)
    topic = _existing_topic(d)
    topic = topic if topic is not None else pd.Series([None] * n, index=d.index, dtype=object)
    co_san = int(topic.notna().sum())
    so_pl = so_bo_qua = 0
    if co_san < n and "content" in d.columns and "event_id" in d.columns:
        topic_fn = topic_fn or _default_topic_fn
        cache = cache if cache is not None else {}
        missing = d[topic.isna()]
        sizes = missing.groupby("event_id", sort=False).size().sort_values(ascending=False, kind="stable")
        events = list(sizes.index)
        lim = int(params.get("toi_da_su_kien_phan_loai", 3000))
        todo, so_bo_qua = events[:lim], max(0, len(events) - lim)
        k = int(params.get("so_dong_mau_noi_dung_su_kien", 5))
        min_conf = float(params.get("do_tin_cay_toi_thieu_chu_de", 0.30))
        content = _clean_str(missing["content"])
        ev_rows = missing.groupby("event_id", sort=False).indices
        samples: dict = {}
        for ev in todo:
            seen, texts = set(), []
            for i in ev_rows[ev]:
                t = content.iat[i]
                if t is None:
                    continue
                t = t[:500]
                if t in seen:
                    continue
                seen.add(t)
                texts.append(t)
                if len(texts) >= k:
                    break
            if texts:
                samples[ev] = texts
        ev_topic: dict = {}
        todo_ev = [ev for ev in todo if ev in samples]
        step = max(1, len(todo_ev) // 50)
        for j, ev in enumerate(todo_ev):
            texts = samples[ev]
            key = _sample_hash(texts)
            if key not in cache:
                res = topic_fn(texts) or []
                votes = Counter(r.get("chu_de") for r in res if r.get("chu_de"))
                if not votes:
                    cache[key] = (None, None)
                else:
                    top_n = max(votes.values())
                    tied = {t for t, c in votes.items() if c == top_n}
                    best = max((r for r in res if r.get("chu_de") in tied),
                               key=lambda r: r.get("do_tin_cay") or 0)["chu_de"]
                    confs = [r.get("do_tin_cay") for r in res if r.get("do_tin_cay") is not None]
                    mean_conf = sum(confs) / len(confs) if confs else None
                    if mean_conf is not None and mean_conf < min_conf:
                        best = KHAC
                    cache[key] = (best, mean_conf)
            ev_topic[ev] = cache[key][0]
            so_pl += 1
            if on_progress and (j % step == 0 or j == len(todo_ev) - 1):
                on_progress((j + 1) / len(todo_ev), f"Phân loại chủ đề {j + 1} / {len(todo_ev)} sự kiện")
        if ev_topic:
            fill = d["event_id"].map(ev_topic)
            topic = topic.where(topic.notna(), fill.where(fill.notna(), None))
    topic = topic.astype(object).where(pd.Series(topic).notna(), None)
    counts = pd.Series(topic).dropna().value_counts()
    top_n = int(params.get("so_chu_de_toi_da", 12))
    if len(counts) > top_n:
        keep = set(counts.index[:top_n])
        topic = topic.map(lambda t: t if t is None or t in keep else KHAC)
        counts = pd.Series(topic).dropna().value_counts()
    d["chu_de_dong"] = topic.values
    co_chu_de = int(pd.Series(topic).notna().sum())
    if co_chu_de == 0:
        nguon = "khong_xac_dinh"
    elif so_pl and co_san:
        nguon = "hon_hop"
    elif so_pl:
        nguon = "phan_loai_su_kien"
    else:
        nguon = "cot_san_co"
    meta = {"nguon_chu_de": nguon,
            "ty_le_xac_dinh": round(co_chu_de / n, 4) if n else 0.0,
            "danh_sach_chu_de": [{"ten": str(t), "n": int(c)} for t, c in counts.items()],
            "so_chu_de": int(len(counts)),
            "so_su_kien_phan_loai": so_pl, "so_su_kien_bo_qua": so_bo_qua,
            "so_phe": so_phe}
    return d, meta
