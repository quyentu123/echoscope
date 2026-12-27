"""
term_miner.py
==============
Đề xuất thuật ngữ mới cho từ điển từ văn bản của dataset đang nạp: cụm 1–3 từ
có tổng TF-IDF cao, xuất hiện ≥ 5 lần và chưa có trong từ điển (glossary.py).
Chỉ đề xuất — không tự thêm khi người dùng chưa duyệt.
"""

from __future__ import annotations

import re

from . import glossary as glos

MIN_COUNT = 5
_VI_STOP = {
    "và", "của", "là", "có", "cho", "các", "những", "được", "trong", "với", "này", "đã", "không", "một", "người",
    "khi", "thì", "để", "từ", "về", "như", "theo", "tại", "đến", "ra", "vào", "lại", "cũng", "nhưng", "nên", "sẽ",
    "đang", "rằng", "bị", "do", "vì", "nếu", "hay", "hoặc", "còn", "mà", "đó", "nhiều", "rất", "năm", "ngày",
}
_EN_EXTRA = {"says", "said", "say", "new", "just", "like", "get", "got", "one", "would", "could", "people", "know", "think",
             "want", "make", "time", "year", "years", "today", "news", "report", "reports", "watch", "breaking", "via", "video"}
_URLISH = re.compile(r"https?|www|\.com|@|^rt$|anonymous|^amp$")


def _clean(text: str) -> str:
    text = re.sub(r"https?://\S+|@\w+|#", " ", str(text))
    return re.sub(r"\s+", " ", text).strip()


def suggest_terms(texts: list[str], top: int = 30) -> list[dict]:
    """Trả [{cum_tu, so_lan, diem}] sắp theo điểm TF-IDF giảm dần."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
    docs = [_clean(t) for t in texts if isinstance(t, str) and t.strip()]
    if len(docs) < MIN_COUNT:
        return []
    stop = list(ENGLISH_STOP_WORDS | _VI_STOP | _EN_EXTRA)
    token = r"(?u)\b[^\W\d_][\w\-]{2,}\b"
    cv = CountVectorizer(ngram_range=(1, 3), stop_words=stop, token_pattern=token, min_df=2, max_features=60_000, lowercase=True)
    try:
        counts = cv.fit_transform(docs)
    except ValueError:
        return []
    totals = counts.sum(axis=0).A1
    vocab = cv.get_feature_names_out()
    keep = [i for i, n in enumerate(totals) if n >= MIN_COUNT]
    if not keep:
        return []
    terms = [vocab[i] for i in keep]
    tv = TfidfVectorizer(ngram_range=(1, 3), vocabulary=terms, stop_words=stop, token_pattern=token, lowercase=True)
    scores = tv.fit_transform(docs).sum(axis=0).A1
    ignored = glos.ignored_terms()
    count = dict(zip(terms, [int(totals[i]) for i in keep]))
    cands = [(t, count[t], sc) for t, sc in zip(terms, scores)
             if not _URLISH.search(t) and t not in ignored and not glos.is_known(t)]
    longer = [(t, n) for t, n, _ in cands if " " in t]
    def subsumed(t, n):
        return any(t != lt and f" {t} " in f" {lt} " and ln >= 0.6 * n for lt, ln in longer)
    out = []
    for term, n, sc in sorted(cands, key=lambda x: -x[2]):
        if subsumed(term, n):
            continue
        out.append({"cum_tu": term, "so_lan": n, "diem": round(float(sc), 3)})
        if len(out) >= top:
            break
    return out
