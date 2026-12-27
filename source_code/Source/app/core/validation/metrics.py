"""
Chỉ số đánh giá và thống kê.

Kiểm định hai phía với α = 0.05, hiệu chỉnh BH khi so sánh nhiều lần, khoảng tin cậy bootstrap 95%.
Giá trị không tính được trả None, không trả 0.
"""

from __future__ import annotations

import math

import numpy as np


def prf(pred: set, truth: set) -> dict:
    """Precision/Recall/F1 mức nút. Không có dự đoán và không có đáp án → P = R = F1 = 1."""
    pred, truth = set(pred), set(truth)
    tp = len(pred & truth)
    fp = len(pred - truth)
    fn = len(truth - pred)
    if not pred and not truth:
        return {"tp": 0, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0, "f1": 1.0}
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f}


def jaccard(a: set, b: set) -> float | None:
    a, b = set(a), set(b)
    if not a and not b:
        return None
    return len(a & b) / len(a | b)


def match_chambers(pred: dict, truth: dict, nguong: float = 0.5) -> dict:
    """Khớp buồng dự đoán ↔ buồng thật theo Jaccard ≥ nguong (tham lam theo Jaccard lớn nhất)."""
    pairs = []
    for i, ps in pred.items():
        for j, ts in truth.items():
            jac = jaccard(ps, ts) or 0.0
            if jac >= nguong:
                pairs.append((jac, i, j))
    pairs.sort(reverse=True)
    used_p, used_t, matched = set(), set(), []
    for jac, i, j in pairs:
        if i in used_p or j in used_t:
            continue
        used_p.add(i)
        used_t.add(j)
        matched.append((i, j, jac))
    n_p, n_t, m = len(pred), len(truth), len(matched)
    if not n_p and not n_t:
        p = r = f = 1.0
    else:
        p = m / n_p if n_p else 0.0
        r = m / n_t if n_t else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"so_du_doan": n_p, "so_that": n_t, "so_khop": m, "precision": p, "recall": r, "f1": f,
            "cap": matched}


def ari(labels_a: dict, labels_b: dict) -> float | None:
    from sklearn.metrics import adjusted_rand_score
    keys = sorted(set(labels_a) & set(labels_b), key=str)
    if len(keys) < 2:
        return None
    return float(adjusted_rand_score([str(labels_a[k]) for k in keys], [str(labels_b[k]) for k in keys]))


def spearman(x, y) -> float | None:
    from scipy.stats import spearmanr
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None and a == a and b == b]
    if len(pairs) < 3:
        return None
    xs, ys = zip(*pairs)
    if len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    r = spearmanr(xs, ys).statistic
    return None if r != r else float(r)


def mann_whitney(a, b) -> dict:
    from scipy.stats import mannwhitneyu
    a = [float(x) for x in a if x is not None and x == x]
    b = [float(x) for x in b if x is not None and x == x]
    if len(a) < 2 or len(b) < 2:
        return {"u": None, "p": None, "n_a": len(a), "n_b": len(b)}
    res = mannwhitneyu(a, b, alternative="two-sided")
    return {"u": float(res.statistic), "p": float(res.pvalue), "n_a": len(a), "n_b": len(b)}


def cliffs_delta(a, b) -> float | None:
    a = [float(x) for x in a if x is not None and x == x]
    b = [float(x) for x in b if x is not None and x == x]
    if not a or not b:
        return None
    A = np.asarray(a)[:, None]
    B = np.asarray(b)[None, :]
    return float(((A > B).sum() - (A < B).sum()) / (len(a) * len(b)))


def auc(pos, neg) -> float | None:
    """AUC = P(điểm dương > điểm âm) (hoà tính 1/2)."""
    d = cliffs_delta(pos, neg)
    return None if d is None else (d + 1) / 2


def bh(pvals: list) -> list:
    """Hiệu chỉnh Benjamini–Hochberg; None giữ None."""
    idx = [i for i, p in enumerate(pvals) if p is not None]
    m = len(idx)
    out = [None] * len(pvals)
    if not m:
        return out
    order = sorted(idx, key=lambda i: pvals[i])
    prev = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        prev = min(prev, pvals[i] * m / rank)
        out[i] = min(1.0, prev)
    return out


def bootstrap_ci(values, n: int = 1000, seed: int = 42, stat=np.mean) -> tuple:
    vals = np.asarray([v for v in values if v is not None and v == v], dtype=float)
    if len(vals) == 0:
        return (None, None)
    if len(vals) == 1:
        return (float(vals[0]), float(vals[0]))
    rng = np.random.default_rng(seed)
    boots = [stat(rng.choice(vals, size=len(vals), replace=True)) for _ in range(n)]
    return (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


def empirical_p(real: float, null_vals: list, greater: bool = True) -> float | None:
    vals = [v for v in null_vals if v is not None]
    if not vals or real is None:
        return None
    k = sum(1 for v in vals if (v >= real if greater else v <= real))
    return (k + 1) / (len(vals) + 1)


def safe_mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(xs)) if xs else None
