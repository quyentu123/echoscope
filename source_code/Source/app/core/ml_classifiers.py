"""
ml_classifiers.py
=================
Mô hình phụ trợ phân loại tin giả: TF-IDF ký tự + hồi quy logistic, bổ sung cho PhoBERT/RoBERTa ở fake_news_ai.py.

Mô hình học lại trong vài giây trên CPU và luôn đo được độ chính xác trên tập giữ lại. Kho mẫu, chia tập và quản lý
phiên bản dùng learning_store. Kho chỉ nhận nhãn thật, không học từ dự đoán của mô hình khác.
"""

from __future__ import annotations

import json
import os
from typing import Optional

from .learning_store import LearnedModel

_CORE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(os.path.dirname(_CORE_DIR))
DATA_DIR = os.path.join(_PROJECT_DIR, "data")
LEGACY_CORPUS_PATH = os.path.join(DATA_DIR, "ml_fakenews_corpus.jsonl")

MIN_SAMPLES_TO_TRAIN = 30
RETRAIN_EVERY_N_NEW = 20

FAKENEWS = LearnedModel(
    "fakenews", min_samples=MIN_SAMPLES_TO_TRAIN, retrain_every=RETRAIN_EVERY_N_NEW, max_corpus=100000,
    ten="Phân loại tin giả (phụ trợ)",
    cach_hoc="TF-IDF ký tự 2–5 + từ 1–2, hồi quy logistic; học lại từ đầu mỗi khi có thêm 20 nhãn thật "
             "(kiểm chứng / nhãn gốc của bộ dữ liệu, kèm các bộ dữ liệu tham khảo có trên máy). Đo trên 20% mẫu giữ lại của mỗi bộ.",
    split_mode="trong_dataset", fair_compare=True,
)


def _migrate_legacy_corpus() -> None:
    """Chuyển kho mẫu data/ml_fakenews_corpus.jsonl sang kho của learning_store, chỉ chạy một lần."""
    st = FAKENEWS._state()
    if st.get("da_chuyen_kho_cu") or not os.path.exists(LEGACY_CORPUS_PATH):
        return
    rows = []
    with open(LEGACY_CORPUS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("text") and r.get("label") in ("fake", "real"):
                rows.append({"x": r["text"], "y": r["label"], "dataset_id": "kho_cu"})
    FAKENEWS.add_samples(rows, "kho_cu")
    st = FAKENEWS._state()
    st["da_chuyen_kho_cu"] = True
    FAKENEWS._write_json(FAKENEWS.state_path, st)


try:
    _migrate_legacy_corpus()
except Exception:
    import traceback
    traceback.print_exc()


def _train(rows: list[dict]):
    labels = [r["y"] for r in rows]
    if len(set(labels)) < 2:
        return None
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.pipeline import make_union
    min_df = 2 if len(rows) >= 2000 else 1
    model = make_pipeline(
        make_union(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=300000, min_df=min_df, sublinear_tf=True),
            TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=200000, min_df=min_df, sublinear_tf=True,
                            token_pattern=r"(?u)\b\w+\b"),
        ),
        LogisticRegression(max_iter=3000, C=10, solver="liblinear"),
    )
    model.fit([r["x"] for r in rows], labels)
    return model


def _eval(model, rows: list[dict]) -> float:
    if not rows:
        return 0.0
    pred = model.predict([r["x"] for r in rows])
    return float(sum(p == r["y"] for p, r in zip(pred, rows)) / len(rows))


def record_fake_news_examples(texts: list[str], labels: list[str], langs: list[str],
                              dataset_id: str | None = None) -> int:
    """Ghi ví dụ (text, nhãn thật fake/real). Không bao giờ truyền phán đoán của AI vào đây."""
    rows = [{"x": t.strip(), "y": label, "dataset_id": dataset_id or f"khong_ro_{lang}"}
            for t, label, lang in zip(texts, labels, langs)
            if isinstance(t, str) and t.strip() and label in ("fake", "real")]
    return FAKENEWS.add_samples(rows, "dataset")


FNN_CACHE_DIR = os.path.join(DATA_DIR, "fakenewsnet_cache")
EXTERNAL_KEEP = ("ViFN", "ReINTEL", "VFND")


def _norm(t) -> str:
    import re
    return re.sub(r"\s+", " ", str(t)).strip()


def reference_rows() -> list[dict]:
    """Các mẫu có nhãn từ bộ dữ liệu tham khảo đang có trên máy; bộ nào thiếu tệp thì bỏ qua."""
    import pandas as pd
    rows = []
    for name in ("politifact_fake", "politifact_real", "gossipcop_fake", "gossipcop_real"):
        f = os.path.join(FNN_CACHE_DIR, name + ".csv")
        if os.path.exists(f):
            src, lab = name.split("_")
            for t in pd.read_csv(f, usecols=["title"])["title"].dropna():
                rows.append({"x": _norm(t), "y": lab, "dataset_id": "tham_khao:FakeNewsNet " + src})
    try:
        from . import fake_news_ai as fnai
        for fn in fnai.COVID_DATASET_FILENAMES:
            f = os.path.join(fnai.COVID_LOCAL_DATASET_DIR, fn)
            if os.path.exists(f):
                df = pd.read_csv(f)
                rows += [{"x": _norm(t), "y": l, "dataset_id": "tham_khao:CONSTRAINT"}
                         for t, l in zip(df["tweet"], df["label"]) if l in ("fake", "real") and isinstance(t, str)]
    except Exception:
        pass
    try:
        from . import external_corpus as ec
        for b in ec.load_corpus():
            if str(b.get("nguon", "")).startswith(EXTERNAL_KEEP) and b.get("label") in ("fake", "real"):
                rows.append({"x": _norm((b.get("title") or "") + ". " + (b.get("summary") or "")), "y": b["label"],
                             "dataset_id": "tham_khao:" + b["nguon"]})
    except Exception:
        pass
    return [r for r in rows if len(r["x"]) >= 5]


def import_reference_corpora() -> int:
    """Nạp các bộ tham khảo vào kho mẫu (trùng văn bản thì bỏ qua). Trả số mẫu mới."""
    return FAKENEWS.add_samples(reference_rows(), "tham_khao")


def maybe_retrain_fake_news_classifier(force: bool = False, background: bool = False) -> Optional[dict]:
    if background:
        import threading

        def run():
            try:
                FAKENEWS.maybe_retrain(_train, _eval, force)
                retrain_stack()
            except Exception:
                import traceback
                traceback.print_exc()

        threading.Thread(target=run, daemon=True).start()
        return None
    return FAKENEWS.maybe_retrain(_train, _eval, force)


STACK_MIN_SAMPLES = 200
STACK_RETRAIN_EVERY = 50

STACK = LearnedModel(
    "fakenews_ket_hop", min_samples=STACK_MIN_SAMPLES, retrain_every=STACK_RETRAIN_EVERY,
    ten="Kết hợp PhoBERT/RoBERTa + TF-IDF (tin giả)",
    cach_hoc="Hồi quy logistic nhỏ học trọng số trộn giữa xác suất 'giả' của PhoBERT/RoBERTa (giữ nguyên, không tinh chỉnh) "
             "và của mô hình TF-IDF phụ trợ, trên kho nhãn thật. Chỉ bật khi kho ≥200 mẫu và độ chính xác kết hợp cao hơn "
             "từng mô hình riêng trên cùng tập giữ lại.",
    corpus_from=FAKENEWS,
)
_TR_CACHE_PATH = os.path.join(STACK.dir, "transformer_probs.json")


def _hash(t: str) -> str:
    import hashlib
    return hashlib.md5(t.encode("utf-8")).hexdigest()


def transformer_fake_probs(texts: list[str]) -> list[float]:
    """Xác suất 'fake' của PhoBERT (vi) / RoBERTa (en); cache theo mã băm văn bản."""
    try:
        with open(_TR_CACHE_PATH, "r", encoding="utf-8") as f:
            cache = json.load(f)
    except (OSError, ValueError):
        cache = {}
    missing = list(dict.fromkeys(t for t in texts if _hash(t) not in cache))
    if missing:
        from . import topic_analyzer as ta
        langs = [ta.detect_language(t) for t in missing]
        du_doan, conf = ta.classify_texts_by_language(missing, langs, ket_hop=False)
        for t, d, c in zip(missing, du_doan, conf):
            if d is not None and c is not None:
                cache[_hash(t)] = float(c) if d == "fake" else 1.0 - float(c)
        os.makedirs(STACK.dir, exist_ok=True)
        with open(_TR_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(cache, f)
    return [cache.get(_hash(t), 0.5) for t in texts]


class StackedFakeNews:
    """predict(texts) -> 'fake'/'real' từ trọng số trộn đã học."""

    def __init__(self, tfidf, lr):
        self.tfidf, self.lr = tfidf, lr

    def _tfidf_fake(self, texts):
        classes = list(self.tfidf.classes_)
        return [float(p[classes.index("fake")]) for p in self.tfidf.predict_proba(texts)]

    def proba_from(self, p_transformer: list[float], texts: list[str]) -> list[float]:
        import numpy as np
        X = np.column_stack([p_transformer, self._tfidf_fake(texts)])
        return self.lr.predict_proba(X)[:, list(self.lr.classes_).index(1)].tolist()

    def predict(self, texts):
        return ["fake" if p >= 0.5 else "real" for p in self.proba_from(transformer_fake_probs(list(texts)), list(texts))]


def _acc(pred: list[str], rows: list[dict]) -> float:
    return float(sum(p == r["y"] for p, r in zip(pred, rows)) / len(rows)) if rows else 0.0


STACK_MAX_ROWS = 3000


def _stack_rows(rows: list[dict]) -> list[dict]:
    """Mẫu con cố định cho bộ kết hợp: ưu tiên mẫu đã có xác suất Transformer trong bộ nhớ đệm, phần còn lại chọn theo mã băm."""
    if len(rows) <= STACK_MAX_ROWS:
        return rows
    try:
        with open(_TR_CACHE_PATH, "r", encoding="utf-8") as f:
            cached = set(json.load(f))
    except (OSError, ValueError):
        cached = set()
    rows = sorted(rows, key=lambda r: (_hash(r["x"]) not in cached, _hash(r["x"])))
    return rows[:STACK_MAX_ROWS]


def retrain_stack(force: bool = False) -> Optional[dict]:
    """Học lại trọng số trộn. Bỏ qua khi kho < 200 mẫu hoặc chưa có thêm đủ mẫu mới."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from . import learning_store as ls
    if ls.CHI_NHAN:
        return None
    rows = _stack_rows(FAKENEWS.load_corpus())
    if len(rows) < STACK_MIN_SAMPLES or len({r["y"] for r in rows}) < 2:
        return None
    st = STACK._state()
    if not force and STACK.active_version() is not None and len(rows) - st.get("so_mau_lan_hoc_truoc", 0) < STACK_RETRAIN_EVERY:
        return None
    train, test, cach_chia = FAKENEWS.split(rows, mode="trong_dataset")
    tx_tr, y_tr = [r["x"] for r in train], [r["y"] for r in train]
    tx_te = [r["x"] for r in test]
    p_tr_train, p_tr_test = transformer_fake_probs(tx_tr), transformer_fake_probs(tx_te)
    base = _train(train)
    if base is None:
        return None
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = cross_val_predict(_train(train), tx_tr, y_tr, cv=folds, method="predict_proba")
    p_tf_train = oof[:, list(sorted(set(y_tr))).index("fake")]
    lr = LogisticRegression()
    lr.fit(np.column_stack([p_tr_train, p_tf_train]), [1 if y == "fake" else 0 for y in y_tr])
    cand = StackedFakeNews(base, lr)
    acc_stack = _acc(["fake" if p >= 0.5 else "real" for p in cand.proba_from(p_tr_test, tx_te)], test)
    acc_tr = _acc(["fake" if p >= 0.5 else "real" for p in p_tr_test], test)
    acc_tf = _acc(list(base.predict(tx_te)), test)
    old_score = None
    entry = STACK.commit(cand, acc_stack, old_score, len(rows), len(test), cach_chia,
                         extra={"diem_transformer": round(acc_tr, 4), "diem_tfidf": round(acc_tf, 4)})
    st = STACK._state()
    if not entry["bi_tu_choi"]:
        st["dang_bat"] = acc_stack > acc_tr and acc_stack > acc_tf
        st["so_sanh"] = {"diem_ket_hop": round(acc_stack, 4), "diem_transformer": round(acc_tr, 4),
                         "diem_tfidf": round(acc_tf, 4), "phien_ban": entry["phien_ban"],
                         "trong_so": [round(float(w), 3) for w in lr.coef_[0]]}
    st["so_mau_lan_hoc_truoc"] = len(rows)
    STACK._write_json(STACK.state_path, st)
    if not entry["bi_tu_choi"]:
        ls._notify(STACK)
    return entry


def stack_enabled() -> bool:
    st = STACK._state()
    return bool(st.get("dang_bat")) and (st.get("so_sanh") or {}).get("phien_ban") == STACK.active_version()


def stack_combine(texts: list[str], du_doan: list, do_tin_cay: list) -> tuple[list, list]:
    """Thay dự đoán PhoBERT/RoBERTa bằng dự đoán kết hợp (dùng lại xác suất Transformer vừa tính)."""
    model = STACK.load_active()
    if model is None:
        return du_doan, do_tin_cay
    p_tr = [(float(c) if d == "fake" else 1.0 - float(c)) if d is not None and c is not None else 0.5
            for d, c in zip(du_doan, do_tin_cay)]
    probs = model.proba_from(p_tr, texts)
    return (["fake" if p >= 0.5 else "real" for p in probs],
            [round(p if p >= 0.5 else 1 - p, 4) for p in probs])


def stack_status() -> dict:
    st = STACK._state()
    return {"dang_bat": stack_enabled(), "so_mau_kho": len(FAKENEWS.load_corpus()), "can_toi_thieu": STACK_MIN_SAMPLES,
            **(st.get("so_sanh") or {})}


def predict_fake_news_ml(texts: list[str]) -> Optional[list[str]]:
    if not texts:
        return None
    return FAKENEWS.predict(texts)


def predict_fake_news_proba(texts: list[str]) -> Optional[list[float]]:
    """Xác suất 'fake' của model phụ trợ (None nếu chưa có model)."""
    model = FAKENEWS.load_active()
    if model is None or not texts:
        return None
    classes = list(model.classes_)
    if "fake" not in classes:
        return None
    return [float(p[classes.index("fake")]) for p in model.predict_proba(texts)]


def get_status() -> dict:
    """Trạng thái mô hình cho trang Thông tin AI và trang Kiểm thử mô hình."""
    s = FAKENEWS.status()
    hist = [h for h in s["lich_su"] if "diem" in h and not h.get("bi_tu_choi")]
    last = hist[-1] if hist else None
    labels = {r["y"] for r in FAKENEWS.load_corpus()}
    return {"fakenews": {
        "ten": s["ten"],
        "da_huan_luyen": s["model_dang_dung"] is not None,
        "do_chinh_xac_gan_nhat": round(s["diem_moi_nhat"] * 100, 2) if s["diem_moi_nhat"] is not None else None,
        "so_mau_gan_nhat": last["so_mau"] if last else None,
        "so_lop_gan_nhat": len(labels) or None,
        "lan_huan_luyen_gan_nhat": s["lan_hoc_gan_nhat"],
        "so_mau_hien_co_trong_kho": s["so_mau"],
        "so_mau_con_thieu_de_huan_luyen": max(0, MIN_SAMPLES_TO_TRAIN - s["so_mau"]),
        "lich_su": [{"thoi_gian": h["thoi_gian"], "do_chinh_xac": round(h["diem"] * 100, 2), "so_mau": h["so_mau"]} for h in hist],
    }}
