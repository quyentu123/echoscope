"""
topic_benchmark.py
===================
Chạy thử nhiều mô hình phân loại chủ đề trên cùng 1 bộ dữ liệu có nhãn rồi
Chọn mô hình tốt nhất (macro-F1 cao nhất) để app dùng.

Dữ liệu có nhãn (9 chủ đề của app):
  - data/ml_topic_corpus.jsonl (kho song ngữ đã cân bằng)
  - scripts/seed_data/raw/* nếu có: AG News, BBC News, News Category Dataset,
    vanhai123 Vietnamese news (cùng ánh xạ nhãn với import_topic_seed_data.py)

Ứng viên:
  - Học có giám sát (scikit-learn): TF-IDF từ/ký tự + Logistic Regression,
    Linear SVM, Complement NB.
  - Zero-shot NLI (nếu máy có torch/transformers và tải được model):
    facebook/bart-large-mnli, MoritzLaurer/mDeBERTa-v3-base-mnli-xnli — chậm nên
    chỉ chấm trên một tập con nhỏ.

Kết quả lưu ở data/topic_model_choice.json, model tốt nhất (nếu là model học có
giám sát) lưu ở data/ml_models/topic_best.joblib.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime
from typing import Callable, Optional

import numpy as np
import pandas as pd

_CORE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(os.path.dirname(_CORE_DIR))
DATA_DIR = os.path.join(_PROJECT_DIR, "data")
MODEL_DIR = os.path.join(DATA_DIR, "ml_models")
CHOICE_PATH = os.path.join(DATA_DIR, "topic_model_choice.json")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "topic_best.joblib")
CORPUS_PATH = os.path.join(DATA_DIR, "ml_topic_corpus.jsonl")
EXTRA_CORPUS_PATH = os.path.join(DATA_DIR, "ml_topic_corpus_bo_sung.jsonl")
MAX_EXTRA_PER_CLASS = 4000
RAW_DIR = os.path.join(_PROJECT_DIR, "scripts", "seed_data", "raw")

DEFAULT_MODEL = "tfidf_wordchar_svm"
ON_SAVED = None
MAX_PER_CLASS = 3000
MAX_TEXT_CHARS = 500

VANHAI_MAP = {"giáo dục": "Giáo dục", "công nghệ": "Khoa học - Công nghệ", "chính trị": "Chính trị - Xã hội",
              "thể thao": "Thể thao", "giải trí": "Giải trí"}
AGNEWS_MAP = {1: "Chính trị - Xã hội", 2: "Thể thao", 3: "Kinh tế", 4: "Khoa học - Công nghệ"}
BBC_MAP = {"business": "Kinh tế", "entertainment": "Giải trí", "politics": "Chính trị - Xã hội",
           "sport": "Thể thao", "tech": "Khoa học - Công nghệ"}
NEWSCAT_MAP = {"POLITICS": "Chính trị - Xã hội", "WORLD NEWS": "Chính trị - Xã hội", "CRIME": "Pháp luật - An ninh",
               "ENVIRONMENT": "Môi trường - Thiên tai", "GREEN": "Môi trường - Thiên tai", "EDUCATION": "Giáo dục",
               "COLLEGE": "Giáo dục", "SCIENCE": "Khoa học - Công nghệ", "TECH": "Khoa học - Công nghệ",
               "BUSINESS": "Kinh tế", "MONEY": "Kinh tế", "SPORTS": "Thể thao", "ENTERTAINMENT": "Giải trí",
               "WELLNESS": "Sức khoẻ - Y tế", "HEALTHY LIVING": "Sức khoẻ - Y tế"}


def _cut(s) -> str:
    s = "" if s is None or (isinstance(s, float) and np.isnan(s)) else str(s)
    return s.strip()[:MAX_TEXT_CHARS]


def load_labeled_pool(seed: int = 42) -> pd.DataFrame:
    rows = []
    if os.path.exists(CORPUS_PATH):
        with open(CORPUS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    rows.append({"text": _cut(r["text"]), "label": r["label"], "lang": r.get("lang", "en")})
                except Exception:
                    continue
    p = os.path.join(RAW_DIR, "vanhai123_vietnamese_news.csv")
    if os.path.exists(p):
        d = pd.read_csv(p)
        for t, l in zip(d["content"], d["label"]):
            lab = VANHAI_MAP.get(str(l).strip().lower())
            if lab:
                rows.append({"text": _cut(t), "label": lab, "lang": "vi"})
    p = os.path.join(RAW_DIR, "ag_news_train.csv")
    if os.path.exists(p):
        d = pd.read_csv(p)
        if "class_idx" not in d.columns:
            d = pd.read_csv(p, header=None, names=["class_idx", "title", "description"])
        for c, t, de in zip(d["class_idx"], d["title"], d["description"]):
            try:
                lab = AGNEWS_MAP.get(int(c))
            except (TypeError, ValueError):
                continue
            if lab:
                rows.append({"text": _cut(f"{t}. {de}"), "label": lab, "lang": "en"})
    p = os.path.join(RAW_DIR, "bbc_news.csv")
    if os.path.exists(p):
        d = pd.read_csv(p)
        for t, c in zip(d["text"], d["category"]):
            lab = BBC_MAP.get(str(c).strip().lower())
            if lab:
                rows.append({"text": _cut(t), "label": lab, "lang": "en"})
    p = os.path.join(RAW_DIR, "news_category_dataset.json")
    if os.path.exists(p):
        d = pd.read_json(p, lines=True)
        for h, s, c in zip(d["headline"], d.get("short_description", pd.Series([""] * len(d))), d["category"]):
            lab = NEWSCAT_MAP.get(str(c).strip().upper())
            if lab:
                rows.append({"text": _cut(f"{h}. {s}"), "label": lab, "lang": "en"})
    df = pd.DataFrame(rows)
    extra = _load_extra_corpus()
    if df.empty and extra.empty:
        return df
    parts = []
    if not df.empty:
        df = df[df["text"].str.len() > 10].drop_duplicates("text")
        for _, g in df.groupby("label"):
            vi, en = g[g["lang"] == "vi"], g[g["lang"] != "vi"]
            en = en.sample(min(len(en), max(0, MAX_PER_CLASS - len(vi))), random_state=seed)
            parts.append(pd.concat([vi, en]))
    if not extra.empty:
        for _, g in extra.groupby("label"):
            parts.append(g.sample(min(len(g), MAX_EXTRA_PER_CLASS), random_state=seed))
    out = pd.concat(parts)
    from . import topic_text as tt
    out = out.assign(text=out["text"].map(tt.chuan_hoa)).drop_duplicates("text")
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)


def _load_extra_corpus() -> pd.DataFrame:
    rows = []
    if os.path.exists(EXTRA_CORPUS_PATH):
        with open(EXTRA_CORPUS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    rows.append({"text": _cut(r["text"]), "label": r["label"], "lang": r.get("lang", "en")})
                except Exception:
                    continue
    df = pd.DataFrame(rows, columns=["text", "label", "lang"])
    return df[df["text"].str.len() > 10] if len(df) else df


def pool_signature() -> str:
    """Dấu vân tay của các file nguồn huấn luyện — đổi (vd vừa tạo kho bổ sung) thì model phải học lại."""
    parts = []
    for p in (CORPUS_PATH, EXTRA_CORPUS_PATH):
        try:
            st = os.stat(p)
            parts.append(f"{os.path.basename(p)}:{st.st_size}")
        except OSError:
            parts.append(f"{os.path.basename(p)}:-")
    return "|".join(parts)


def _word():
    from sklearn.feature_extraction.text import TfidfVectorizer
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=200_000)


def _char():
    from sklearn.feature_extraction.text import TfidfVectorizer
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2, max_features=300_000)


def _make(key: str, calibrated: bool = False):
    from sklearn.pipeline import make_pipeline, make_union
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    from sklearn.naive_bayes import ComplementNB
    from sklearn.calibration import CalibratedClassifierCV
    base = lambda: LinearSVC(C=0.3, class_weight="balanced")
    svm = lambda: CalibratedClassifierCV(base(), cv=3) if calibrated else base()
    if key == "tfidf_word_lr":
        return make_pipeline(_word(), LogisticRegression(max_iter=2000, C=5))
    if key == "tfidf_word_svm":
        return make_pipeline(_word(), svm())
    if key == "tfidf_wordchar_svm":
        return make_pipeline(make_union(_word(), _char()), svm())
    if key == "tfidf_word_cnb":
        return make_pipeline(_word(), ComplementNB(alpha=0.3))
    raise KeyError(key)


SUPERVISED = {
    "tfidf_word_lr": "TF-IDF từ + hồi quy logistic",
    "tfidf_word_svm": "TF-IDF từ + SVM tuyến tính",
    "tfidf_wordchar_svm": "TF-IDF từ + ký tự + SVM tuyến tính",
    "tfidf_word_cnb": "TF-IDF từ + Bayes ngây thơ bù",
}
ZERO_SHOT = {
    "zs_bart": "Suy luận không cần mẫu (NLI): facebook/bart-large-mnli (tiếng Anh) + mDeBERTa (tiếng Việt)",
    "zs_mdeberta": "Suy luận không cần mẫu (NLI): MoritzLaurer/mDeBERTa-v3-base-mnli-xnli (đa ngôn ngữ)",
}


def model_name(key: str) -> str:
    return SUPERVISED.get(key) or ZERO_SHOT.get(key) or key


def run_benchmark(include_zero_shot: bool = True, zs_per_class: int = 12,
                  on_step: Optional[Callable[[int, str], None]] = None, seed: int = 42) -> dict:
    """on_step(i, ten_buoc): báo tiến độ. Trả dict kết quả + lựa chọn."""
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import f1_score, accuracy_score
    import joblib

    step = lambda i, s: on_step and on_step(i, s)
    step(0, "Chuẩn bị dữ liệu có nhãn")
    pool = load_labeled_pool(seed)
    if pool.empty or pool["label"].nunique() < 3:
        raise ValueError("Không có đủ dữ liệu có nhãn chủ đề (cần data/ml_topic_corpus.jsonl hoặc scripts/seed_data/raw).")
    tr, te = train_test_split(pool, test_size=0.2, stratify=pool["label"], random_state=seed)
    zs_sub = te.sample(frac=1, random_state=seed).groupby("label").head(zs_per_class)
    results = []
    i = 1
    for key, name in SUPERVISED.items():
        step(i, name)
        i += 1
        m = _make(key)
        t = time.time()
        m.fit(tr["text"], tr["label"])
        fit_s = time.time() - t
        t = time.time()
        pred = m.predict(te["text"])
        ms = (time.time() - t) / max(1, len(te)) * 1000
        vi = (te["lang"] == "vi").values
        sub_pred = m.predict(zs_sub["text"])
        results.append({
            "key": key, "mo_hinh": name, "loai": "hoc_co_giam_sat",
            "macro_f1": round(f1_score(te["label"], pred, average="macro") * 100, 2),
            "accuracy": round(accuracy_score(te["label"], pred) * 100, 2),
            "f1_tieng_viet": round(f1_score(te["label"][vi], pred[vi], average="macro") * 100, 2) if vi.any() else None,
            "f1_tap_con": round(f1_score(zs_sub["label"], sub_pred, average="macro") * 100, 2),
            "giay_huan_luyen": round(fit_s, 1), "ms_moi_cau": round(ms, 3), "so_mau_test": int(len(te)),
        })
    if include_zero_shot:
        from . import topic_classifier as tc
        for key, name in ZERO_SHOT.items():
            step(i, name)
            i += 1
            texts = zs_sub["text"].tolist()
            langs = zs_sub["lang"].tolist()
            try:
                t = time.time()
                preds = tc.classify_topics_zero_shot(texts, langs, force_multilingual=(key == "zs_mdeberta"),
                                                     confidence_threshold=0.0)
                ms = (time.time() - t) / max(1, len(texts)) * 1000
                p = [x["chu_de"] for x in preds]
                results.append({
                    "key": key, "mo_hinh": name, "loai": "zero_shot",
                    "macro_f1": None, "accuracy": round(accuracy_score(zs_sub["label"], p) * 100, 2),
                    "f1_tieng_viet": None, "f1_tap_con": round(f1_score(zs_sub["label"], p, average="macro") * 100, 2),
                    "giay_huan_luyen": 0, "ms_moi_cau": round(ms, 1), "so_mau_test": int(len(texts)),
                })
            except Exception as e:
                results.append({"key": key, "mo_hinh": name, "loai": "zero_shot", "loi": str(e)[:300]})
    else:
        i += len(ZERO_SHOT)

    sup = [r for r in results if r["loai"] == "hoc_co_giam_sat"]
    best = max(sup, key=lambda r: (r["macro_f1"], -r["ms_moi_cau"]))
    zs_ok = [r for r in results if r["loai"] == "zero_shot" and r.get("f1_tap_con") is not None]
    ly_do = f"F1 trung bình các lớp cao nhất trên {best['so_mau_test']:,} câu kiểm tra ({best['macro_f1']}%).".replace(",", ".")
    if zs_ok:
        zbest = max(zs_ok, key=lambda r: r["f1_tap_con"])
        if zbest["f1_tap_con"] > best["f1_tap_con"] + 3:
            best = zbest
            ly_do = f"Mô hình không cần mẫu cao hơn rõ rệt trên tập con chung ({zbest['f1_tap_con']}%)."
    step(i, "Huấn luyện lại mô hình tốt nhất trên toàn bộ dữ liệu & lưu")
    if best["loai"] == "hoc_co_giam_sat":
        final = _make(best["key"], calibrated=best["key"] != "tfidf_word_lr" and best["key"] != "tfidf_word_cnb")
        final.fit(pool["text"], pool["label"])
        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(final, BEST_MODEL_PATH)
        _write_model_sig(pool_signature(), best["key"], len(pool))
        _clear_cache()
        if ON_SAVED is not None:
            threading.Thread(target=ON_SAVED, daemon=True).start()
    choice = {
        "key": best["key"], "ten": best["mo_hinh"], "ly_do": ly_do,
        "chay_luc": datetime.now().isoformat(timespec="seconds"),
        "so_mau": int(len(pool)), "so_mau_train": int(len(tr)), "so_mau_test": int(len(te)),
        "phan_bo_nhan": {k: int(v) for k, v in pool["label"].value_counts().items()},
        "ket_qua": results,
    }
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(CHOICE_PATH, "w", encoding="utf-8") as f:
        json.dump(choice, f, ensure_ascii=False, indent=2)
    return choice


def load_choice() -> dict:
    try:
        with open(CHOICE_PATH, "r", encoding="utf-8") as f:
            ch = json.load(f)
        if ch.get("key") in SUPERVISED or ch.get("key") in ZERO_SHOT:
            ch["ten"] = model_name(ch["key"])
        for r in ch.get("ket_qua") or []:
            if r.get("key") in SUPERVISED or r.get("key") in ZERO_SHOT:
                r["mo_hinh"] = model_name(r["key"])
        if isinstance(ch.get("ly_do"), str):
            ch["ly_do"] = ch["ly_do"].replace("Macro-F1 cao nhất", "F1 trung bình các lớp cao nhất").replace("Zero-shot cao hơn", "Mô hình không cần mẫu cao hơn")
        return ch
    except (OSError, json.JSONDecodeError):
        return {"key": DEFAULT_MODEL, "ten": model_name(DEFAULT_MODEL), "mac_dinh": True}


_model_cache: dict = {}


def _clear_cache():
    _model_cache.clear()


def get_supervised_model():
    """Model học có giám sát đang dùng; chưa có thì tự huấn luyện nhanh trên
    kho có nhãn (lần đầu ~10–60 giây) và lưu lại."""
    if "model" in _model_cache:
        return _model_cache["model"]
    import joblib
    sig = pool_signature()
    if os.path.exists(BEST_MODEL_PATH) and (_read_model_sig() == sig or _read_meta().get("seed_sha")
                                            or (_read_model_sig() is None and not os.path.exists(EXTRA_CORPUS_PATH))):
        try:
            _model_cache["model"] = joblib.load(BEST_MODEL_PATH)
            return _model_cache["model"]
        except Exception:
            pass
    pool = load_labeled_pool()
    if pool.empty:
        raise ValueError("Chưa có dữ liệu để huấn luyện mô hình chủ đề.")
    key = load_choice().get("key", DEFAULT_MODEL)
    if key not in SUPERVISED:
        key = DEFAULT_MODEL
    m = _make(key, calibrated=key in ("tfidf_word_svm", "tfidf_wordchar_svm"))
    m.fit(pool["text"], pool["label"])
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(m, BEST_MODEL_PATH)
    _write_model_sig(sig, key, len(pool))
    _model_cache["model"] = m
    return m


MODEL_SIG_PATH = os.path.join(MODEL_DIR, "topic_best.meta.json")


def _read_meta() -> dict:
    try:
        with open(MODEL_SIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f) or {}
    except (OSError, json.JSONDecodeError):
        return {}


def _read_model_sig():
    try:
        with open(MODEL_SIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f).get("pool_sig")
    except (OSError, json.JSONDecodeError):
        return None


def _write_model_sig(sig: str, key: str, n: int) -> None:
    try:
        os.makedirs(MODEL_DIR, exist_ok=True)
        with open(MODEL_SIG_PATH, "w", encoding="utf-8") as f:
            json.dump({"pool_sig": sig, "model": key, "so_mau": int(n),
                       "luc": datetime.now().isoformat(timespec="seconds")}, f, ensure_ascii=False, indent=2)
    except OSError:
        pass
