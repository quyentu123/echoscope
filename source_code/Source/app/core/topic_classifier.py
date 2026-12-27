"""
topic_classifier.py
===================
Phân loại chủ đề bằng zero-shot NLI: với từng chủ đề, mô hình chấm mức ủng hộ câu "Đây là một bài viết về {chủ đề}" rồi
chọn chủ đề có xác suất cao nhất.

Hai mô hình, chỉ tải khi được gọi lần đầu:
  - facebook/bart-large-mnli                 tiếng Anh
  - MoritzLaurer/mDeBERTa-v3-base-mnli-xnli  đa ngôn ngữ, gồm tiếng Việt, hoặc khi force_multilingual=True

Lưu ý: zero-shot tốn tài nguyên hơn mô hình tuyến tính nên topic_analyzer chỉ gửi tối đa 40 dòng mẫu mỗi lần.
"""

from __future__ import annotations

import threading
from typing import Optional

from .fake_news_ai import ModelUnavailableError
from . import topic_analyzer as ta

EN_ZERO_SHOT_MODEL = "facebook/bart-large-mnli"
MULTILINGUAL_ZERO_SHOT_MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

DEFAULT_CANDIDATE_LABELS: list[str] = list(ta.CATEGORY_KEYWORDS.keys())

_HYPOTHESIS_TEMPLATE = {
    "vi": "Đây là một bài viết về {}.",
    "en": "This text is about {}.",
}

EN_LABEL_TRANSLATION: dict[str, str] = {
    "Chính trị - Xã hội": "Politics - Society",
    "Kinh tế": "Economy",
    "Giải trí": "Entertainment",
    "Sức khoẻ - Y tế": "Health",
    "Khoa học - Công nghệ": "Science - Technology",
    "Giáo dục": "Education",
    "Thể thao": "Sports",
    "Pháp luật - An ninh": "Law - Security",
    "Môi trường - Thiên tai": "Environment - Disaster",
}

_lock = threading.Lock()
_model_cache: dict = {"zero_shot_en": None, "zero_shot_multi": None}


def _get_zero_shot_en_pipeline():
    with _lock:
        if _model_cache["zero_shot_en"] is None:
            try:
                from transformers import pipeline
            except ImportError as e:
                raise ModelUnavailableError(
                    "Chưa cài torch/transformers. Chạy: pip install torch transformers"
                ) from e
            try:
                _model_cache["zero_shot_en"] = pipeline("zero-shot-classification", model=EN_ZERO_SHOT_MODEL)
            except Exception as e:
                raise ModelUnavailableError(f"Không tải được mô hình '{EN_ZERO_SHOT_MODEL}': {e}") from e
    return _model_cache["zero_shot_en"]


def _get_zero_shot_multi_pipeline():
    with _lock:
        if _model_cache["zero_shot_multi"] is None:
            try:
                from transformers import pipeline
            except ImportError as e:
                raise ModelUnavailableError(
                    "Chưa cài torch/transformers. Chạy: pip install torch transformers"
                ) from e
            try:
                _model_cache["zero_shot_multi"] = pipeline(
                    "zero-shot-classification", model=MULTILINGUAL_ZERO_SHOT_MODEL,
                )
            except Exception as e:
                raise ModelUnavailableError(f"Không tải được mô hình '{MULTILINGUAL_ZERO_SHOT_MODEL}': {e}") from e
    return _model_cache["zero_shot_multi"]


def classify_topics_zero_shot(
    texts: list[str],
    langs: Optional[list[str]] = None,
    candidate_labels: Optional[list[str]] = None,
    multi_label: bool = False,
    confidence_threshold: float = 0.35,
    batch_size: int = 8,
    force_multilingual: bool = False,
) -> list[dict]:
    """
    Phân loại chủ đề bằng zero-shot NLI. Trả về list cùng độ dài với `texts`,
    mỗi phần tử: {"chu_de": str, "do_tin_cay": float (0..1), "top3": [(label, score), ...]}.

    langs=None            -> tự phát hiện từng câu bằng topic_analyzer.detect_language().
    candidate_labels=None -> mặc định 9 chủ đề của app (DEFAULT_CANDIDATE_LABELS).
    multi_label=False     -> chọn đúng 1 chủ đề (các xác suất cộng lại ~1, kiểu softmax).
                 =True    -> 1 bài có thể "ủng hộ" nhiều chủ đề cùng lúc (mỗi xác suất
                             tính độc lập) — vẫn chọn chủ đề điểm cao nhất làm "chu_de".
    confidence_threshold  -> điểm cao nhất thấp HƠN ngưỡng này -> gán OTHER_TOPIC
                             ("Khác"), nghĩa là model "không chắc" bài thuộc chủ đề nào.
    force_multilingual    -> ép dùng model đa ngôn ngữ cho mọi câu (kể cả tiếng Anh) —
                             gọn hơn (1 model duy nhất) đổi lấy chậm hơn 1 chút so với
                             dùng riêng bart-large-mnli cho tiếng Anh.

    Raise ModelUnavailableError nếu (các) model cần dùng không tải được.
    """
    if not texts:
        return []
    if langs is None:
        langs = [ta.detect_language(t) for t in texts]
    if candidate_labels is None:
        candidate_labels = DEFAULT_CANDIDATE_LABELS

    results: list[Optional[dict]] = [None] * len(texts)

    groups: dict[str, list[int]] = {}
    for i, lang in enumerate(langs):
        key = "multi" if (force_multilingual or lang != "en") else "en"
        groups.setdefault(key, []).append(i)

    for key, idxs in groups.items():
        pipe = _get_zero_shot_en_pipeline() if key == "en" else _get_zero_shot_multi_pipeline()
        template = _HYPOTHESIS_TEMPLATE["en"] if key == "en" else _HYPOTHESIS_TEMPLATE["vi"]

        if key == "en":
            query_labels = [EN_LABEL_TRANSLATION.get(lbl, lbl) for lbl in candidate_labels]
            label_back_map = dict(zip(query_labels, candidate_labels))
        else:
            query_labels = candidate_labels
            label_back_map = {}

        batch_texts = [texts[i] for i in idxs]
        try:
            out = pipe(
                batch_texts,
                candidate_labels=query_labels,
                hypothesis_template=template,
                multi_label=multi_label,
                batch_size=batch_size,
            )
        except Exception as e:
            model_name = EN_ZERO_SHOT_MODEL if key == "en" else MULTILINGUAL_ZERO_SHOT_MODEL
            raise ModelUnavailableError(f"Lỗi khi chạy mô hình phân loại chủ đề '{model_name}': {e}") from e

        if isinstance(out, dict):
            out = [out]

        for i, o in zip(idxs, out):
            labels_out = [label_back_map.get(lbl, lbl) for lbl in o["labels"]]
            top_label = labels_out[0]
            top_score = float(o["scores"][0])
            top3 = [(lbl, round(float(sc), 4)) for lbl, sc in zip(labels_out[:3], o["scores"][:3])]
            chu_de = top_label if top_score >= confidence_threshold else ta.OTHER_TOPIC
            results[i] = {"chu_de": chu_de, "do_tin_cay": round(top_score, 4), "top3": top3}

    return results


def current_topic_model() -> dict:
    """Model chủ đề đang dùng (do benchmark chọn, mặc định TF-IDF + Linear SVM)."""
    from . import topic_benchmark as tb
    ch = tb.load_choice()
    return {"key": ch.get("key"), "ten": ch.get("ten") or tb.model_name(ch.get("key")),
            "la_zero_shot": str(ch.get("key", "")).startswith("zs_"), "chay_luc": ch.get("chay_luc"),
            "mac_dinh": bool(ch.get("mac_dinh"))}


def _proba_map(model, texts: list[str], confidence_threshold: float, nguon: str) -> dict:
    """Xác suất model (trên văn bản đã làm sạch) + điểm từ khoá theo chủ đề — xem topic_text.py."""
    import numpy as np
    from . import topic_text as tt
    out = {}
    clean = [tt.chuan_hoa(t) for t in texts]
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(clean), dtype=float)
        classes = list(model.classes_)
        if tt.TRONG_SO_TU_KHOA:
            kw = np.array([tt.diem_tu_khoa(c, classes) for c in clean])
            proba = proba + tt.TRONG_SO_TU_KHOA * kw
            proba = proba / proba.sum(axis=1, keepdims=True)
        for t, p in zip(texts, proba):
            order = np.argsort(p)[::-1][:3]
            top = classes[order[0]]
            score = float(p[order[0]])
            out[t] = {"chu_de": top if score >= confidence_threshold else ta.OTHER_TOPIC,
                      "do_tin_cay": round(score, 4), "nguon_model": nguon,
                      "top3": [(classes[j], round(float(p[j]), 4)) for j in order]}
    else:
        for t, lab in zip(texts, model.predict(clean)):
            out[t] = {"chu_de": lab, "do_tin_cay": None, "top3": [(lab, None)], "nguon_model": nguon}
    return out


def classify_topics(texts: list[str], langs: Optional[list[str]] = None,
                    confidence_threshold: float = 0.25) -> list[dict]:
    """Phân loại chủ đề. Dùng model học từ xác nhận khi nó đã đủ tốt (xem
    use_learned_topic_model), các dòng nó không chắc (< 0.5) thì dùng model mặc
    định (benchmark chọn). Trả list {"chu_de", "do_tin_cay", "top3", "nguon_model"}."""
    if not texts:
        return []
    uniq = list(dict.fromkeys(texts))
    out_map = {}
    if use_learned_topic_model():
        learned = TOPIC_LEARN.load_active()
        for t, r in _proba_map(learned, uniq, confidence_threshold, "hoc_tu_xac_nhan").items():
            if r["do_tin_cay"] is not None and r["do_tin_cay"] >= LEARNED_MIN_CONFIDENCE:
                out_map[t] = r
    rest = [t for t in uniq if t not in out_map]
    if rest:
        info = current_topic_model()
        if info["la_zero_shot"]:
            zs = classify_topics_zero_shot(rest, None, force_multilingual=(info["key"] == "zs_mdeberta"))
            out_map.update({t: {**r, "nguon_model": "zero_shot"} for t, r in zip(rest, zs)})
        else:
            from . import topic_benchmark as tb
            out_map.update(_proba_map(tb.get_supervised_model(), rest, confidence_threshold, "mac_dinh"))
    return [out_map[t] for t in texts]


from .learning_store import LearnedModel

LEARNED_MIN_SAMPLES_TO_USE = 200
LEARNED_MIN_CONFIDENCE = 0.5
TOPIC_LABELS = list(ta.CATEGORY_KEYWORDS) + [ta.OTHER_TOPIC]

TOPIC_LEARN = LearnedModel(
    "topic_clf", min_samples=30, retrain_every=20, max_corpus=20000,
    ten="Phân loại chủ đề (học từ xác nhận)",
    cach_hoc="TF-IDF ký tự 2–5 + SVM tuyến tính hiệu chỉnh xác suất, học từ chủ đề người dùng sửa/xác nhận và nhãn chủ đề gốc của bộ dữ liệu. "
             "Chỉ được dùng khi có ≥200 mẫu và độ chính xác ≥ mô hình mặc định trên cùng tập giữ lại.",
)


def _train_topic(rows: list[dict]):
    from collections import Counter
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    labels = [r["y"] for r in rows]
    counts = Counter(labels)
    if len(counts) < 2:
        return None
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, max_features=300_000)
    smallest = min(counts.values())
    if smallest >= 2:
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.svm import LinearSVC
        clf = CalibratedClassifierCV(LinearSVC(C=0.3, class_weight="balanced"), cv=min(3, smallest))
    else:
        clf = LogisticRegression(max_iter=2000, C=5)
    model = make_pipeline(vec, clf)
    model.fit([r["x"] for r in rows], labels)
    return model


def _eval_topic(model, rows: list[dict]) -> float:
    if not rows:
        return 0.0
    pred = model.predict([r["x"] for r in rows])
    return float(sum(p == r["y"] for p, r in zip(pred, rows)) / len(rows))


def record_topic_samples(texts: list[str], topics: list[str], nguon: str, dataset_id: str | None = None) -> int:
    """Ghi mẫu chủ đề có nhãn thật (người dùng sửa/xác nhận hoặc nhãn gốc dataset)."""
    rows = [{"x": t.strip()[:2000], "y": c, "dataset_id": dataset_id or "khong_ro"}
            for t, c in zip(texts, topics) if isinstance(t, str) and t.strip() and c in TOPIC_LABELS]
    return TOPIC_LEARN.add_samples(rows, nguon)


def _compare_with_default() -> dict:
    """Chấm model học và model mặc định trên cùng tập giữ lại, lưu vào state."""
    rows = TOPIC_LEARN.load_corpus()
    learned = TOPIC_LEARN.load_active()
    if learned is None or not rows:
        return {}
    _, test, cach_chia = TOPIC_LEARN.split(rows)
    out = {"diem_hoc": round(_eval_topic(learned, test), 4), "so_mau_kiem_tra": len(test), "cach_chia": cach_chia,
           "so_mau": len(rows), "phien_ban": TOPIC_LEARN.active_version()}
    try:
        from . import topic_benchmark as tb
        out["diem_mac_dinh"] = round(_eval_topic(tb.get_supervised_model(), test), 4)
    except Exception as e:
        out["diem_mac_dinh"] = None
        out["loi_mac_dinh"] = str(e)
    st = TOPIC_LEARN._state()
    st["so_sanh_mac_dinh"] = out
    TOPIC_LEARN._write_json(TOPIC_LEARN.state_path, st)
    return out


def retrain_topic_model(force: bool = False) -> dict | None:
    entry = TOPIC_LEARN.maybe_retrain(_train_topic, _eval_topic, force)
    if entry is not None:
        _compare_with_default()
    return entry


def retrain_topic_model_async(force: bool = False) -> None:
    import threading
    threading.Thread(target=lambda: retrain_topic_model(force), daemon=True).start()


def learned_topic_status() -> dict:
    st = TOPIC_LEARN._state().get("so_sanh_mac_dinh") or {}
    n = len(TOPIC_LEARN.load_corpus())
    return {**st, "so_mau_hien_co": n, "can_toi_thieu": LEARNED_MIN_SAMPLES_TO_USE, "dang_dung": use_learned_topic_model()}


def use_learned_topic_model() -> bool:
    if TOPIC_LEARN.active_version() is None:
        return False
    cmp = TOPIC_LEARN._state().get("so_sanh_mac_dinh") or {}
    if cmp.get("phien_ban") != TOPIC_LEARN.active_version() or (cmp.get("so_mau") or 0) < LEARNED_MIN_SAMPLES_TO_USE:
        return False
    return cmp.get("diem_mac_dinh") is None or cmp.get("diem_hoc", 0) >= cmp["diem_mac_dinh"]
