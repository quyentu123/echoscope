"""Nâng cấp lọc chủ đề (core/topic_text.py): làm sạch văn bản mạng xã hội + điểm từ khoá + tự học lại khi kho đổi."""
import numpy as np

from core import topic_benchmark as tb
from core import topic_classifier as tc
from core import topic_text as tt

SK, CT, GT = "Sức khoẻ - Y tế", "Chính trị - Xã hội", "Giải trí"


def test_chuan_hoa_bo_url_mention_rt_va_tach_hashtag():
    s = tt.chuan_hoa("RT @WHO: Stay home https://t.co/abc123 https //t.co/xyz #StayHomeSaveLives &amp; rest")
    assert s == "Stay home Stay Home Save Lives & rest"
    assert tt.chuan_hoa(None) == "-" and tt.chuan_hoa("https://t.co/a") == "-"
    assert tt.chuan_hoa("Bộ Y tế công bố ca nhiễm mới") == "Bộ Y tế công bố ca nhiễm mới"


def test_diem_tu_khoa():
    lop = [SK, CT, GT]
    d = tt.diem_tu_khoa("New coronavirus vaccine trial starts in hospital", lop, "en")
    assert d[0] == 1.0 and d[1] == 0 and d[2] == 0
    d = tt.diem_tu_khoa("Modi addresses BJP rally before Lok Sabha election", lop, "en")
    assert d[1] == 1.0 and d[0] == 0
    assert tt.diem_tu_khoa("covid covid covid", lop, "en")[0] < 1.0
    assert tt.diem_tu_khoa("I am covering the story", lop, "en") == [0, 0, 0]
    assert tt.diem_tu_khoa("Bộ Y tế: thêm 5 ca nhiễm, tiếp tục giãn cách", lop, "vi")[0] == 1.0


class _Model:
    """Model giả: luôn nghiêng nhẹ về Giải trí — để thấy lớp từ khoá kéo về đúng chủ đề."""
    classes_ = np.array([SK, CT, GT])

    def __init__(self):
        self.seen = []

    def predict_proba(self, texts):
        self.seen = list(texts)
        return np.tile([0.3, 0.3, 0.4], (len(texts), 1))


def test_proba_map_cong_tu_khoa_va_lam_sach(monkeypatch):
    m = _Model()
    a, b = "RT @x: covid vaccine in hospital https://t.co/q", "a quiet afternoon"
    out = tc._proba_map(m, [a, b], 0.25, "test")
    assert m.seen[0] == "covid vaccine in hospital"
    assert out[a]["chu_de"] == SK and out[b]["chu_de"] == GT
    assert abs(sum(p for _, p in out[a]["top3"]) - 1) < 1e-3
    monkeypatch.setattr(tt, "TRONG_SO_TU_KHOA", 0)
    assert tc._proba_map(m, [a], 0.25, "test")[a]["chu_de"] == GT


def test_tu_hoc_lai_khi_kho_huan_luyen_doi(tmp_path, monkeypatch):
    import joblib
    import pandas as pd
    monkeypatch.setattr(tb, "MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(tb, "BEST_MODEL_PATH", str(tmp_path / "topic_best.joblib"))
    monkeypatch.setattr(tb, "MODEL_SIG_PATH", str(tmp_path / "topic_best.meta.json"))
    monkeypatch.setattr(tb, "EXTRA_CORPUS_PATH", str(tmp_path / "bo_sung.jsonl"))
    monkeypatch.setattr(tb, "_model_cache", {})
    monkeypatch.setattr(tb, "load_choice", lambda: {"best": {"loai": "hoc_co_giam_sat", "key": "tfidf_word_lr"}})
    pool = pd.DataFrame({"text": [f"covid vaccine hospital {i}" for i in range(20)] + [f"election senate vote {i}" for i in range(20)],
                         "label": [SK] * 20 + [CT] * 20, "lang": "en"})
    calls = []
    monkeypatch.setattr(tb, "load_labeled_pool", lambda seed=42: calls.append(1) or pool)
    joblib.dump("model-cu", tb.BEST_MODEL_PATH)
    assert tb.get_supervised_model() == "model-cu" and not calls
    tb._model_cache.clear()
    (tmp_path / "bo_sung.jsonl").write_text('{"text": "x", "label": "Kinh tế"}\n', encoding="utf-8")
    m = tb.get_supervised_model()
    assert calls and hasattr(m, "predict") and tb._read_model_sig() == tb.pool_signature()
    tb._model_cache.clear(); calls.clear()
    assert hasattr(tb.get_supervised_model(), "predict") and not calls
