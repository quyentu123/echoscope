"""Khung học dần: chia giữ lại trong từng bộ dữ liệu và so sánh công bằng với mô hình cũ."""
import pytest

from core import learning_store as ls


def _rows(n, ds):
    return [{"x": f"{ds} văn bản số {i} " + ("tin giả bịa đặt" if i % 2 else "tin chính thống"), "y": "fake" if i % 2 else "real",
             "dataset_id": ds} for i in range(n)]


def test_split_trong_dataset_stable_and_covers_each_dataset():
    rows = _rows(200, "A") + _rows(50, "B") + _rows(3, "C")
    tr, te, how = ls.LearnedModel.split(rows, mode="trong_dataset")
    assert how == "trong_dataset"
    assert {r["dataset_id"] for r in te} == {"A", "B"}
    assert 0.1 < len(te) / len(rows) < 0.3
    tr2, te2, _ = ls.LearnedModel.split(list(reversed(rows)), mode="trong_dataset")
    assert {r["x"] for r in te} == {r["x"] for r in te2}


def test_fair_compare_refits_old_recipe_on_train(tmp_path, monkeypatch):
    monkeypatch.setattr(ls, "LEARNING_DIR", str(tmp_path))
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    m = ls.LearnedModel("thu_cong_bang", min_samples=10, split_mode="trong_dataset", fair_compare=True)
    rows = _rows(100, "A")
    m.add_samples(rows, "test")

    def train(rs):
        return make_pipeline(TfidfVectorizer(), LogisticRegression()).fit([r["x"] for r in rs], [r["y"] for r in rs])

    def ev(model, rs):
        return sum(p == r["y"] for p, r in zip(model.predict([r["x"] for r in rs]), rs)) / len(rs)

    first = m.maybe_retrain(train, ev, force=True)
    assert first["phien_ban"] == 1
    second = m.maybe_retrain(train, ev, force=True)
    assert not second["bi_tu_choi"] and second["diem"] == second["diem_cu"]
    ls.REGISTRY.pop("thu_cong_bang", None)
