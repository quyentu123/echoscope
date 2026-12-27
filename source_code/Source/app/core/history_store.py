"""
history_store.py
================
Lịch sử nạp dữ liệu và chọn chủ đề, lưu bằng JSON, và mô hình gợi ý chủ đề nên chọn.

Trường "nguon" của bản ghi:
- "loc_chu_de" (mặc định): lần lọc theo chủ đề, dùng để huấn luyện mô hình gợi ý.
- "xac_nhan": lần dùng nguyên bộ, chỉ có thống kê tóm tắt, không dùng để huấn luyện.

Mô hình gợi ý là LogisticRegression, huấn luyện lại từ đầu trên toàn bộ lịch sử khi đủ dữ liệu. Nhãn là lựa chọn trước
đây của người dùng, nên gợi ý phản ánh thói quen chọn, không phải mức nguy hiểm của chủ đề.
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

from . import topic_analyzer as ta

_CORE_DIR = os.path.dirname(os.path.abspath(__file__))
_APP_DIR = os.path.dirname(_CORE_DIR)
_PROJECT_DIR = os.path.dirname(_APP_DIR)
DATA_DIR = os.path.join(_PROJECT_DIR, "data")
HISTORY_PATH = os.path.join(DATA_DIR, "echo_dataset_history.json")

_ALL_TOPICS = list(ta.CATEGORY_KEYWORDS.keys()) + [ta.OTHER_TOPIC]
_ALL_LANGS = ["vi", "en"]

MIN_SAMPLES_TO_TRAIN = 6


def load_history() -> list[dict]:
    if not os.path.exists(HISTORY_PATH):
        return []
    try:
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return []


def _save_history(records: list[dict]) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def append_record(
    filename: str,
    dataset_type: str,
    theo_chu_de: list[dict],
    selected_topics: set[str],
    nguon: str = "loc_chu_de",
    thong_ke: Optional[dict] = None,
) -> dict:
    """Ghi 1 lần thêm dataset vào lịch sử — giữ toàn bộ chủ đề tìm được (kể cả
    chủ đề không được chọn) vì cần cả nhãn âm để huấn luyện mô hình gợi ý.

    nguon="xac_nhan": bản ghi từ nút "Xác nhận dùng dataset này" (theo_chu_de
    rỗng, thong_ke chứa số dòng/người dùng/tỉ lệ fake/số sự kiện)."""
    record = {
        "id": uuid.uuid4().hex,
        "filename": filename or "(không rõ tên tệp)",
        "dataset_type": dataset_type,
        "added_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "nguon": nguon,
        "thong_ke": thong_ke or {},
        "topics": [
            {
                "chu_de": t["chu_de"],
                "so_luong": t["so_luong"],
                "ty_le_dung": t["ty_le_dung"],
                "ty_le_sai": t["ty_le_sai"],
                "do_de_xac_dinh": t["do_de_xac_dinh"],
                "ngon_ngu_chinh": t.get("ngon_ngu_chinh", "en"),
                "da_chon": t["chu_de"] in selected_topics,
            }
            for t in theo_chu_de
        ],
    }
    history = load_history()
    history.append(record)
    _save_history(history)
    return record


def _topic_feature_row(topic_entry: dict) -> dict:
    """Đặc trưng dùng chung cho cả lúc train (từ lịch sử) và lúc predict (từ
    kết quả phân tích mới) — cột cố định để không lệch giữa các lần gọi."""
    def num(k):
        v = topic_entry.get(k)
        try:
            v = float(v)
        except (TypeError, ValueError):
            return 0.0
        return 0.0 if v != v else v

    row = {
        "ty_le_dung": num("ty_le_dung"),
        "ty_le_sai": num("ty_le_sai"),
        "do_de_xac_dinh": num("do_de_xac_dinh"),
        "log_so_luong": float(np.log1p(topic_entry.get("so_luong", 0))),
    }
    chu_de = topic_entry.get("chu_de", ta.OTHER_TOPIC)
    for t in _ALL_TOPICS:
        row[f"chude_{t}"] = 1.0 if chu_de == t else 0.0
    ngon_ngu = topic_entry.get("ngon_ngu_chinh", "en")
    for lg in _ALL_LANGS:
        row[f"ngonngu_{lg}"] = 1.0 if ngon_ngu == lg else 0.0
    return row


_FEATURE_COLUMNS = (
    ["ty_le_dung", "ty_le_sai", "do_de_xac_dinh", "log_so_luong"]
    + [f"chude_{t}" for t in _ALL_TOPICS]
    + [f"ngonngu_{lg}" for lg in _ALL_LANGS]
)


def train_preference_model(history: list[dict]):
    """Huấn luyện lại từ đầu trên toàn bộ lịch sử. Trả None nếu chưa đủ dữ
    liệu đa dạng (cần cả chủ đề được chọn lẫn không được chọn). Bản ghi
    nguon="xac_nhan" không có chủ đề nên tự động không đóng góp mẫu nào."""
    rows, labels = [], []
    for record in history:
        for t in record.get("topics", []):
            rows.append(_topic_feature_row(t))
            labels.append(1 if t.get("da_chon") else 0)

    if len(rows) < MIN_SAMPLES_TO_TRAIN or len(set(labels)) < 2:
        return None

    from sklearn.linear_model import LogisticRegression

    X = pd.DataFrame(rows, columns=_FEATURE_COLUMNS).values
    y = np.array(labels)
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    return model


def score_topics(model, theo_chu_de: list[dict]) -> dict[str, Optional[float]]:
    """Trả điểm 0-100 'đáng chọn' cho từng chủ đề, hoặc None nếu chưa có model."""
    if model is None or not theo_chu_de:
        return {t["chu_de"]: None for t in theo_chu_de}
    X = pd.DataFrame([_topic_feature_row(t) for t in theo_chu_de], columns=_FEATURE_COLUMNS).values
    proba = model.predict_proba(X)[:, 1]
    return {t["chu_de"]: round(float(p) * 100, 1) for t, p in zip(theo_chu_de, proba)}