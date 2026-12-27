"""
fake_news_ai.py
===============
Phân loại tin giả bằng mô hình ngôn ngữ và đối chiếu với các bộ dữ liệu tham khảo.

1. DATASET_REFERENCE: mô tả hai bộ tiếng Anh GNN-FakeNews (UPFD) và FakeNewsNet. GNN-FakeNews chỉ có vector đặc trưng
   nên không chạy được mô hình ngôn ngữ, FakeNewsNet có 4 file CSV công khai (id, url, title, tweet_ids).
2. analyze_reference_dataset(): chạy hamzab/roberta-fake-news-classification trên tiêu đề FakeNewsNet, so với nhãn của
   Politifact/Gossipcop, gom chủ đề bằng TF-IDF + KMeans, đếm lượt chia sẻ theo tweet_ids.
3. analyze_vietnamese_content(): chạy PhoBERT (Vietchemistryyy/fake-news-phobert-vietnamese) trên cột content của dữ
   liệu đang nạp.

Giới hạn:
- Mô hình tiếng Anh chỉ đọc tiêu đề, không đọc toàn văn bài báo.
- PhoBERT chỉ dùng cho văn bản tiếng Việt.
"""

from __future__ import annotations

import json
import os
import threading
from typing import Optional

import numpy as np
import pandas as pd

from . import glossary as glos
from . import ml_classifiers as mlc

_CORE_DIR = os.path.dirname(os.path.abspath(__file__))
_APP_DIR = os.path.dirname(_CORE_DIR)
_PROJECT_DIR = os.path.dirname(_APP_DIR)
CACHE_DIR = os.path.join(_PROJECT_DIR, "data", "fakenewsnet_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

FAKENEWSNET_FILES = {
    "politifact_fake": "https://raw.githubusercontent.com/KaiDMML/FakeNewsNet/master/dataset/politifact_fake.csv",
    "politifact_real": "https://raw.githubusercontent.com/KaiDMML/FakeNewsNet/master/dataset/politifact_real.csv",
    "gossipcop_fake": "https://raw.githubusercontent.com/KaiDMML/FakeNewsNet/master/dataset/gossipcop_fake.csv",
    "gossipcop_real": "https://raw.githubusercontent.com/KaiDMML/FakeNewsNet/master/dataset/gossipcop_real.csv",
}

VFND_URL = "https://raw.githubusercontent.com/WhySchools/VFND-vietnamese-fake-news-datasets/master/CSV/vn_news_226_tlfr.csv"
VFND_CITATION = (
    "Ho Quang Thanh và ninh-pm-se, \"VFND-vietnamese-fake-news-datasets\", Zenodo, "
    "2019, doi:10.5281/zenodo.2578917 — https://github.com/thanhhocse96/VFND-vietnamese-fake-news-datasets"
)

COVID_LOCAL_DATASET_DIR = os.environ.get("ECHOCHAMBER_DATASET_DIR", r"C:\dataset_echochamber")
COVID_DATASET_FILENAMES = [
    "COVID_Fake_News_Constraint2021__Constraint_Train.csv",
    "COVID_Fake_News_Constraint2021__Constraint_Val.csv",
]
COVID_CITATION = (
    "Patwa et al., \"Fighting an Infodemic: COVID-19 Fake News Dataset\", "
    "CONSTRAINT Workshop @ AAAI 2021 — https://constraint-shared-task-2021.github.io/"
)


class LocalDatasetMissingError(Exception):
    """Dataset cục bộ chưa có sẵn trong COVID_LOCAL_DATASET_DIR — khác
    ModelUnavailableError (đó là lỗi MODEL, đây là lỗi dữ liệu) để nơi gọi
    phân biệt được và báo đúng hướng khắc phục cho người dùng."""

EN_MODEL_NAME = "hamzab/roberta-fake-news-classification"
VI_MODEL_NAME = "Vietchemistryyy/fake-news-phobert-vietnamese"

DATASET_REFERENCE = {
    "gnn_fakenews": {
        "ten": "GNN-FakeNews (UPFD)",
        "tac_gia": "safe-graph — Dou, Shu, Xia, Yu, Sun (SIGIR'21)",
        "link": "https://github.com/safe-graph/GNN-FakeNews",
        "ngon_ngu": "Tiếng Anh",
        "mo_ta": (
            "Bộ dữ liệu đồ thị lan truyền tin trên Twitter theo khung UPFD "
            "(User Preference-aware Fake News Detection): mỗi tin là 1 cây lan "
            "truyền (gốc = bài báo, các nhánh = người dùng đăng lại), gán nhãn "
            "giả/thật theo kết quả kiểm chứng của Politifact và Gossipcop."
        ),
        "thong_ke": [
            {"nguon": "PolitiFact", "so_do_thi": 314, "so_tin_gia": 157, "so_dinh": 41054, "so_canh": 40740},
            {"nguon": "GossipCop", "so_do_thi": 5464, "so_tin_gia": 2732, "so_dinh": 314262, "so_canh": 308798},
        ],
        "gioi_han": (
            "Do chính sách Twitter, KHÔNG phân phối lại nội dung bài đăng gốc — chỉ "
            "cấp sẵn véc-tơ đặc trưng đã trích (BERT/spaCy/hồ sơ, ~1.2GB, lưu "
            "trên Google Drive). Vì là số đã mã hoá nên không thể đưa thẳng vào "
            "một mô hình ngôn ngữ (PhoBERT/RoBERTa) để phân loại lại — ở đây chỉ "
            "dùng làm bối cảnh tham khảo, không tải dữ liệu thô này về."
        ),
    },
    "fakenewsnet": {
        "ten": "FakeNewsNet",
        "tac_gia": "KaiDMML — Shu, Mahudeswaran, Wang, Lee, Liu",
        "link": "https://github.com/KaiDMML/FakeNewsNet",
        "ngon_ngu": "Tiếng Anh",
        "mo_ta": (
            "Bộ dữ liệu gốc mà GNN-FakeNews/UPFD kế thừa. Kho mã công khai một bản "
            "tối giản (4 tệp CSV, tải trực tiếp không cần khoá truy cập) gồm tiêu đề "
            "bài báo (title), đường dẫn (url), và danh sách tweet_id đã chia sẻ tin đó."
        ),
        "gioi_han": (
            "Bản tối giản chỉ có TIÊU ĐỀ, không có toàn văn bài báo (muốn có "
            "toàn văn phải tự thu thập từ đường dẫn, và muốn có nội dung bài đăng/lượt đăng lại "
            "thật phải có khoá Twitter Developer API — đề tài này không dùng "
            "khoá đó nên chỉ phân tích ở mức tiêu đề)."
        ),
    },
    "vfnd": {
        "ten": "VFND — Vietnamese Fake News Dataset",
        "tac_gia": "Ho Quang Thanh, ninh-pm-se (2017–2019)",
        "link": "https://github.com/thanhhocse96/VFND-vietnamese-fake-news-datasets",
        "ngon_ngu": "Tiếng Việt",
        "mo_ta": (
            "226 bài báo/bài đăng mạng xã hội TIẾNG VIỆT, gán nhãn thật/giả bằng "
            "cách kiểm tra chéo thủ công giữa nhiều nguồn tin (2017–2019). Có sẵn "
            "toàn văn (không chỉ tiêu đề) — phù hợp để đánh giá PhoBERT thật sự."
        ),
        "so_mau": 226,
        "so_tin_gia": 103,
        "gioi_han": (
            "Quy mô nhỏ (226 bài) và đã dừng cập nhật từ 2019 — chỉ phản ánh các "
            "chủ đề/sự kiện tin giả thời điểm đó, không đại diện cho tin giả hiện "
            "tại. Yêu cầu dẫn nguồn khi công bố kết quả (xem trích dẫn bên dưới)."
        ),
        "trich_dan": VFND_CITATION,
    },
    "covid19": {
        "ten": "COVID-19 Fake News (CONSTRAINT@AAAI2021)",
        "tac_gia": "Patwa, Sharma, Pykl, Guptha, Kumari, Akhtar, Ekbal, Das, Chakraborty",
        "link": "https://constraint-shared-task-2021.github.io/",
        "ngon_ngu": "Tiếng Anh",
        "mo_ta": (
            "Bài đăng tiếng Anh xoay quanh đại dịch COVID-19 (tin về vắc-xin, phong toả, số ca "
            "nhiễm/tử vong, phương pháp chữa trị truyền miệng...), gán nhãn thật/giả thủ công "
            "cho cuộc thi CONSTRAINT@AAAI2021. Đọc từ thư mục bộ dữ liệu cục bộ trên máy (không "
            "tải tự động qua mạng) — đặt 2 tệp CSV gốc (Constraint_Train.csv, Constraint_Val.csv) "
            "vào thư mục cấu hình ở ECHOCHAMBER_DATASET_DIR nếu chưa có sẵn."
        ),
        "so_mau": 8560,
        "so_tin_gia": 4080,
        "gioi_han": (
            "Chỉ có bài đăng ngắn (không phải toàn văn bài báo), và dữ liệu dừng ở giai đoạn đầu "
            "đại dịch (2020) — không phản ánh tin giả COVID-19 giai đoạn sau (biến chủng mới, "
            "vắc-xin tăng cường...). Yêu cầu dẫn nguồn khi công bố kết quả."
        ),
        "trich_dan": COVID_CITATION,
    },
}

_lock = threading.Lock()
_model_cache: dict = {"en_pipe": None, "vi_pipe": None}

_VI_LABEL_MAP = {"LABEL_0": "real", "LABEL_1": "fake"}


class ModelUnavailableError(Exception):
    """Model chưa tải được (thiếu mạng / thiếu thư viện torch-transformers)."""


def _get_en_pipeline():
    with _lock:
        if _model_cache["en_pipe"] is None:
            try:
                from transformers import pipeline
            except ImportError as e:
                raise ModelUnavailableError(
                    "Chưa cài torch/transformers. Chạy: pip install torch transformers"
                ) from e
            try:
                _model_cache["en_pipe"] = pipeline(
                    "text-classification", model=EN_MODEL_NAME, truncation=True, max_length=512,
                )
            except Exception as e:
                raise ModelUnavailableError(f"Không tải được mô hình '{EN_MODEL_NAME}': {e}") from e
    return _model_cache["en_pipe"]


def _get_vi_pipeline():
    with _lock:
        if _model_cache["vi_pipe"] is None:
            try:
                from transformers import pipeline
            except ImportError as e:
                raise ModelUnavailableError(
                    "Chưa cài torch/transformers. Chạy: pip install torch transformers"
                ) from e
            try:
                _model_cache["vi_pipe"] = pipeline(
                    "text-classification", model=VI_MODEL_NAME, truncation=True, max_length=256,
                )
            except Exception as e:
                raise ModelUnavailableError(f"Không tải được mô hình '{VI_MODEL_NAME}': {e}") from e
    return _model_cache["vi_pipe"]


_TRANSLATION_CACHE_PATH = os.path.join(CACHE_DIR, "translation_cache.json")
_translation_cache: Optional[dict] = None
_translation_cache_lock = threading.Lock()


def _load_translation_cache() -> dict:
    global _translation_cache
    if _translation_cache is None:
        if os.path.exists(_TRANSLATION_CACHE_PATH):
            try:
                with open(_TRANSLATION_CACHE_PATH, "r", encoding="utf-8") as f:
                    _translation_cache = json.load(f)
            except (json.JSONDecodeError, OSError):
                _translation_cache = {}
        else:
            _translation_cache = {}
    return _translation_cache


def _save_translation_cache() -> None:
    try:
        with open(_TRANSLATION_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(_translation_cache, f, ensure_ascii=False)
    except OSError:
        pass


def _translate_with_cache(texts: list[str], cache_key: str, translate_fn) -> list[str]:
    """
    Lớp cache đĩa cho việc dịch — tra cache theo (cache_key, câu gốc y hệt)
    trước, chỉ những câu chưa từng dịch mới đưa vào `translate_fn` (nhận list
    câu thiếu theo đúng thứ tự, trả về list bản dịch cùng thứ tự) — tăng tốc
    rõ rệt cho dữ liệu mạng xã hội vốn lặp lại rất nhiều (retweet nguyên văn,
    cùng 1 tiêu đề bài báo xuất hiện ở hàng trăm dòng, hay chạy lại đúng
    dataset tham khảo nhiều lần) — đặc biệt quan trọng khi backend dịch là
    Gemini API (tiết kiệm hạn mức miễn phí hằng ngày, xem translate_en_to_vi()
    bên dưới).
    """
    if not texts:
        return []
    with _translation_cache_lock:
        cache = _load_translation_cache()
        results: list[Optional[str]] = []
        to_translate: list[tuple[int, str]] = []
        for i, t in enumerate(texts):
            ck = f"{cache_key}␟{t}"
            if ck in cache:
                results.append(cache[ck])
            else:
                results.append(None)
                to_translate.append((i, t))

        if not to_translate:
            return results

        try:
            translated_list = translate_fn([t for _, t in to_translate])
            for (i, text), translated in zip(to_translate, translated_list):
                results[i] = translated
                cache[f"{cache_key}␟{text}"] = translated
        finally:
            _save_translation_cache()

        return results


def translate_en_to_vi(texts: list[str]) -> list[str]:
    """Dịch Anh sang Việt bằng Gemini API để hiển thị kèm bài gốc. Bản dịch máy chỉ để tham khảo.

    Khi Gemini lỗi (thiếu khoá, mất mạng, hết hạn mức) hàm ném ModelUnavailableError, nơi gọi quyết định báo lỗi hay bỏ
    qua bản dịch.
    """
    from .gemini_translator import translate_batch, GeminiUnavailableError
    try:
        return _translate_with_cache(texts, "gemini_en_vi", lambda t: translate_batch(t, "en_vi"))
    except GeminiUnavailableError as e:
        raise ModelUnavailableError(
            f"Không dịch được: Gemini báo lỗi ({e}). Kiểm tra kết nối mạng, biến môi trường "
            "GEMINI_API_KEY, hoặc hạn mức miễn phí hằng ngày."
        ) from e


def translate_vi_to_en(texts: list[str]) -> list[str]:
    """Chiều ngược lại: dịch Việt -> Anh, cùng cơ chế (Gemini API duy nhất,
    lỗi lan thẳng ra ngoài) như translate_en_to_vi() ở trên."""
    from .gemini_translator import translate_batch, GeminiUnavailableError
    try:
        return _translate_with_cache(texts, "gemini_vi_en", lambda t: translate_batch(t, "vi_en"))
    except GeminiUnavailableError as e:
        raise ModelUnavailableError(
            f"Không dịch được: Gemini báo lỗi ({e}). Kiểm tra kết nối mạng, biến môi trường "
            "GEMINI_API_KEY, hoặc hạn mức miễn phí hằng ngày."
        ) from e


def _count_shares(tweet_ids_field) -> int:
    s = "" if pd.isna(tweet_ids_field) else str(tweet_ids_field)
    return len([t for t in s.split("\t") if t.strip()])


def _load_fakenewsnet_source(key: str, limit: Optional[int] = None, seed: int = 42) -> pd.DataFrame:
    """Tải 1 trong 4 file CSV của FakeNewsNet (cache cục bộ sau lần tải đầu)."""
    local_path = os.path.join(CACHE_DIR, f"{key}.csv")
    if os.path.exists(local_path):
        df = pd.read_csv(local_path)
    else:
        df = pd.read_csv(FAKENEWSNET_FILES[key])
        df.to_csv(local_path, index=False)

    source_name, label = key.rsplit("_", 1)
    df = df.copy()
    df["nguon"] = source_name
    df["nhan_goc"] = "fake" if label == "fake" else "real"
    df["so_luot_chia_se"] = df.get("tweet_ids", pd.Series([""] * len(df))).apply(_count_shares)
    df["title"] = df["title"].fillna("").astype(str)
    df["url"] = df.get("news_url", pd.Series([""] * len(df))).fillna("").astype(str)
    df = df[df["title"].str.strip() != ""]
    if limit and len(df) > limit:
        df = df.sample(n=limit, random_state=seed)
    return df[["id", "url", "title", "nguon", "nhan_goc", "so_luot_chia_se"]].reset_index(drop=True)


def load_reference_sample(per_category: int = 40, seed: int = 42) -> pd.DataFrame:
    frames = [_load_fakenewsnet_source(k, limit=per_category, seed=seed) for k in FAKENEWSNET_FILES]
    return pd.concat(frames, ignore_index=True)


def cluster_topics(texts: list[str], n_topics: int = 6, seed: int = 42) -> tuple[list[int], list[str]]:
    """TF-IDF + KMeans; tên chủ đề = 3 từ khoá trọng số cao nhất của mỗi cụm."""
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import TfidfVectorizer

    n = len(texts)
    if n == 0:
        return [], []
    k = max(1, min(n_topics, n))
    vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=1, stop_words="english")
    X = vec.fit_transform(texts)
    if k == 1 or X.shape[1] == 0:
        return [0] * n, ["(không đủ dữ liệu để phân cụm)"]
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = km.fit_predict(X)
    terms = vec.get_feature_names_out()
    topic_names = []
    for i in range(k):
        center = km.cluster_centers_[i]
        top_idx = np.argsort(center)[::-1][:3]
        words = [terms[j] for j in top_idx if center[j] > 0]
        topic_names.append(", ".join(words) if words else f"chủ đề {i+1}")
    return labels.tolist(), topic_names


def classify_en(texts: list[str]) -> list[dict]:
    pipe = _get_en_pipeline()
    out = pipe(list(texts), batch_size=16)
    results = []
    for r in out:
        du_doan = "fake" if r["label"].upper() == "FAKE" else "real"
        results.append({"du_doan": du_doan, "do_tin_cay": round(float(r["score"]), 4)})
    return results


def classify_vi(texts: list[str]) -> list[dict]:
    pipe = _get_vi_pipeline()
    out = pipe(list(texts), batch_size=16)
    results = []
    for r in out:
        mapped = _VI_LABEL_MAP.get(r["label"], r["label"])
        results.append({"du_doan": mapped, "do_tin_cay": round(float(r["score"]), 4)})
    return results


def _topic_breakdown(df: pd.DataFrame) -> list[dict]:
    out = []
    for cid in sorted(df["chu_de_id"].unique()):
        sub = df[df["chu_de_id"] == cid]
        out.append({
            "chu_de_id": int(cid),
            "ten_chu_de": sub["chu_de"].iloc[0],
            "so_luong": int(len(sub)),
            "ty_le_fake_nhan_goc": round(float((sub["nhan_goc"] == "fake").mean()) * 100, 2),
            "do_chinh_xac_ai": round(float(sub["dung_sai"].mean()) * 100, 2),
            "trung_binh_luot_chia_se": round(float(sub["so_luot_chia_se"].mean()), 1),
        })
    return sorted(out, key=lambda x: -x["so_luong"])


def _load_vfnd(limit: Optional[int] = None, seed: int = 42) -> pd.DataFrame:
    """Tải VFND (226 bài tiếng Việt, nhãn thật/giả kiểm chứng chéo thủ công), cache cục bộ."""
    local_path = os.path.join(CACHE_DIR, "vfnd_226.csv")
    if os.path.exists(local_path):
        df = pd.read_csv(local_path)
    else:
        df = pd.read_csv(VFND_URL)
        df.to_csv(local_path, index=False)
    df = df.copy()
    df["text"] = df["text"].fillna("").astype(str)
    df["nhan_goc"] = df["label"].map({1: "fake", 0: "real"})
    df = df[df["text"].str.strip() != ""]
    if limit and len(df) > limit:
        df = df.sample(n=limit, random_state=seed)
    return df[["text", "nhan_goc"]].reset_index(drop=True)


def analyze_vietnamese_reference(limit: int = 150, n_topics: int = 6) -> dict:
    """
    Phân tích dataset tham khảo tiếng việt (VFND) bằng PhoBERT — đối chiếu với
    nhãn thật/giả đã được kiểm chứng chéo thủ công bởi tác giả dataset, tương tự
    cách analyze_reference_dataset() làm với FakeNewsNet (tiếng Anh).
    """
    df = _load_vfnd(limit=limit)
    texts = df["text"].tolist()

    preds = classify_vi(texts)
    df["du_doan_ai"] = [p["du_doan"] for p in preds]
    df["do_tin_cay"] = [p["do_tin_cay"] for p in preds]
    df["dung_sai"] = df["du_doan_ai"] == df["nhan_goc"]

    try:
        mlc.record_fake_news_examples(texts, df["nhan_goc"].tolist(), ["vi"] * len(texts), dataset_id="vfnd")
        mlc.maybe_retrain_fake_news_classifier(background=True)
    except Exception:
        import traceback
        traceback.print_exc()

    topic_ids, topic_names = cluster_topics(texts, n_topics=n_topics)
    df["chu_de_id"] = topic_ids
    df["chu_de"] = [topic_names[i] for i in topic_ids]

    theo_chu_de = []
    for cid in sorted(df["chu_de_id"].unique()):
        sub = df[df["chu_de_id"] == cid]
        theo_chu_de.append({
            "chu_de_id": int(cid),
            "ten_chu_de": sub["chu_de"].iloc[0],
            "so_luong": int(len(sub)),
            "ty_le_fake_nhan_goc": round(float((sub["nhan_goc"] == "fake").mean()) * 100, 2),
            "do_chinh_xac_ai": round(float(sub["dung_sai"].mean()) * 100, 2),
        })

    mau_du_lieu = (
        df.sort_values("do_tin_cay", ascending=False)
        .head(30)
        .assign(doan_dau=lambda d: d["text"].str.slice(0, 160) + "…")
        [["doan_dau", "nhan_goc", "du_doan_ai", "do_tin_cay", "dung_sai", "chu_de"]]
        .to_dict(orient="records")
    )
    for m in mau_du_lieu:
        m["thuat_ngu"] = glos.annotate_terms(m["doan_dau"])

    return {
        "ok": True,
        "mo_hinh": VI_MODEL_NAME,
        "trich_dan_dataset": VFND_CITATION,
        "tong_so_mau": int(len(df)),
        "do_chinh_xac_tong": round(float(df["dung_sai"].mean()) * 100, 2),
        "theo_chu_de": sorted(theo_chu_de, key=lambda x: -x["so_luong"]),
        "mau_du_lieu": mau_du_lieu,
    }


def _load_covid_local(limit: Optional[int] = None, seed: int = 42) -> pd.DataFrame:
    """Đọc dataset COVID-19 (Constraint@AAAI2021) từ thư mục cục bộ trên máy
    người dùng — xem COVID_LOCAL_DATASET_DIR. Raise LocalDatasetMissingError
    (không phải ModelUnavailableError — đây là thiếu dữ liệu, không phải lỗi
    model) nếu không tìm thấy file nào."""
    frames = []
    for fname in COVID_DATASET_FILENAMES:
        from .app_settings import dataset_root
        path = os.path.join(dataset_root(), fname)
        if os.path.isfile(path):
            frames.append(pd.read_csv(path))
    if not frames:
        raise LocalDatasetMissingError(
            f"Không tìm thấy bộ dữ liệu COVID-19 trong thư mục cục bộ '{COVID_LOCAL_DATASET_DIR}'. "
            f"Cần ít nhất 1 trong các tệp: {', '.join(COVID_DATASET_FILENAMES)} "
            f"(bộ dữ liệu CONSTRAINT@AAAI2021 — Patwa et al.). Đặt biến môi trường "
            f"ECHOCHAMBER_DATASET_DIR nếu bộ dữ liệu của bạn ở thư mục khác."
        )
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"tweet": "text"})
    df["text"] = df["text"].fillna("").astype(str)
    df["nhan_goc"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["text"].str.strip() != ""]
    df = df[df["nhan_goc"].isin(["fake", "real"])]
    df = df.drop_duplicates(subset=["text"])
    if limit and len(df) > limit:
        df = df.sample(n=limit, random_state=seed)
    return df[["text", "nhan_goc"]].reset_index(drop=True)


def analyze_covid_reference(limit: int = 300, n_topics: int = 6) -> dict:
    """
    Phân tích dataset tham khảo COVID-19 (CONSTRAINT@AAAI2021) bằng model
        tiếng Anh — đối chiếu độ chính xác thật, đồng thời nạp nhãn tin giả đã
        kiểm chứng cho classifier phụ trợ trong ml_classifiers.py. Phân loại chủ
        đề dùng riêng zero-shot và không học từ dataset này.
    """
    df = _load_covid_local(limit=limit)
    texts = df["text"].tolist()

    preds = classify_en(texts)
    df["du_doan_ai"] = [p["du_doan"] for p in preds]
    df["do_tin_cay"] = [p["do_tin_cay"] for p in preds]
    df["dung_sai"] = df["du_doan_ai"] == df["nhan_goc"]

    try:
        mlc.record_fake_news_examples(texts, df["nhan_goc"].tolist(), ["en"] * len(texts), dataset_id="covid_constraint")
        mlc.maybe_retrain_fake_news_classifier(background=True)
    except Exception:
        import traceback
        traceback.print_exc()

    topic_ids, topic_names = cluster_topics(texts, n_topics=n_topics)
    df["chu_de_id"] = topic_ids
    df["chu_de"] = [topic_names[i] for i in topic_ids]

    theo_chu_de = []
    for cid in sorted(df["chu_de_id"].unique()):
        sub = df[df["chu_de_id"] == cid]
        theo_chu_de.append({
            "chu_de_id": int(cid),
            "ten_chu_de": sub["chu_de"].iloc[0],
            "so_luong": int(len(sub)),
            "ty_le_fake_nhan_goc": round(float((sub["nhan_goc"] == "fake").mean()) * 100, 2),
            "do_chinh_xac_ai": round(float(sub["dung_sai"].mean()) * 100, 2),
        })

    mau_du_lieu = (
        df.sort_values("do_tin_cay", ascending=False)
        .head(30)[["text", "nhan_goc", "du_doan_ai", "do_tin_cay", "dung_sai", "chu_de"]]
        .to_dict(orient="records")
    )
    dich_kha_dung = True
    if mau_du_lieu:
        try:
            ban_dich = translate_en_to_vi([m["text"] for m in mau_du_lieu])
            for m, bd in zip(mau_du_lieu, ban_dich):
                m["ban_dich"] = bd
        except ModelUnavailableError:
            dich_kha_dung = False
            for m in mau_du_lieu:
                m["ban_dich"] = None
        for m in mau_du_lieu:
            m["thuat_ngu"] = glos.annotate_terms(m["text"], m.get("ban_dich") or "")

    return {
        "ok": True,
        "mo_hinh": EN_MODEL_NAME,
        "nguon_du_lieu_cuc_bo": COVID_LOCAL_DATASET_DIR,
        "trich_dan_dataset": COVID_CITATION,
        "tong_so_mau": int(len(df)),
        "do_chinh_xac_tong": round(float(df["dung_sai"].mean()) * 100, 2),
        "theo_chu_de": sorted(theo_chu_de, key=lambda x: -x["so_luong"]),
        "mau_du_lieu": mau_du_lieu,
        "dich_kha_dung": dich_kha_dung,
    }


def analyze_reference_dataset(per_category: int = 40, n_topics: int = 6) -> dict:
    """Phân tích mẫu thật từ FakeNewsNet bằng mô hình tiếng Anh + phân cụm chủ đề."""
    df = load_reference_sample(per_category=per_category)
    texts = df["title"].tolist()

    preds = classify_en(texts)
    df["du_doan_ai"] = [p["du_doan"] for p in preds]
    df["do_tin_cay"] = [p["do_tin_cay"] for p in preds]
    df["dung_sai"] = df["du_doan_ai"] == df["nhan_goc"]

    try:
        mlc.record_fake_news_examples(texts, df["nhan_goc"].tolist(), ["en"] * len(texts), dataset_id="fakenewsnet")
        mlc.maybe_retrain_fake_news_classifier(background=True)
    except Exception:
        import traceback
        traceback.print_exc()

    topic_ids, topic_names = cluster_topics(texts, n_topics=n_topics)
    df["chu_de_id"] = topic_ids
    df["chu_de"] = [topic_names[i] for i in topic_ids]

    mau_du_lieu = (
        df.sort_values("do_tin_cay", ascending=False)
        .head(30)[["title", "nguon", "nhan_goc", "du_doan_ai", "do_tin_cay", "dung_sai",
                    "chu_de", "so_luot_chia_se", "url"]]
        .to_dict(orient="records")
    )

    dich_kha_dung = True
    if mau_du_lieu:
        try:
            ban_dich = translate_en_to_vi([m["title"] for m in mau_du_lieu])
            for m, bd in zip(mau_du_lieu, ban_dich):
                m["ban_dich"] = bd
        except ModelUnavailableError:
            dich_kha_dung = False
            for m in mau_du_lieu:
                m["ban_dich"] = None
        for m in mau_du_lieu:
            m["thuat_ngu"] = glos.annotate_terms(m["title"], m.get("ban_dich") or "")

    return {
        "ok": True,
        "mo_hinh": EN_MODEL_NAME,
        "tong_so_mau": int(len(df)),
        "do_chinh_xac_tong": round(float(df["dung_sai"].mean()) * 100, 2),
        "theo_chu_de": _topic_breakdown(df),
        "mau_du_lieu": mau_du_lieu,
        "dich_kha_dung": dich_kha_dung,
    }


def analyze_vietnamese_content(texts: list[str], n_topics: int = 6) -> dict:
    """Phân tích nội dung tiếng Việt (cột 'content' của dữ liệu người dùng) bằng PhoBERT."""
    clean_texts = [str(t).strip() for t in texts if str(t).strip()]
    if not clean_texts:
        return {"ok": False, "loi": "Không có nội dung văn bản để phân tích (cột 'content' trống)."}

    preds = classify_vi(clean_texts)
    topic_ids, topic_names = cluster_topics(clean_texts, n_topics=n_topics)

    df = pd.DataFrame({
        "content": clean_texts,
        "du_doan_ai": [p["du_doan"] for p in preds],
        "do_tin_cay": [p["do_tin_cay"] for p in preds],
        "chu_de_id": topic_ids,
        "chu_de": [topic_names[i] for i in topic_ids],
    })

    theo_chu_de = []
    for cid in sorted(df["chu_de_id"].unique()):
        sub = df[df["chu_de_id"] == cid]
        theo_chu_de.append({
            "chu_de_id": int(cid),
            "ten_chu_de": sub["chu_de"].iloc[0],
            "so_luong": int(len(sub)),
            "ty_le_fake_ai": round(float((sub["du_doan_ai"] == "fake").mean()) * 100, 2),
        })

    mau_du_lieu = (
        df.sort_values("do_tin_cay", ascending=False)
        .head(30)[["content", "du_doan_ai", "do_tin_cay", "chu_de"]]
        .to_dict(orient="records")
    )

    return {
        "ok": True,
        "mo_hinh": VI_MODEL_NAME,
        "tong_so_mau": int(len(df)),
        "ty_le_fake_ai": round(float((df["du_doan_ai"] == "fake").mean()) * 100, 2),
        "theo_chu_de": sorted(theo_chu_de, key=lambda x: -x["so_luong"]),
        "mau_du_lieu": mau_du_lieu,
    }
