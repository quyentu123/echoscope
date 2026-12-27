"""
topic_analyzer.py
=================
Phân tích chủ đề và nhận định thật/giả cho file người dùng nạp vào.

  1. Gợi ý cột nội dung, cột người dùng, cột nhãn gốc. Người dùng có thể sửa trước khi chạy.
  2. Phân chủ đề cho mẫu tối đa 40 dòng bằng topic_classifier.py. Bộ từ khoá song ngữ chỉ tạo thẻ liên quan.
  3. Nhận định từng dòng bằng PhoBERT (tiếng Việt) hoặc RoBERTa (tiếng Anh) trong fake_news_ai.py, ngôn ngữ xét theo dòng.
       - Có nhãn gốc: "đúng" khi dự đoán của mô hình khớp nhãn gốc.
       - Không có nhãn gốc: lấy dự đoán của mô hình (real là "đúng", fake là "sai"), chỉ mang tính tham khảo.
  4. Gộp kết quả theo chủ đề để người dùng chọn, rồi lọc giữ các dòng thuộc chủ đề đó.
"""

from __future__ import annotations

import re
from typing import Optional

import numpy as np
import pandas as pd

from . import data_loader as dl
from . import fake_news_ai as fnai
from . import glossary as glos

ModelUnavailableError = fnai.ModelUnavailableError

CATEGORY_KEYWORDS: dict[str, dict[str, list[str]]] = {
    "Chính trị - Xã hội": {
        "vi": [
            "chính trị", "chính phủ", "quốc hội", "bầu cử", "tổng thống", "thủ tướng",
            "đảng", "đảng viên", "biểu tình", "chính sách", "ngoại giao", "bộ trưởng",
            "nghị sĩ", "nhà nước", "luật pháp", "xã hội", "dân chủ", "cử tri",
            "chiến tranh", "quan chức", "nội các", "thượng nghị sĩ", "hạ nghị sĩ",
            "phe cánh tả", "phe cánh hữu", "bảo thủ", "cấp tiến", "nhập cư", "di dân",
            "phân biệt chủng tộc", "quyền phá thai", "kiểm soát súng", "chủ nghĩa dân tuý",
        ],
        "en": [
            "politic", "government", "election", "president", "senate", "senator",
            "congress", "congressman", "congresswoman", "representative", "vote",
            "voter", "policy", "protest", "democrat", "republican", "minister",
            "diplomat", "war", "military", "campaign", "parliament", "law",
            "lawmaker", "governor", "legislat", "partisan", "left-wing", "right-wing",
            "liberal", "conservative", "immigrat", "abortion", "gun control",
            "supreme court", "impeach", "ballot", "primary election", "gop", "gerrymander",
        ],
    },
    "Kinh tế": {
        "vi": [
            "kinh tế", "tài chính", "chứng khoán", "lạm phát", "ngân hàng", "doanh nghiệp",
            "thị trường", "giá vàng", "xuất khẩu", "nhập khẩu", "gdp", "đầu tư",
            "lãi suất", "thuế", "tiền tệ", "cổ phiếu", "kinh doanh", "thương mại",
            "việc làm", "thất nghiệp", "tỷ giá", "ngân sách", "nợ công", "suy thoái",
        ],
        "en": [
            "economy", "economic", "financ", "stock market", "inflation", "bank",
            "business", "market", "gold price", "export", "import", "gdp", "invest",
            "interest rate", "tax", "currency", "shares", "trade deal", "recession",
            "unemployment", "job market", "budget deficit", "wall street", "trading",
        ],
    },
    "Giải trí": {
        "vi": [
            "giải trí", "ca sĩ", "diễn viên", "showbiz", "phim", "âm nhạc", "nghệ sĩ",
            "scandal", "người mẫu", "hoa hậu", "concert", "mv", "gameshow", "idol",
            "sao hạng a", "người nổi tiếng", "phim điện ảnh", "truyền hình thực tế",
        ],
        "en": [
            "entertain", "celebrit", "actor", "actress", "movie", "music", "singer",
            "hollywood", "scandal", "model", "reality tv", "album", "gossip",
            "red carpet", "box office", "grammy", "oscar", "influencer", "tv show",
        ],
    },
    "Sức khoẻ - Y tế": {
        "vi": [
            "sức khoẻ", "sức khỏe", "y tế", "bệnh viện", "vắc xin", "vắc-xin", "dịch bệnh",
            "covid", "corona", "cô vít", "cô-vít", "sars-cov-2", "ncov", "2019-ncov",
            "bác sĩ", "thuốc", "virus", "điều trị", "sức đề kháng", "bệnh nhân",
            "phẫu thuật", "ung thư", "tiêm chủng", "dịch tễ", "bảo hiểm y tế",
        ],
        "en": [
            "health", "hospital", "vaccine", "vaccination", "covid", "corona",
            "sars-cov-2", "ncov", "2019-ncov", "pandemic", "doctor",
            "medicine", "virus", "treatment", "disease", "outbreak", "medical", "patient",
            "surgery", "cancer", "mental health", "healthcare", "epidemic", "clinic",
        ],
    },
    "Khoa học - Công nghệ": {
        "vi": [
            "công nghệ", "khoa học", "trí tuệ nhân tạo", "smartphone", "internet",
            "vũ trụ", "nghiên cứu", "phần mềm", "ứng dụng", "robot", "vệ tinh",
            "máy tính", "mạng xã hội", "dữ liệu", "an ninh mạng", "khám phá khoa học",
        ],
        "en": [
            "technology", "science", "artificial intelligence", "smartphone",
            "internet", "space", "research", "software", "app", "robot", "satellite",
            "computer", "social media platform", "cybersecurity", "startup", "gadget",
            "nasa", "spacex", "scientist", "discovery", "algorithm",
        ],
    },
    "Giáo dục": {
        "vi": [
            "giáo dục", "học sinh", "sinh viên", "trường học", "đại học", "thi cử",
            "giáo viên", "tuyển sinh", "sách giáo khoa", "học phí", "chương trình học",
        ],
        "en": [
            "education", "student", "school", "university", "exam", "teacher",
            "college", "curriculum", "tuition", "classroom", "campus", "academic",
        ],
    },
    "Thể thao": {
        "vi": [
            "thể thao", "bóng đá", "cầu thủ", "world cup", "giải đấu", "huấn luyện viên",
            "olympic", "vận động viên", "trận đấu", "vô địch", "đội tuyển", "bóng rổ",
        ],
        "en": [
            "sport", "football", "soccer", "player", "world cup", "tournament", "coach",
            "olympic", "athlete", "match", "championship", "nba", "nfl", "basketball",
            "baseball", "referee", "stadium",
        ],
    },
    "Pháp luật - An ninh": {
        "vi": [
            "pháp luật", "công an", "cảnh sát", "tội phạm", "vụ án", "toà án", "bắt giữ",
            "an ninh", "khởi tố", "buôn lậu", "ma tuý", "khủng bố", "điều tra", "xét xử",
            "bản án", "phạm tội", "súng đạn", "bạo lực",
        ],
        "en": [
            "crime", "criminal", "police", "court", "arrest", "lawsuit", "security",
            "trial", "smuggl", "drug", "investigat", "terroris", "verdict", "shooting",
            "violence", "sentenc", "fbi", "prosecut", "indict",
        ],
    },
    "Môi trường - Thiên tai": {
        "vi": [
            "môi trường", "thiên tai", "bão", "lũ lụt", "biến đổi khí hậu", "động đất",
            "hạn hán", "ô nhiễm", "cháy rừng", "sóng thần", "khí hậu", "rác thải",
            "năng lượng tái tạo", "khí thải",
        ],
        "en": [
            "environment", "disaster", "storm", "flood", "climate change", "earthquake",
            "drought", "pollution", "wildfire", "tsunami", "climate", "hurricane",
            "carbon emission", "renewable energy", "global warming",
        ],
    },
}

OTHER_TOPIC = "Khác"

_VI_DIACRITIC_RE = re.compile(
    "[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)
_ALPHA_RE = re.compile(r"[a-zA-Zàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", re.IGNORECASE)


def detect_language(text: str) -> str:
    """Heuristic MỨC dòng: tỉ lệ ký tự có dấu tiếng Việt trên tổng ký tự chữ cái."""
    if not text:
        return "en"
    n_alpha = len(_ALPHA_RE.findall(text))
    if n_alpha == 0:
        return "en"
    n_vi = len(_VI_DIACRITIC_RE.findall(text))
    return "vi" if (n_vi / n_alpha) > 0.02 else "en"


def _compile_keyword_patterns() -> dict:
    """
    Biên dịch sẵn 1 regex theo từng ngôn ngữ cho mỗi chủ đề — khớp theo ranh
    Giới từ (\\b) cho từ khoá 1 từ (tránh khớp nhầm chuỗi con, vd từ khoá "ai"
    không được khớp vào giữa "hair"/"main"), còn cụm nhiều từ (có dấu cách,
    vd "world cup") thì khớp nguyên cụm. Biên dịch 1 lần khi import module,
    không phải mỗi lần gọi categorize_texts().
    """
    compiled = {}
    for topic, kw_by_lang in CATEGORY_KEYWORDS.items():
        compiled[topic] = {}
        for lang, keywords in kw_by_lang.items():
            parts = []
            for kw in keywords:
                escaped = re.escape(kw)
                if " " in kw or lang == "vi":
                    parts.append(escaped)
                else:
                    parts.append(rf"\b{escaped}\w*")
            compiled[topic][lang] = re.compile("|".join(parts), re.IGNORECASE) if parts else None
    return compiled


_KEYWORD_PATTERNS = _compile_keyword_patterns()

_TAG_CANONICAL = {
    "covid": "covid-19", "covid19": "covid-19", "covid-19": "covid-19",
    "corona": "covid-19", "coronavirus": "covid-19", "corona virus": "covid-19",
    "sars-cov-2": "covid-19", "sars cov 2": "covid-19",
    "ncov": "covid-19", "2019-ncov": "covid-19",
    "cô vít": "covid-19", "cô-vít": "covid-19",
}


def categorize_texts(texts: list[str], langs: list[str]) -> tuple[list[str], list[str], list[list[str]], list[str]]:
    """Phân loại chủ đề bằng zero-shot; từ khóa chỉ tạo tag hiển thị."""
    tags_all = []
    for text, lang in zip(texts, langs):
        best_topic, best_score, best_matches = OTHER_TOPIC, 0, []
        for topic, pattern_by_lang in _KEYWORD_PATTERNS.items():
            pattern = pattern_by_lang.get(lang)
            if pattern is None:
                continue
            matches = pattern.findall(text)
            if len(matches) > best_score:
                best_topic, best_score, best_matches = topic, len(matches), matches
        seen, tags = set(), []
        for m in best_matches:
            key = _TAG_CANONICAL.get(m.lower(), m.lower())
            if key not in seen:
                seen.add(key)
                tags.append(key)
            if len(tags) >= 4:
                break
        tags_all.append(tags)

    from . import topic_classifier as tc

    predictions = tc.classify_topics(texts, langs)
    topics = [prediction["chu_de"] or OTHER_TOPIC for prediction in predictions]
    method = "zero_shot" if tc.current_topic_model()["la_zero_shot"] else "mo_hinh_chon"
    return topics, langs, tags_all, [method] * len(texts)


_USER_COL_HINTS = ["user", "author", "source", "handle", "username", "nguoi_dung", "tac_gia"]
_LABEL_VALUES = {"fake", "real", "thật", "that", "giả", "gia", "true", "false", "0", "1"}
_URL_COL_HINTS = ["url", "link", "duong_dan"]

_MIN_USER_COL_FILL_RATIO = 0.3

_MIN_AVG_CHARS = 25
_MIN_AVG_WORDS = 4


def detect_columns(df: pd.DataFrame) -> dict:
    """Gợi ý cột nội dung, cột người dùng và cột nhãn gốc từ file thô.
    cot_noi_dung = None nếu không có cột nào đủ giống văn bản, khi đó giao diện sẽ cảnh báo.
    """
    text_col, user_col, label_col = None, None, None

    best_len = -1
    for col in df.columns:
        if not (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col])):
            continue
        as_str = df[col].fillna("").astype(str)
        avg_len = as_str.str.len().mean()
        avg_words = as_str.str.split().str.len().mean()
        if not avg_len or avg_len < _MIN_AVG_CHARS or not avg_words or avg_words < _MIN_AVG_WORDS:
            continue
        if avg_len > best_len:
            best_len, text_col = avg_len, col

    n_rows = len(df)
    for col in df.columns:
        if col == text_col:
            continue
        low = str(col).lower()
        if not any(h in low for h in _USER_COL_HINTS):
            continue
        non_null_ratio = (df[col].notna().mean() if n_rows else 0.0)
        n_unique = df[col].nunique(dropna=True)
        if non_null_ratio < _MIN_USER_COL_FILL_RATIO or n_unique <= 1:
            continue
        user_col = col
        break

    for col in df.columns:
        if col in (text_col, user_col):
            continue
        vals = set(df[col].fillna("").astype(str).str.strip().str.lower().unique()[:10])
        if vals and vals.issubset(_LABEL_VALUES):
            label_col = col
            break

    url_col = None
    for col in df.columns:
        if col in (text_col, user_col, label_col):
            continue
        low = str(col).lower()
        if any(h in low for h in _URL_COL_HINTS):
            url_col = col
            break

    result = {"cot_noi_dung": text_col, "cot_nguoi_dung": user_col, "cot_nhan_goc": label_col, "cot_url": url_col}
    if text_col is None:
        result["ly_do_khong_co_noi_dung"] = _explain_missing_text_column(df)
    return result


_PROPAGATION_TREE_COLS = {"source", "target", "relation", "event_id", "timestamp"}


def _explain_missing_text_column(df: pd.DataFrame) -> str:
    """Giải thích vì sao không tìm được cột nội dung: do bộ dữ liệu không công bố văn bản, hay do file không có cột văn bản
    dài.
    """
    cols_lower = {str(c).lower() for c in df.columns}
    if len(cols_lower & _PROPAGATION_TREE_COLS) >= 3:
        return (
            "Cấu trúc cột (source/target/relation/event_id/timestamp) cho thấy đây là bộ dữ liệu dạng "
            "CÂY LAN TRUYỀN (propagation tree) — kiểu dữ liệu phổ biến trong nghiên cứu phát hiện tin "
            "đồn như Twitter15/Twitter16 hay PHEME bản cây: chỉ ghi lại ai retweet/reply cho ai theo ID, "
            "KHÔNG kèm nội dung bài đăng gốc vì chính sách Twitter/X không cho phép phân phối lại văn bản "
            "tweet. Vì vậy không có gì để phân loại chủ đề — đây LÀ GIỚI HẠN CỦA CHÍNH DATASET, không "
            "phải lỗi của AI. Muốn phân loại chủ đề, cần 1 dataset khác có sẵn cột nội dung thật (vd "
            "VFND, hoặc bản FakeNewsNet có cột tiêu đề — xem khung dataset tham khảo)."
        )
    return "Không tìm thấy cột nào đủ giống văn bản thật (câu/đoạn văn dài) trong dữ liệu này."


MAX_ROWS_FOR_TOPIC_SCAN = 50_000


def classify_texts_by_language(texts: list[str], langs: list[str], ket_hop: bool = True) -> tuple[list, list]:
    """Chạy đúng model theo ngôn ngữ từng câu (PhoBERT cho vi, RoBERTa cho en),
    gộp kết quả lại đúng thứ tự ban đầu. Dùng chung cho cả lúc phân tích lẫn
    lúc cần chấm bổ sung các dòng ngoài mẫu (xem evaluate_unclassified_rows)."""
    du_doan: list = [None] * len(texts)
    do_tin_cay: list = [None] * len(texts)
    for lang, classify_fn in (("vi", fnai.classify_vi), ("en", fnai.classify_en)):
        idxs = [i for i, l in enumerate(langs) if l == lang]
        if not idxs:
            continue
        preds = classify_fn([texts[i] for i in idxs])
        for i, p in zip(idxs, preds):
            du_doan[i] = p["du_doan"]
            do_tin_cay[i] = p["do_tin_cay"]
    if ket_hop:
        try:
            from . import ml_classifiers as mlc
            if mlc.stack_enabled():
                du_doan, do_tin_cay = mlc.stack_combine(list(texts), du_doan, do_tin_cay)
        except Exception:
            import traceback
            traceback.print_exc()
    return du_doan, do_tin_cay


def _verdict_from_prediction(prediction: str, nhan_goc: Optional[str]) -> str:
    """đúng/sai = khớp nhãn gốc nếu có; không thì coi 'real' là phán đoán 'đúng'."""
    correct = (prediction == nhan_goc) if nhan_goc is not None else (prediction == "real")
    return "đúng" if correct else "sai"


def _derive_title(text: str, max_len: int = 100) -> str:
    """Tách 'tiêu đề' ngắn từ đoạn văn bản — cắt tại dấu câu kết thúc câu đầu
    tiên nếu hợp lý, không thì cắt cứng theo độ dài."""
    text = text.strip()
    for sep in (". ", "! ", "? ", "\n"):
        idx = text.find(sep)
        if 15 <= idx <= max_len:
            return text[: idx + 1].strip()
    return text[:max_len].strip() + ("…" if len(text) > max_len else "")


MAX_AI_TOPIC_SAMPLE = 200


def analyze_dataset(
    df: pd.DataFrame,
    text_col: str,
    user_col: Optional[str] = None,
    label_col: Optional[str] = None,
    url_col: Optional[str] = None,
    sample_size: int = 300,
    seed: int = 42,
    dataset_id: Optional[str] = None,
    on_step=None,
) -> dict:
    """Phân tích một mẫu dữ liệu; chủ đề chỉ được gán bằng zero-shot NLI.
    on_step(i): báo tiến độ — 0 phân loại chủ đề, 1 kiểm tra thật/giả, 2 tổng hợp."""
    step = on_step or (lambda i: None)
    if text_col not in df.columns:
        return {"ok": False, "loi": f"Không tìm thấy cột nội dung '{text_col}' trong file."}

    work = df.copy()
    work["__text__"] = work[text_col].fillna("").astype(str).str.strip()
    work = work[work["__text__"] != ""]
    if work.empty:
        return {"ok": False, "loi": f"Cột '{text_col}' không có nội dung văn bản nào để phân tích."}
    tong_so_dong_nguon = len(work)

    avg_words_in_col = work["__text__"].str.split().str.len().mean()
    noi_dung_giong_id = bool(avg_words_in_col is not None and avg_words_in_col < _MIN_AVG_WORDS)

    if len(work) > MAX_ROWS_FOR_TOPIC_SCAN:
        work = work.sample(n=MAX_ROWS_FOR_TOPIC_SCAN, random_state=seed)
    work = work.reset_index(drop=False).rename(columns={"index": "__orig_idx__"})
    sample_size = max(1, min(sample_size, MAX_AI_TOPIC_SAMPLE))
    from . import topic_classifier as tc
    model_info = tc.current_topic_model()
    if model_info["la_zero_shot"] and len(work) > sample_size:
        work = work.sample(n=sample_size, random_state=seed).sort_index()
    work = work.reset_index(drop=True)

    co_nhan_goc = bool(label_col and label_col in df.columns)
    if co_nhan_goc:
        work["__nhan_goc__"] = dl.normalize_fake_real(work[label_col])

    try:
        goc_col = next((c for c in ("chu_de", "topic") if c in work.columns and c != text_col), None)
        if goc_col:
            from . import topic_classifier as tcls
            if tcls.record_topic_samples(work["__text__"].tolist()[:5000], work[goc_col].astype(str).tolist()[:5000],
                                         "dataset", dataset_id):
                tcls.retrain_topic_model_async()
    except Exception:
        import traceback
        traceback.print_exc()

    step(0)
    texts_all = work["__text__"].tolist()
    langs_all = [detect_language(t) for t in texts_all]
    topics_all, _, tags_all, nguon_chu_de_all = categorize_texts(texts_all, langs_all)
    work["chu_de"] = topics_all
    work["ngon_ngu"] = langs_all
    work["tags"] = tags_all
    work["chu_de_nguon"] = nguon_chu_de_all

    step(1)
    sample = work.sample(n=min(sample_size, len(work)), random_state=seed) if len(work) > sample_size else work

    du_doan, do_tin_cay = classify_texts_by_language(sample["__text__"].tolist(), sample["ngon_ngu"].tolist())
    sample = sample.copy()
    sample["du_doan_ai"] = du_doan
    sample["ai_verdict"] = [
        _verdict_from_prediction(p, ng if co_nhan_goc else None)
        for p, ng in zip(du_doan, sample["__nhan_goc__"] if co_nhan_goc else [None] * len(sample))
    ]
    sample["do_tin_cay"] = do_tin_cay

    sample["chu_de_phuong_phap"] = sample["chu_de_nguon"]

    work = work.merge(
        sample[["__orig_idx__", "ai_verdict", "do_tin_cay", "du_doan_ai", "chu_de", "chu_de_phuong_phap"]],
        on="__orig_idx__", how="left", suffixes=("", "_sample"),
    )
    work["chu_de"] = work["chu_de_sample"].fillna(work["chu_de"])
    work["chu_de_phuong_phap"] = work["chu_de_phuong_phap"].fillna(work["chu_de_nguon"])
    work = work.drop(columns=["chu_de_sample"])

    try:
        if co_nhan_goc:
            from . import ml_classifiers as mlc
            mlc.record_fake_news_examples(
                sample["__text__"].tolist(), sample["__nhan_goc__"].tolist(), sample["ngon_ngu"].tolist(),
                dataset_id=dataset_id,
            )
            mlc.maybe_retrain_fake_news_classifier(background=True)
    except Exception:
        import traceback
        traceback.print_exc()

    text_user_counts = None
    if user_col and user_col in df.columns:
        work[user_col] = df.loc[work["__orig_idx__"], user_col].values
        text_user_counts = work.groupby("__text__")[user_col].nunique()

    step(2)
    theo_chu_de = []
    for topic in sorted(work["chu_de"].unique(), key=lambda t: -int((work["chu_de"] == t).sum())):
        sub_full = work[work["chu_de"] == topic]
        sub_sampled = sub_full[sub_full["ai_verdict"].notna()]
        entry = {
            "chu_de": topic,
            "so_luong": int(len(sub_full)),
            "so_luong_da_cham": int(len(sub_sampled)),
            "ty_le_dung": round(float((sub_sampled["ai_verdict"] == "đúng").mean()) * 100, 1) if len(sub_sampled) else None,
            "ty_le_sai": round(float((sub_sampled["ai_verdict"] == "sai").mean()) * 100, 1) if len(sub_sampled) else None,
            "do_de_xac_dinh": round(float(sub_sampled["do_tin_cay"].astype(float).mean()) * 100, 1) if len(sub_sampled) else None,
            "ngon_ngu_chinh": sub_full["ngon_ngu"].mode().iat[0] if not sub_full.empty else "en",
        }
        if user_col and user_col in df.columns:
            entry["so_nguoi_dung"] = int(df.loc[sub_full["__orig_idx__"], user_col].nunique())

        chi_tiet = []
        for _, row in sub_sampled.iterrows():
            item = {
                "idx": int(row["__orig_idx__"]),
                "tieu_de": _derive_title(row["__text__"]),
                "noi_dung": row["__text__"],
                "ngon_ngu": row["ngon_ngu"],
                "tags": row["tags"],
                "du_doan_ai": row["du_doan_ai"],
                "ai_verdict": row["ai_verdict"],
                "do_tin_cay": round(float(row["do_tin_cay"]), 4) if pd.notna(row["do_tin_cay"]) else None,
                "nhan_goc": (("giả" if row["__nhan_goc__"] == "fake" else "thật") if co_nhan_goc else None),
                "chu_de_phuong_phap": row["chu_de_phuong_phap"],
                "chu_de_nguon": row["chu_de_nguon"],
            }
            if user_col and user_col in df.columns:
                item["nguoi_dung"] = str(df.loc[row["__orig_idx__"], user_col])
                item["so_luot_tuong_tac"] = int(text_user_counts.get(row["__text__"], 1))
            if url_col and url_col in df.columns:
                url_val = df.loc[row["__orig_idx__"], url_col]
                item["url"] = str(url_val).strip() if pd.notna(url_val) and str(url_val).strip() else None
            chi_tiet.append(item)
        for i, item in enumerate(chi_tiet, start=1):
            item["stt"] = i
        entry["chi_tiet"] = chi_tiet

        theo_chu_de.append(entry)

    for entry in theo_chu_de:
        for item in entry["chi_tiet"]:
            item["ban_dich"] = None
            item["thuat_ngu"] = glos.annotate_terms(item["noi_dung"])

    ket_qua_dong = [
        {
            "idx": int(row["__orig_idx__"]),
            "chu_de": row["chu_de"],
            "ngon_ngu": row["ngon_ngu"],
            "ai_verdict": row["ai_verdict"] if pd.notna(row["ai_verdict"]) else None,
            "do_tin_cay": round(float(row["do_tin_cay"]), 4) if pd.notna(row["do_tin_cay"]) else None,
            "trich_doan": row["__text__"][:160],
        }
        for _, row in work.iterrows()
    ]

    ty_le_khac = round(float((work["chu_de"] == OTHER_TOPIC).mean()) * 100, 1)

    return {
        "ok": True,
        "co_nhan_goc": co_nhan_goc,
        "tong_so_dong_nguon": int(tong_so_dong_nguon),
        "tong_so_dong_phan_tich": int(len(work)),
        "tong_so_dong_da_cham_ai": int(len(sample)),
        "ty_le_chu_de_khac": ty_le_khac,
        "ty_le_khong_khop_tu_khoa": ty_le_khac,
        "noi_dung_giong_id_khong_phai_van_ban": noi_dung_giong_id,
        "canh_bao_ai_topic": None,
        "mo_hinh_chu_de": model_info["ten"],
        "theo_chu_de": theo_chu_de,
        "ket_qua_dong": ket_qua_dong,
    }


def evaluate_unclassified_rows(
    source_df: pd.DataFrame,
    rows: list[dict],
    text_col: str,
    label_col: Optional[str] = None,
) -> None:
    """
    Chấm đúng/sai bổ sung cho các dòng chưa có ai_verdict (nằm ngoài mẫu lúc
    analyze_dataset() chạy) — gọi khi người dùng đã chọn giữ 1/nhiều chủ đề
    và bật "chỉ giữ dòng đúng": lúc này tập cần chấm thường nhỏ hơn nhiều so
    với toàn bộ dataset (chỉ các dòng thuộc (các) chủ đề đã chọn), nên chấm
    đầy đủ thay vì chỉ dựa vào mẫu là khả thi. Sửa trực tiếp (in-place) từng
    dict trong `rows` (thêm/ghi đè "ai_verdict", "do_tin_cay").
    """
    todo = [r for r in rows if r.get("ai_verdict") is None]
    if not todo:
        return
    idxs = [r["idx"] for r in todo]
    texts = source_df.loc[idxs, text_col].fillna("").astype(str).tolist()
    langs = [r.get("ngon_ngu") or detect_language(t) for r, t in zip(todo, texts)]
    du_doan, do_tin_cay = classify_texts_by_language(texts, langs)

    nhan_goc_list = None
    if label_col and label_col in source_df.columns:
        nhan_goc_list = dl.normalize_fake_real(source_df.loc[idxs, label_col]).tolist()

    for i, r in enumerate(todo):
        nhan_goc = nhan_goc_list[i] if nhan_goc_list is not None else None
        r["ai_verdict"] = _verdict_from_prediction(du_doan[i], nhan_goc)
        r["do_tin_cay"] = do_tin_cay[i]