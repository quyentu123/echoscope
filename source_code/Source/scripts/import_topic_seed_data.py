"""
import_topic_seed_data.py
=========================
Nạp dữ liệu có nhãn chủ đề từ các bộ công khai vào kho huấn luyện mô hình phân loại chủ đề.

Chạy thủ công một lần, cần có mạng:
    venv\\Scripts\\python.exe scripts\\import_topic_seed_data.py

Nguồn (trích dẫn và giấy phép ghi ở scripts/seed_data/SOURCES.md sau khi chạy):
  1. vanhai123/vietnamese-news-dataset (Hugging Face): tiếng Việt, 5 chủ đề.
  2. AG News (mhjabreel/CharCnn_Keras, Zhang et al.): tiếng Anh, 4 chủ đề.
  3. BBC News (SetFit/bbc-news, Greene & Cunningham): tiếng Anh, 5 chủ đề.
  4. News Category Dataset (heegyu/news-category-dataset, Rishabh Misra): tiếng Anh, bổ sung các chủ đề Môi trường -
     Thiên tai, Giáo dục, Pháp luật - An ninh.

Chưa dùng VNTC (đóng gói .rar), các bộ chỉ có trên Kaggle (cần khoá API) và tin tự thu thập từ báo điện tử.
"""

from __future__ import annotations

import os
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone

import pandas as pd

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_SCRIPTS_DIR)
sys.path.insert(0, os.path.join(_PROJECT_DIR, "app"))

from core import ml_classifiers as mlc

RAW_DIR = os.path.join(_SCRIPTS_DIR, "seed_data", "raw")
os.makedirs(RAW_DIR, exist_ok=True)
SOURCES_MD_PATH = os.path.join(_SCRIPTS_DIR, "seed_data", "SOURCES.md")
RESULT_MD_PATH = os.path.join(_SCRIPTS_DIR, "seed_data", "RESULT.md")

SEED = 42
MAX_TEXT_CHARS = 500

random.seed(SEED)


def _truncate(text: str) -> str:
    text = str(text).strip()
    return text[:MAX_TEXT_CHARS]


def _cache_csv(url: str, cache_name: str, **read_kwargs) -> pd.DataFrame:
    """Tải 1 lần rồi cache xuống scripts/seed_data/raw/ dưới dạng CSV CHUẨN
    HOÁ (luôn có header, ghi bằng to_csv mặc định) — read_kwargs (vd
    header=None, names=[...] cho AG News gốc không có header) chỉ áp dụng khi
    đọc từ URL gốc lần đầu; đọc lại từ cache sau đó dùng header mặc định, vì
    file cache đã có header chuẩn — dùng lại nguyên read_kwargs cho file cache
    sẽ đọc sai (tưởng dòng header là dữ liệu)."""
    path = os.path.join(RAW_DIR, cache_name)
    if os.path.exists(path):
        return pd.read_csv(path)
    df = pd.read_csv(url, **read_kwargs)
    df.to_csv(path, index=False)
    return df


def _cache_json(url: str, cache_name: str, **read_kwargs) -> pd.DataFrame:
    """Cùng ý tưởng _cache_csv() nhưng cho JSON lines — luôn cache/đọc lại
    với orient='records', lines=True cho nhất quán."""
    path = os.path.join(RAW_DIR, cache_name)
    if os.path.exists(path):
        return pd.read_json(path, lines=True)
    df = pd.read_json(url, **read_kwargs)
    df.to_json(path, orient="records", lines=True)
    return df


VANHAI123_URL = "https://huggingface.co/datasets/vanhai123/vietnamese-news-dataset/resolve/main/news_dataset.csv"
VANHAI123_LABEL_MAP = {
    "giáo dục": "Giáo dục",
    "công nghệ": "Khoa học - Công nghệ",
    "chính trị": "Chính trị - Xã hội",
    "thể thao": "Thể thao",
    "giải trí": "Giải trí",
}


def load_vanhai123() -> list[dict]:
    df = _cache_csv(VANHAI123_URL, "vanhai123_vietnamese_news.csv")
    rows = []
    for _, r in df.iterrows():
        label = VANHAI123_LABEL_MAP.get(str(r["label"]).strip().lower())
        if not label:
            continue
        text = _truncate(r["content"])
        if text:
            rows.append({"text": text, "label": label, "lang": "vi"})
    return rows


AGNEWS_URL = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv"
AGNEWS_LABEL_MAP = {
    1: "Chính trị - Xã hội",
    2: "Thể thao",
    3: "Kinh tế",
    4: "Khoa học - Công nghệ",
}


def load_ag_news() -> list[dict]:
    df = _cache_csv(AGNEWS_URL, "ag_news_train.csv", header=None, names=["class_idx", "title", "description"])
    rows = []
    for _, r in df.iterrows():
        label = AGNEWS_LABEL_MAP.get(int(r["class_idx"]))
        if not label:
            continue
        text = _truncate(f"{r['title']}. {r['description']}")
        if text:
            rows.append({"text": text, "label": label, "lang": "en"})
    return rows


BBC_URL = "https://huggingface.co/datasets/SetFit/bbc-news/resolve/main/bbc-text.csv"
BBC_LABEL_MAP = {
    "business": "Kinh tế",
    "entertainment": "Giải trí",
    "politics": "Chính trị - Xã hội",
    "sport": "Thể thao",
    "tech": "Khoa học - Công nghệ",
}


def load_bbc_news() -> list[dict]:
    df = _cache_csv(BBC_URL, "bbc_news.csv")
    rows = []
    for _, r in df.iterrows():
        label = BBC_LABEL_MAP.get(str(r["category"]).strip().lower())
        if not label:
            continue
        text = _truncate(r["text"])
        if text:
            rows.append({"text": text, "label": label, "lang": "en"})
    return rows


NEWS_CATEGORY_URL = "https://huggingface.co/datasets/heegyu/news-category-dataset/resolve/main/data.json"
NEWS_CATEGORY_LABEL_MAP = {
    "POLITICS": "Chính trị - Xã hội",
    "WORLD NEWS": "Chính trị - Xã hội",
    "CRIME": "Pháp luật - An ninh",
    "ENVIRONMENT": "Môi trường - Thiên tai",
    "GREEN": "Môi trường - Thiên tai",
    "EDUCATION": "Giáo dục",
    "COLLEGE": "Giáo dục",
    "SCIENCE": "Khoa học - Công nghệ",
    "TECH": "Khoa học - Công nghệ",
    "BUSINESS": "Kinh tế",
    "MONEY": "Kinh tế",
    "SPORTS": "Thể thao",
    "ENTERTAINMENT": "Giải trí",
    "WELLNESS": "Sức khoẻ - Y tế",
    "HEALTHY LIVING": "Sức khoẻ - Y tế",
}


def load_news_category() -> list[dict]:
    df = _cache_json(NEWS_CATEGORY_URL, "news_category_dataset.json", lines=True)
    rows = []
    for _, r in df.iterrows():
        label = NEWS_CATEGORY_LABEL_MAP.get(str(r["category"]).strip().upper())
        if not label:
            continue
        text = _truncate(f"{r['headline']}. {r.get('short_description', '')}")
        if text:
            rows.append({"text": text, "label": label, "lang": "en"})
    return rows


SOURCES = [
    {
        "ten": "vanhai123/vietnamese-news-dataset",
        "url": "https://huggingface.co/datasets/vanhai123/vietnamese-news-dataset",
        "giay_phep": "Chỉ dùng cho mục đích học tập/nghiên cứu (non-commercial) — theo README của dataset",
        "loader": load_vanhai123,
    },
    {
        "ten": "AG News (bản CSV Zhang et al., mirror mhjabreel/CharCnn_Keras)",
        "url": "https://github.com/mhjabreel/CharCnn_Keras",
        "giay_phep": "Dùng phổ biến cho nghiên cứu/học thuật — kiểm tra lại điều khoản nếu dùng mục đích khác",
        "loader": load_ag_news,
    },
    {
        "ten": "BBC News dataset (Greene & Cunningham, UCD — mirror SetFit/bbc-news)",
        "url": "https://huggingface.co/datasets/SetFit/bbc-news",
        "giay_phep": "Miễn phí cho mục đích nghiên cứu phi thương mại — yêu cầu trích dẫn tác giả gốc (xem http://mlg.ucd.ie/datasets/bbc.html)",
        "loader": load_bbc_news,
    },
    {
        "ten": "News Category Dataset (Rishabh Misra — mirror heegyu/news-category-dataset)",
        "url": "https://huggingface.co/datasets/heegyu/news-category-dataset",
        "giay_phep": "Kiểm tra lại mục License trên trang phân phối tại thời điểm dùng — bản gốc Kaggle thường ghi CC0",
        "loader": load_news_category,
    },
]


MAX_PER_TOPIC_TOTAL = 400


def balance_rows(rows: list[dict], max_per_topic_total: int, seed: int) -> list[dict]:
    """Khử trùng lặp trên tất cả nguồn rồi giới hạn số dòng của mỗi chủ đề.
    Giữ hết dòng tiếng Việt trước vì ít hơn nhiều so với tiếng Anh, sau đó mới thêm tiếng Anh cho đủ.
    """
    seen_text = set()
    by_topic: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        key = r["text"].strip().lower()
        if key in seen_text:
            continue
        seen_text.add(key)
        by_topic[r["label"]].append(r)

    rng = random.Random(seed)
    out = []
    for label, items in by_topic.items():
        vi_items = [r for r in items if r["lang"] == "vi"]
        en_items = [r for r in items if r["lang"] != "vi"]
        rng.shuffle(en_items)
        combined = vi_items + en_items
        out.extend(combined[:max_per_topic_total])
    return out


def main():
    print(f"[seed] Bắt đầu nạp dữ liệu mồi — thư mục cache: {RAW_DIR}")

    status_before = mlc.get_status()
    print(f"[seed] Trạng thái TRƯỚC khi nạp: {status_before['topic']}")

    source_log = []
    all_rows_by_source: list[tuple[dict, list[dict]]] = []

    for src in SOURCES:
        print(f"[seed] Đang tải/xử lý: {src['ten']} ...")
        try:
            rows = src["loader"]()
        except Exception as e:
            print(f"[seed]   LỖI khi tải '{src['ten']}': {e} — bỏ qua nguồn này.")
            source_log.append({**src, "so_dong_ghi_moi": 0, "theo_chu_de": {}, "loi": str(e)})
            continue
        print(f"[seed]   Tải được {len(rows)} dòng khớp được 1 trong 9 chủ đề EchoScope.")
        all_rows_by_source.append((src, rows))

    combined_rows = [r for _, rows in all_rows_by_source for r in rows]
    balanced = balance_rows(combined_rows, MAX_PER_TOPIC_TOTAL, seed=SEED)
    random.Random(SEED).shuffle(balanced)

    texts = [r["text"] for r in balanced]
    labels = [r["label"] for r in balanced]
    langs = [r["lang"] for r in balanced]
    all_added = mlc.record_topic_examples(texts, labels, langs)
    topic_counts_total = Counter(labels)

    balanced_ids = {id(r) for r in balanced}
    for src, rows in all_rows_by_source:
        kept = [r for r in rows if id(r) in balanced_ids]
        source_log.append({
            **src, "so_dong_khop_nhan": len(rows), "so_dong_ghi_moi": len(kept),
            "theo_chu_de": dict(Counter(r["label"] for r in kept)),
        })

    print(f"[seed] Tổng cộng ghi mới {all_added} dòng vào kho ngữ liệu chủ đề.")
    print("[seed] Huấn luyện lại NGAY (đồng bộ) để đo hiệu quả trước/sau...")
    result = mlc.maybe_retrain_topic_classifier(force=True, background=False)
    status_after = mlc.get_status()
    print(f"[seed] Trạng thái SAU khi nạp + huấn luyện lại: {status_after['topic']}")

    _write_sources_md(source_log)
    _write_result_md(status_before, status_after, source_log, topic_counts_total)
    print(f"[seed] Đã ghi {SOURCES_MD_PATH}")
    print(f"[seed] Đã ghi {RESULT_MD_PATH}")


def _write_sources_md(source_log: list[dict]) -> None:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lines = [
        "# Nguồn dữ liệu mồi ĐÃ DÙNG cho mô hình phân loại chủ đề phụ trợ",
        "",
        f"Ghi tự động bởi `scripts/import_topic_seed_data.py` lúc chạy — {now} (UTC).",
        "",
        "| Nguồn | URL | Giấy phép (tại thời điểm tải) | Ngày tải | Số dòng ghi mới | Theo chủ đề |",
        "|---|---|---|---|---|---|",
    ]
    for s in source_log:
        theo_chu_de = "; ".join(f"{k}: {v}" for k, v in s.get("theo_chu_de", {}).items()) or "—"
        lines.append(
            f"| {s['ten']} | {s['url']} | {s['giay_phep']} | {now[:10]} | "
            f"{s.get('so_dong_ghi_moi', 0)} | {theo_chu_de} |"
        )
    with open(SOURCES_MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _write_result_md(status_before: dict, status_after: dict, source_log: list[dict], topic_counts_total: Counter) -> None:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    tb, ta = status_before["topic"], status_after["topic"]
    lines = [
        "# Kết quả nạp dữ liệu mồi — mô hình phân loại chủ đề phụ trợ",
        "",
        f"Chạy lúc {now} (UTC) bởi `scripts/import_topic_seed_data.py`.",
        "",
        "## Trước / sau",
        "",
        "| | Trước | Sau |",
        "|---|---|---|",
        f"| Đã huấn luyện | {tb['da_huan_luyen']} | {ta['da_huan_luyen']} |",
        f"| Độ chính xác gần nhất | {tb['do_chinh_xac_gan_nhat']} | {ta['do_chinh_xac_gan_nhat']} |",
        f"| Số mẫu huấn luyện lần gần nhất | {tb['so_mau_gan_nhat']} | {ta['so_mau_gan_nhat']} |",
        f"| Số lớp (chủ đề) | {tb['so_lop_gan_nhat']} | {ta['so_lop_gan_nhat']} |",
        f"| Số mẫu hiện có trong kho | {tb['so_mau_hien_co_trong_kho']} | {ta['so_mau_hien_co_trong_kho']} |",
        "",
        "## Số dòng ghi mới theo chủ đề (cộng dồn mọi nguồn, đã khử trùng lặp)",
        "",
        "| Chủ đề | Số dòng ghi mới |",
        "|---|---|",
    ]
    for topic, n in sorted(topic_counts_total.items(), key=lambda x: -x[1]):
        lines.append(f"| {topic} | {n} |")

    lines += [
        "",
        "## Ghi chú",
        "",
        "- Số liệu 'Số mẫu hiện có trong kho' phản ánh TOÀN BỘ kho (kể cả dữ liệu tích luỹ từ trước khi chạy script này,",
        "  vd từ các lần chạy `analyze_dataset()`/dataset tham khảo COVID-19 trước đó) — không chỉ riêng dữ liệu mồi vừa nạp.",
        "- Đánh giá chi tiết theo từng chủ đề (classification_report) — xem log console khi chạy script, hoặc chạy lại",
        "  `python scripts/import_topic_seed_data.py` để tái tạo (có seed cố định nên kết quả lấy mẫu lặp lại được).",
        "- **Bước bắt buộc còn lại theo checklist task spec (không tự động hoá được)**: kiểm tra thủ công 20-30 dòng",
        "  ngẫu nhiên trong `data/ml_topic_corpus.jsonl` để xác nhận nhãn hợp lý bằng mắt trước khi coi bước này hoàn tất.",
    ]
    with open(RESULT_MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
