"""
glossary.py
===========
Từ điển thuật ngữ song ngữ Anh - Việt về buồng âm vang và tin giả, và hàm nhận diện các thuật ngữ đó trong một đoạn văn
bản để đánh dấu, chú thích cho người đọc.

Danh sách được tổng hợp thủ công, không lấy tự động từ Internet. Muốn bổ sung thuật ngữ thì sửa trong file này.
"""

from __future__ import annotations

import re

GLOSSARY: list[dict] = [
    {"en": "echo chamber", "vi": "buồng âm vang", "giai_thich": "Môi trường thông tin nơi người dùng chủ yếu tiếp xúc quan điểm giống mình, ít gặp ý kiến trái chiều.", "bien_the": ["echo chambers"], "kho_hieu": True},
    {"en": "filter bubble", "vi": "bong bóng lọc thông tin", "giai_thich": "Hiện tượng thuật toán cá nhân hoá chỉ đề xuất nội dung hợp khẩu vị người dùng, thu hẹp dần luồng thông tin họ thấy.", "bien_the": ["filter bubbles"], "kho_hieu": True},
    {"en": "confirmation bias", "vi": "thiên kiến xác nhận", "giai_thich": "Xu hướng tin/tìm kiếm thông tin củng cố niềm tin sẵn có, bỏ qua bằng chứng trái chiều.", "bien_the": [], "kho_hieu": True},
    {"en": "congeniality bias", "vi": "thiên kiến hợp gu", "giai_thich": "Xu hướng ưu tiên tiếp nhận thông tin hợp với quan điểm/sở thích sẵn có.", "bien_the": [], "kho_hieu": True},
    {"en": "cross-cutting exposure", "vi": "tiếp xúc quan điểm trái chiều", "giai_thich": "Mức độ một người tiếp xúc với thông tin/quan điểm khác với lập trường của chính họ.", "bien_the": [], "kho_hieu": True},
    {"en": "fake news", "vi": "tin giả", "giai_thich": "Thông tin sai sự thật được trình bày dưới hình thức tin tức.", "bien_the": [], "kho_hieu": False},
    {"en": "misinformation", "vi": "thông tin sai lệch", "giai_thich": "Thông tin không chính xác, không nhất thiết có chủ đích lừa dối.", "bien_the": [], "kho_hieu": False},
    {"en": "disinformation", "vi": "thông tin sai lệch có chủ đích", "giai_thich": "Thông tin sai được tạo ra/lan truyền một cách CÓ CHỦ Ý nhằm đánh lừa — khác với thông tin sai lệch thông thường (không nhất thiết cố ý).", "bien_the": [], "kho_hieu": True},
    {"en": "fact-check", "vi": "kiểm chứng thông tin", "giai_thich": "Quá trình xác minh tính đúng/sai của 1 thông tin, thường do tổ chức chuyên trách thực hiện (vd Politifact, Snopes).", "bien_the": ["fact check", "fact-checking", "fact-checked"], "kho_hieu": False},
    {"en": "rumor", "vi": "tin đồn", "giai_thich": "Thông tin lan truyền chưa được kiểm chứng rõ đúng/sai tại thời điểm lan truyền.", "bien_the": ["rumour", "rumors", "rumours"], "kho_hieu": False},
    {"en": "viral", "vi": "lan truyền nhanh", "giai_thich": "Nội dung được chia sẻ/lan rộng rất nhanh trên mạng xã hội.", "bien_the": ["virality"], "kho_hieu": False},
    {"en": "retweet", "vi": "chia sẻ lại (đăng lại)", "giai_thich": "Hành động đăng lại nguyên văn bài viết của người khác lên trang cá nhân.", "bien_the": ["retweets", "retweeted"], "kho_hieu": False},
    {"en": "propagation tree", "vi": "cây lan truyền", "giai_thich": "Cấu trúc dạng cây ghi lại chuỗi đăng lại/trả lời của 1 tin, dùng phổ biến trong bộ dữ liệu Twitter15/16, PHEME.", "bien_the": [], "kho_hieu": True},
    {"en": "social network", "vi": "mạng xã hội", "giai_thich": "Nền tảng cho phép người dùng kết nối, chia sẻ nội dung với nhau (Twitter/X, Facebook...).", "bien_the": [], "kho_hieu": False},
    {"en": "community detection", "vi": "phát hiện cộng đồng", "giai_thich": "Bài toán chia đồ thị thành các nhóm (cộng đồng) có liên kết nội bộ dày hơn liên kết ra ngoài.", "bien_the": [], "kho_hieu": True},
    {"en": "louvain", "vi": "thuật toán Louvain", "giai_thich": "Thuật toán phát hiện cộng đồng dựa trên tối ưu hoá độ mô-đun, tốc độ nhanh, hay dùng làm phương pháp đối chứng.", "bien_the": [], "kho_hieu": True},
    {"en": "girvan-newman", "vi": "thuật toán Girvan–Newman", "giai_thich": "Thuật toán phát hiện cộng đồng bằng cách loại bỏ dần các cạnh có độ trung gian cao nhất.", "bien_the": ["girvan newman"], "kho_hieu": True},
    {"en": "betti number", "vi": "số Betti", "giai_thich": "Đại lượng tô pô đếm số \"lỗ hổng\" ở từng chiều của 1 cấu trúc (Betti₀ = số thành phần liên thông, Betti₁ = số chu trình độc lập).", "bien_the": ["betti numbers", "betti_0", "betti_1", "betti₀", "betti₁"], "kho_hieu": True},
    {"en": "path homology", "vi": "đồng điều đường đi", "giai_thich": "Nhánh tô pô đại số nghiên cứu cấu trúc \"lỗ hổng\" của đồ thị CÓ HƯỚNG thông qua các đường đi, mở rộng cho dữ liệu có chiều tương tác (vd ai theo dõi ai).", "bien_the": ["path homologies"], "kho_hieu": True},
    {"en": "topology", "vi": "tô pô (hình học tô pô)", "giai_thich": "Nhánh toán học nghiên cứu tính chất không gian được bảo toàn qua các phép biến dạng liên tục.", "bien_the": ["topological"], "kho_hieu": True},
    {"en": "directed graph", "vi": "đồ thị có hướng", "giai_thich": "Đồ thị mà mỗi cạnh có 1 chiều xác định (vd A theo dõi B khác với B theo dõi A).", "bien_the": ["directed graphs", "digraph"], "kho_hieu": True},
    {"en": "in-degree", "vi": "bậc vào", "giai_thich": "Số cạnh CÓ HƯỚNG đi VÀO 1 đỉnh (vd số người theo dõi/tương tác đến 1 tài khoản).", "bien_the": ["in degree", "indegree"], "kho_hieu": True},
    {"en": "out-degree", "vi": "bậc ra", "giai_thich": "Số cạnh CÓ HƯỚNG đi RA từ 1 đỉnh (vd số tài khoản mà 1 người theo dõi/tương tác tới).", "bien_the": ["out degree", "outdegree"], "kho_hieu": True},
    {"en": "overfitting", "vi": "quá khớp (học vẹt)", "giai_thich": "Mô hình học thuộc luôn cả nhiễu của tập huấn luyện, khiến kết quả trên dữ liệu mới kém đi dù độ chính xác trên tập huấn luyện rất cao.", "bien_the": ["overfit", "overfits"], "kho_hieu": True},
    {"en": "underfitting", "vi": "học chưa đủ", "giai_thich": "Mô hình quá đơn giản/huấn luyện chưa đủ nên học kém cả trên chính tập huấn luyện.", "bien_the": ["underfit", "underfits"], "kho_hieu": True},
    {"en": "neural network", "vi": "mạng nơ-ron", "giai_thich": "Mô hình học máy mô phỏng theo cấu trúc nơ-ron sinh học, gồm nhiều lớp liên kết có trọng số.", "bien_the": ["neural networks"], "kho_hieu": True},
    {"en": "transformer", "vi": "mô hình Transformer", "giai_thich": "Kiến trúc mạng nơ-ron dựa trên cơ chế chú ý, nền tảng của hầu hết mô hình xử lý ngôn ngữ tự nhiên hiện đại (BERT, GPT…).", "bien_the": ["transformers"], "kho_hieu": True},
    {"en": "bert", "vi": "mô hình BERT", "giai_thich": "Mô hình ngôn ngữ nền tảng đã huấn luyện sẵn, dựa trên Transformer, thường được tinh chỉnh cho các bài toán cụ thể.", "bien_the": [], "kho_hieu": True},
    {"en": "roberta", "vi": "mô hình RoBERTa", "giai_thich": "Phiên bản cải tiến của BERT, huấn luyện sẵn trên kho ngữ liệu lớn — EchoScope dùng bản đã tinh chỉnh cho phân loại tin giả tiếng Anh.", "bien_the": [], "kho_hieu": True},
    {"en": "phobert", "vi": "mô hình PhoBERT", "giai_thich": "Mô hình BERT huấn luyện riêng cho tiếng Việt — EchoScope dùng bản đã tinh chỉnh cho phân loại tin giả tiếng Việt.", "bien_the": [], "kho_hieu": True},
    {"en": "pretrained", "vi": "đã huấn luyện sẵn", "giai_thich": "Mô hình đã được huấn luyện từ trước (thường bởi bên khác) trên dữ liệu lớn, chỉ cần tải về để dùng.", "bien_the": ["pre-trained"], "kho_hieu": True},
    {"en": "fine-tuning", "vi": "tinh chỉnh (huấn luyện thêm)", "giai_thich": "Huấn luyện thêm 1 mô hình đã có sẵn trên tập dữ liệu nhỏ hơn, chuyên biệt hơn cho 1 bài toán cụ thể.", "bien_the": ["fine-tune", "fine-tuned", "finetuning"], "kho_hieu": True},
    {"en": "inference", "vi": "suy luận (dự đoán)", "giai_thich": "Dùng 1 mô hình đã huấn luyện để đưa ra dự đoán trên dữ liệu mới — KHÔNG cập nhật lại trọng số mô hình.", "bien_the": [], "kho_hieu": True},
    {"en": "tf-idf", "vi": "trọng số từ theo tần suất (TF-IDF)", "giai_thich": "Cách đánh trọng số 1 từ trong văn bản dựa trên tần suất xuất hiện, giảm trọng số các từ quá phổ biến.", "bien_the": ["tf idf"], "kho_hieu": True},
    {"en": "k-means", "vi": "phân cụm K-Means", "giai_thich": "Thuật toán phân cụm chia dữ liệu thành K nhóm dựa trên khoảng cách tới tâm cụm.", "bien_the": ["kmeans"], "kho_hieu": True},
    {"en": "logistic regression", "vi": "hồi quy logistic", "giai_thich": "Mô hình học máy đơn giản dùng để phân loại nhị phân, dựa trên hàm sigmoid.", "bien_the": [], "kho_hieu": True},
    {"en": "ground truth", "vi": "nhãn thật (dữ liệu đối chiếu)", "giai_thich": "Nhãn/đáp án được xác nhận là đúng trên thực tế, dùng làm chuẩn để đánh giá mô hình.", "bien_the": [], "kho_hieu": True},
    {"en": "proxy label", "vi": "nhãn suy diễn (nhãn thay thế)", "giai_thich": "Nhãn được SUY RA từ quy tắc/chỉ số khác, dùng thay cho nhãn thật khi không có khảo sát hành vi thật.", "bien_the": ["proxy labels"], "kho_hieu": True},
    {"en": "dataset", "vi": "bộ dữ liệu", "giai_thich": "Tập hợp dữ liệu có cấu trúc dùng để phân tích/huấn luyện mô hình.", "bien_the": ["datasets"], "kho_hieu": False},
    {"en": "corpus", "vi": "kho ngữ liệu", "giai_thich": "Tập hợp lớn văn bản dùng để huấn luyện/đánh giá mô hình xử lý ngôn ngữ.", "bien_the": ["corpora"], "kho_hieu": True},
    {"en": "benchmark", "vi": "chuẩn đối chiếu (thước đo so sánh)", "giai_thich": "Bộ dữ liệu/thước đo dùng chung để so sánh hiệu năng giữa các phương pháp khác nhau.", "bien_the": ["benchmarks"], "kho_hieu": True},
    {"en": "baseline", "vi": "phương pháp cơ sở", "giai_thich": "Phương pháp đơn giản, phổ biến dùng làm mốc so sánh với phương pháp mới đề xuất.", "bien_the": ["baselines"], "kho_hieu": True},
    {"en": "accuracy", "vi": "độ chính xác", "giai_thich": "Tỷ lệ dự đoán đúng trên tổng số mẫu.", "bien_the": [], "kho_hieu": False},
    {"en": "crawl", "vi": "thu thập dữ liệu tự động", "giai_thich": "Quá trình tự động tải/thu thập dữ liệu từ các trang mạng (vd nội dung bài báo từ URL).", "bien_the": ["crawling", "crawled", "crawler"], "kho_hieu": False},
    {"en": "api", "vi": "giao diện lập trình ứng dụng (API)", "giai_thich": "Cơ chế cho phép 2 phần mềm giao tiếp với nhau theo quy ước đã định nghĩa sẵn.", "bien_the": ["apis"], "kho_hieu": False},
    {"en": "offline inference", "vi": "suy luận ngoại tuyến", "giai_thich": "Chạy mô hình dự đoán ngay trên máy, không cần gọi qua Internet tới máy chủ bên ngoài.", "bien_the": [], "kho_hieu": True},
]

import json
import os
import threading
from datetime import datetime

_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")
USER_PATH = os.path.join(_DATA_DIR, "glossary_user.json")
IGNORED_PATH = os.path.join(_DATA_DIR, "glossary_ignored.json")
_user_lock = threading.Lock()


def _read(path: str) -> list:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return []


def _write(path: str, data: list) -> None:
    os.makedirs(_DATA_DIR, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def user_terms() -> list[dict]:
    return _read(USER_PATH)


def ignored_terms() -> set:
    return {t.lower() for t in _read(IGNORED_PATH)}


def all_terms() -> list[dict]:
    return GLOSSARY + user_terms()


def _index() -> dict:
    by = {}
    for e in all_terms():
        for surface in [e["en"], *e.get("bien_the", [])]:
            by[surface.lower()] = e
        by[e["vi"].lower()] = e
    return by


def is_known(term: str) -> bool:
    return term.strip().lower() in _index()


_BY_SURFACE: dict[str, dict] = _index()


def _compile_patterns() -> list[tuple[re.Pattern, dict]]:
    """Biên dịch một regex cho mỗi thuật ngữ khó hiểu (kho_hieu=True), gồm cả biến thể. Từ thông dụng như "dataset", "API"
    không được đánh dấu.
    Cụm không dấu khớp theo ranh giới từ (\\b), cụm có dấu tiếng Việt khớp trực tiếp.
    """
    compiled = []
    for entry in all_terms():
        if not entry.get("kho_hieu", True):
            continue
        surfaces = [entry["en"], entry["vi"], *entry.get("bien_the", [])]
        parts = []
        for s in surfaces:
            escaped = re.escape(s)
            has_vi_diacritic = any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -" for ch in s)
            parts.append(escaped if (has_vi_diacritic or " " in s) else rf"\b{escaped}\b")
        pattern = re.compile("|".join(parts), re.IGNORECASE)
        compiled.append((pattern, entry))
    return compiled


_PATTERNS = _compile_patterns()


def _refresh() -> None:
    global _PATTERNS, _BY_SURFACE
    _PATTERNS = _compile_patterns()
    _BY_SURFACE = _index()


def add_user_term(en: str, vi: str, giai_thich: str, nguon: str | None = None) -> dict:
    """Thêm thuật ngữ đã được người dùng duyệt; annotate_terms nhận ra ngay."""
    en, vi = en.strip(), vi.strip()
    if not en or not vi:
        raise ValueError("Cần cả thuật ngữ gốc và bản tiếng Việt.")
    if is_known(en):
        raise ValueError(f"'{en}' đã có trong từ điển.")
    entry = {"en": en, "vi": vi, "giai_thich": giai_thich.strip() or vi, "bien_the": [], "kho_hieu": True,
             "nguon": nguon, "them_luc": datetime.now().isoformat(timespec="seconds"), "nguoi_dung_them": True}
    with _user_lock:
        terms = user_terms()
        terms.append(entry)
        _write(USER_PATH, terms)
        _refresh()
    return entry


def ignore_term(term: str) -> None:
    with _user_lock:
        items = _read(IGNORED_PATH)
        if term.strip().lower() not in {t.lower() for t in items}:
            items.append(term.strip())
            _write(IGNORED_PATH, items)


def annotate_terms(*texts: str) -> list[dict]:
    """
    Quét 1 hoặc nhiều đoạn văn bản (vd bản gốc + bản dịch của cùng 1 bài) tìm
    các thuật ngữ có trong GLOSSARY, trả về danh sách đã khử trùng lặp (theo
    thuật ngữ gốc, không theo từng biến thể), giữ nguyên thứ tự xuất hiện đầu
    tiên. Mỗi phần tử: {"en", "vi", "giai_thich", "tu_tim_thay"} — tu_tim_thay
    là đúng dạng chữ đã xuất hiện trong văn bản (giữ nguyên hoa/thường gốc) để
    frontend đánh dấu (highlight) đúng vị trí.
    """
    found: dict[int, dict] = {}
    for text in texts:
        if not text:
            continue
        for pattern, entry in _PATTERNS:
            m = pattern.search(text)
            if not m:
                continue
            key = id(entry)
            if key not in found:
                found[key] = {
                    "en": entry["en"], "vi": entry["vi"], "giai_thich": entry["giai_thich"],
                    "tu_tim_thay": m.group(0),
                }
    return list(found.values())
