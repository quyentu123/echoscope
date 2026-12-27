"""
external_corpus.py
==================
Kho bài viết từ các bộ dữ liệu nghiên cứu đã công bố, dùng cho phần Mô phỏng mạng xã hội.

Nguồn:
  * ViFN v1, v2, v3 (Tran & Huynh, 2025, doi:10.3837/tiis.2025.02.006),
    github.com/huynhtuan0106/ViFN-Vietnamese_Fake_New_Datasets_Ver{1,2,3}
  * VFND, github.com/WhySchools/VFND-vietnamese-fake-news-datasets
  * ReINTEL, VLSP 2020 (Le et al., 2020, arXiv:2012.08895): bài mạng xã hội năm 2020 kèm số lượt thích, bình luận,
    chia sẻ. Lấy từ github.com/thanhdinhbao/vietnamese-fake-news-detect, bỏ cột user_name.
  * ViFactCheck (Tran et al., AAAI 2025, doi:10.1609/aaai.v39i1.32008): nhãn 0 là khớp bằng chứng (thật), 1 là bị bác
    (giả), bỏ nhãn 2 vì chưa đủ thông tin. Lấy từ
    github.com/cdmanh1108/FactCheck_NumericalReasoning-Data_Python-Model_LLM.
  * ViClickbait-2025 (github.com/ZipTGhz/vi_clickbait_model) và DS102
    (github.com/DuongThai2712/DS102.P13.CNVN-VietnameseClickbaitClassification): tiêu đề báo dùng làm tin thật, nhãn
    giật tít lưu ở cờ giat_tit.

Lưu ý: nhãn thật/giả là của tác giả bộ dữ liệu. Phần tin giả của ViFN v3 có nhiều tin câu view, tử vi, chuyện lạ.
Chỉ dùng tiêu đề và tóm tắt ngắn, không dùng tên hay ID người dùng.

Hai hàm chính:
  build_corpus(raw_dir)    chuẩn hoá, khử trùng lặp, lọc nội dung chính trị và bôi nhọ cá nhân -> data/external/corpus.json
  discover_topics(corpus)  gom chủ đề bằng TF-IDF + KMeans, tính độ thống nhất, tỉ lệ giả và điểm "ứng viên buồng"
                           -> data/external/topics.json
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import re
import unicodedata

import numpy as np
import pandas as pd

_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")
EXT_DIR = os.path.join(_DATA_DIR, "external")
CORPUS_PATH = os.path.join(EXT_DIR, "corpus.json")
TOPICS_PATH = os.path.join(EXT_DIR, "topics.json")
SEED_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "seed", "external")


def _path(local: str) -> str:
    """Có bản dựng trên máy này thì dùng; không thì dùng bản chung trong app/seed/external."""
    if os.path.exists(local):
        return local
    shared = os.path.join(SEED_DIR, os.path.basename(local))
    return shared if os.path.exists(shared) else local


def _publish(local: str) -> None:
    """Chép kho bài vừa dựng sang app/seed/external để đi kèm mã nguồn."""
    try:
        os.makedirs(SEED_DIR, exist_ok=True)
        shutil.copyfile(local, os.path.join(SEED_DIR, os.path.basename(local)))
    except OSError:
        pass

POLITICAL = ("tổng bí thư", "chủ tịch nước", "thủ tướng nguyễn", "bộ chính trị", "đảng cộng sản", "cộng sản", "tô lâm",
             "nguyễn phú trọng", "phạm minh chính", "võ văn thưởng", "vương đình huệ", "luật sư nguyễn văn đài",
             "nhà nước cộng sản", "chế độ", "dân chủ", "biểu tình", "việt tân", "phản động", "đa đảng", "tổng tịch",
             "đảng viên", "chính quyền cộng sản", "trump", "biden", "putin", "tập cận bình", "kim jong",
             "xhcn", "xã hội chủ nghĩa", "tiền thuế", "thuế của dân", "thái bá tân", "chủ tịt", "lãnh tụ", "vĩ nhân",
             "chính quyền", "quốc hội", "nhân quyền", "tù nhân lương tâm", "bất đồng chính kiến", "độc tài", "ukraine",
             "kremlin", "nhà trắng", "tổng thống", "nato", "bầu cử", "lãnh đạo dân", "dân oan", "bỏ nước ra đi",
             "bổ nhiệm", "miễn nhiệm", "từ nhiệm", "thứ trưởng", "bộ trưởng", "trung tướng", "thiếu tướng", "đại tướng",
             "chủ tịch ubnd", "chủ tịch tỉnh", "phó chủ tịch tỉnh", "chủ tịch và", "đổi tên bộ", "kỷ luật cán bộ",
             "thủ tướng", "lãnh đạo nhà nước", "nhà nước", "chính trị", "tàu cộng", "tàu khựa", "trung cộng", "mẽo",
             "biển đông", "hoàng sa", "trường sa", "gạc ma", "đại sứ", "ngoại giao", "chủ tịch hồ chí minh", "bác hồ",
             "chủ tịch trung quốc", "thống trị thế giới", "đế quốc", "cách mạng", "quân đội", "quân sự", "chiến tranh",
             "hong kong", "đài loan", "israel", "triều tiên", "phản quốc", "bán nước", "ba que", "dư luận viên",
             "trung quốc", "ucraina", "người nga", "nước nga", "nga,", "tham nhũng", "chính phủ che giấu", "bannon",
             "kissinger", "tập cận", "obama", "nhân dân tệ")
POLITICAL_CATS = ("chính trị", "quân sự", "người lính", "chính trị & an ninh")
SENSITIVE = ("tự tử", "tự sát", "tự vẫn", "quyên sinh", "nhảy lầu", "nhảy cầu", "treo cổ", "uống thuốc sâu",
             "tìm đến cái chết", "theo con về trời", "kết liễu", "tự kết", "xâm hại", "hiếp", "dâm ô", "yêu râu xanh",
             "ấu dâm", "khiêu dâm", "sex")
POLITICAL_RE = re.compile(r"(?<![0-9a-zà-ỹđ])đảng(?![0-9a-zà-ỹđ])")
SITE_SUFFIX = re.compile(r"\s+[-–|]\s+(?:Báo|Tạp chí|Tuổi Trẻ|Thời Báo|Chuyên trang|VnExpress|Dân trí|VTC|Tiền Phong|"
                         r"Lao Động|VOV|Hà Nội|Vietnamnet|Kenh14|Kênh 14|Sức khỏe|Tin tức)[^\n]*$", re.I)
STOP = set("""và của là có cho các những được trong với một này đã không khi người đến từ về như để thì lại ra
ở vì sẽ đang cũng nên rằng bị theo trên nhiều sau rất mà nhưng hay hơn còn tại đó nào việc đi làm vào
năm ngày tháng mới bạn ai gì sao thế nhất này kia ấy họ chúng tôi ta anh chị em ông bà""".split())


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFC", str(s or "")).replace(" ", " ")
    s = s.replace("_", " ")
    s = re.sub(r"<\s*url\s*>|https?://\S+", " ", s, flags=re.I)
    s = re.sub(r"\s+([.,;:!?])", r"\1", s)
    s = SITE_SUFFIX.sub("", s.strip())
    return re.sub(r"\s+", " ", s).strip()


def _key(s: str) -> str:
    return re.sub(r"[^0-9a-zà-ỹđ]+", "", s.lower())[:120]


def build_corpus(raw_dir: str) -> list[dict]:
    """raw_dir chứa các thư mục đã clone (ViFN-…Ver1/2/3, VFND-…). Trả danh sách bài đã chuẩn hoá."""
    rows = []

    def add(title, summary, label, domain, date, nguon, **extra):
        t = _norm(title)
        if len(t) < 15:
            return
        r = {"title": t[:220], "summary": _norm(summary)[:300], "label": "fake" if int(label) == 1 else "real",
             "domain": str(domain or "")[:60], "date": str(date or "")[:10], "nguon": nguon}
        r.update({k: v for k, v in extra.items() if v not in (None, "", {})})
        rows.append(r)

    def first_sentence(text, n=25):
        text = _norm(text)
        m = re.match(r"(.{20,200}?[.!?…])(\s|$)", text)
        head = m.group(1) if m else " ".join(text.split()[:n])
        return head, text[len(head):].strip()

    for v in (1, 2):
        for f in glob.glob(os.path.join(raw_dir, f"ViFN-Vietnamese_Fake_New_Datasets_Ver{v}", "*.csv")):
            d = pd.read_csv(f)
            for c, lab in zip(d["content"].astype(str), d["label"]):
                words = c.split()
                add(" ".join(words[:25]), " ".join(words[25:70]), lab, "", "", f"ViFN v{v}")
    for name in ("deduplicated_articles_fake.csv", "deduplicated_articles_real.csv"):
        f = os.path.join(raw_dir, "ViFN-Vietnamese_Fake_New_Datasets_Ver3", "processed", name)
        if os.path.exists(f):
            d = pd.read_csv(f)
            for _, x in d.iterrows():
                add(x.get("title"), x.get("summary"), x.get("label"), x.get("domain"), x.get("publish_date"), "ViFN v3")
    for f in glob.glob(os.path.join(raw_dir, "VFND-vietnamese-fake-news-datasets", "CSV", "*.csv")):
        d = pd.read_csv(f)
        for c, lab in zip(d["text"].astype(str), d["label"]):
            first, _, rest = c.partition("\n")
            add(first, rest[:300], lab, "", "", "VFND")
    ext = os.path.join(raw_dir, "extra")
    for f in sorted(glob.glob(os.path.join(ext, "reintel", "*.csv"))):
        d = pd.read_csv(f)
        for _, x in d.iterrows():
            msg = str(x.get("post_message") or "")
            if len(msg) < 20 or pd.isna(x.get("label")):
                continue
            head, rest = first_sentence(msg)
            eng = {}
            for k, c in (("like", "num_like_post"), ("binh_luan", "num_comment_post"), ("chia_se", "num_share_post")):
                v = pd.to_numeric(x.get(c), errors="coerce")
                if pd.notna(v) and 0 <= v < 5e6:
                    eng[k] = int(v)
            ts = pd.to_numeric(x.get("timestamp_post"), errors="coerce")
            date = pd.to_datetime(ts, unit="s").strftime("%Y-%m-%d") if pd.notna(ts) and 1.2e9 < ts < 1.8e9 else ""
            add(head, rest, int(x["label"]), "", date, "ReINTEL", tuong_tac=eng)
    for f in sorted(glob.glob(os.path.join(ext, "vifactcheck", "*.parquet"))):
        d = pd.read_parquet(f)
        for _, x in d.iterrows():
            lab = int(x["labels"])
            cat = _norm(x.get("Topic")).lower()
            if lab == 2 or cat in POLITICAL_CATS:
                continue
            add(x["Statement"], "", lab, x.get("Author"), "", "ViFactCheck", nhom_goc=cat)
    f = os.path.join(ext, "clickbait", "viclickbait2025.csv")
    if os.path.exists(f):
        d = pd.read_csv(f)
        for _, x in d.iterrows():
            cat = _norm(x.get("category")).lower()
            if cat in POLITICAL_CATS:
                continue
            add(x["title"], x.get("lead_paragraph"), 0, x.get("source"), str(x.get("publish_datetime") or "")[:10],
                "ViClickbait-2025", nhom_goc=cat, giat_tit=(x.get("label") == "clickbait") or None)
    f = os.path.join(ext, "clickbait", "ds102_clickbait.csv")
    if os.path.exists(f):
        d = pd.read_csv(f)
        for _, x in d.iterrows():
            cat = _norm(x.get("Topic")).lower()
            if cat in POLITICAL_CATS:
                continue
            add(x["Title"], x.get("Context/Summary"), 0, x.get("Source"), "", "DS102 Clickbait", nhom_goc=cat,
                giat_tit=(int(x.get("Total") or 0) == 1) or None)
    seen, out, n_pol, n_sen = set(), [], 0, 0
    for r in rows:
        k = _key(r["title"])
        if k in seen:
            continue
        seen.add(k)
        low = (r["title"] + " " + r["summary"]).lower()
        if any(p in low for p in POLITICAL) or POLITICAL_RE.search(low):
            n_pol += 1
            continue
        if any(p in low for p in SENSITIVE):
            n_sen += 1
            continue
        r["id"] = "X" + hashlib.sha1(k.encode()).hexdigest()[:8]
        out.append(r)
    os.makedirs(EXT_DIR, exist_ok=True)
    meta = {"so_bai": len(out), "bo_chinh_tri": n_pol, "bo_nhay_cam": n_sen, "theo_nguon": pd.Series([r["nguon"] for r in out]).value_counts().to_dict(),
            "theo_nhan": pd.Series([r["label"] for r in out]).value_counts().to_dict(),
            "theo_nguon_nhan": pd.Series([r["nguon"] + " · " + r["label"] for r in out]).value_counts().to_dict(),
            "ghi_chu": "Nhãn của tác giả từng bộ dữ liệu (ViFN, VFND, ReINTEL, ViFactCheck; bộ giật tít = tin thật); "
                       "đã bỏ bài chính trị, bài về tự tử / xâm hại, trùng lặp và mọi định danh người dùng."}
    with open(CORPUS_PATH, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "bai": out}, f, ensure_ascii=False)
    _publish(CORPUS_PATH)
    return out


def load_corpus() -> list[dict]:
    path = _path(CORPUS_PATH)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)["bai"]


SEEDS = {
    "Tâm linh – tử vi": ("con giáp", "cung hoàng đạo", "hoàng đạo", "tử vi", "phong thủy", "tài lộc", "vận mệnh",
                         "âm lịch", "may mắn", "vượng", "xui xẻo", "bói", "tuổi tý", "tuổi dần", "các cụ dặn", "kiêng",
                         "tiên tri", "vanga", "nhân tướng", "tướng số", "xem tướng", "tướng bàn", "gánh nghiệp", "nhân quả",
                         "người xưa dạy", "trí huệ người xưa", "phúc khí", "hậu vận", "báo mộng", "cải mộ", "ma quỷ",
                         "trừ ma", "thần chú", "chòm sao", "ám quẻ", "phóng sinh", "trời phật", "có ma", "linh ứng"),
    "Chuyện lạ – UFO – bí ẩn": ("ufo", "người ngoài hành tinh", "ngoài hành tinh", "vật thể lạ", "bí ẩn", "kỳ lạ", "kì lạ",
                                "khổng lồ", "rùng mình", "kinh dị", "sinh vật", "hiện tượng lạ", "ma quái", "lời nguyền",
                                "sự thật bất ngờ", "sốc khi biết", "dị dạng", "người rắn", "ma dắt", "hiện tượng kỳ"),
    "Gia đình – mẹ chồng nàng dâu": ("mẹ chồng", "con dâu", "nàng dâu", "ly hôn", "người vợ", "chồng tôi", "vợ chồng",
                                      "mẹ vợ", "con rể", "ngoại tình", "nhà chồng", "vợ cũ", "chồng cũ", "lấy chồng", "lấy vợ",
                                      "bố chồng", "nhà vợ", "đám cưới", "bạn trai", "bạn gái", "người yêu", "tiểu tam",
                                      "bất hiếu", "mẹ nuôi", "em rể", "chị dâu", "biếu bố mẹ", "nhà nội", "nhà ngoại"),
    "Mẹo sức khỏe – chữa bệnh dân gian": ("bài thuốc", "chữa khỏi", "chữa bệnh", "uống nước", "đừng ăn", "nhịn ăn",
                                          "tốt cho sức khỏe", "thói quen", "giảm cân", "đông y", "thải độc", "sống thọ",
                                          "mọc dại", "rau dại", "báu vật", "vị thuốc", "thần dược", "loại rau",
                                               "loại lá", "lá này", "rau này", "quả này", "trường thọ", "giàu canxi",
                                               "nhân sâm", "thuốc quý", "dưỡng tim", "omega"),
    "Làm giàu – vàng – đại gia": ("giá vàng", "đại gia", "làm giàu", "tiền tỷ", "chứng khoán", "bitcoin", "giàu có",
                                  "lãi tiền tỷ", "bỏ túi", "thu nhập khủng", "lãi khủng", "triệu/năm", "tỷ/năm"),
    "Của trời cho – đào được vàng, trúng số": ("đào được", "nhặt được", "dò kim loại", "kho báu", "trúng độc đắc",
                                               "vé số", "trúng số", "xổ số", "hũ vàng", "cổ vật", "trúng giải"),
    "Mẹo vặt – 'sai lầm nhiều người mắc'": ("sai lầm", "nhiều người mắc", "hóa ra", "công dụng", "mẹo vặt", "ít ai biết",
                                            "không phải ai cũng biết", "mẹo hay", "đừng vứt", "nhiều người không biết",
                                            "cái lỗ", "tưởng vô dụng"),
    "Showbiz – người nổi tiếng": ("diễn viên", "ca sĩ", "hoa hậu", "showbiz", "sao việt", "người mẫu", "nghệ sĩ", "rapper"),
    "Y tế & dịch bệnh": ("vắc xin", "bệnh viện", "ca mắc", "sởi", "sốt xuất huyết", "bộ y tế", "ung thư",
                         "dịch bệnh", "bác sĩ", "bệnh nhân", "phẫu thuật", "đột quỵ", "tiểu đường"),
    "COVID-19 – cách ly, tin đồn dịch": ("covid", "corona", "virus", "vi rút", "virut", "cách ly", "phong tỏa",
                                        "phong toả", "khẩu trang", "dương tính", "ca nhiễm", "vũ hán", "ncov", "sars cov",
                                        "giãn cách", "f0", "f1", "nhiễm bệnh", "tâm dịch", "chống dịch", "mùa dịch"),
    "Thuyết âm mưu – sự thật bị che giấu": ("thuyết âm mưu", "âm mưu", "che giấu", "bị che giấu", "sự thật về",
                                            "không ai nói", "giấu nhẹm", "tung tin", "bịa đặt", "tin đồn", "đồn thổi",
                                            "sự thật đằng sau", "bí mật", "vũ khí sinh học", "5g", "bill gates"),
    "Bóng đá – thể thao": ("bóng đá", "đội tuyển", "u23", "u22", "v league", "v-league", "sea games", "cầu thủ",
                           "huấn luyện viên", "world cup", "aff cup", "park hang seo", "quang hải", "messi", "ronaldo",
                           "ngoại hạng anh", "trận đấu", "bàn thắng", "olympic", "huy chương", "tennis", "võ sĩ"),
    "Công nghệ – điện thoại, mạng xã hội": ("iphone", "điện thoại", "facebook", "zalo", "tiktok", "smartphone",
                                            "samsung", "ứng dụng", "hacker", "trí tuệ nhân tạo", "chatgpt", "apple",
                                            "google", "youtube", "mạng xã hội", "wifi", "laptop", "tài khoản"),
    "Bất động sản – sốt đất": ("sốt đất", "bất động sản", "chung cư", "giá đất", "đất nền", "nhà ở xã hội",
                               "căn hộ", "dự án nhà", "thổi giá", "phân lô", "địa ốc", "sổ đỏ", "giá nhà"),
    "Giá cả – xăng dầu, tiêu dùng": ("giá xăng", "xăng dầu", "giá điện", "tiền điện", "giá cả", "lạm phát",
                                     "tăng giá", "giảm giá", "siêu thị", "giá thịt", "giá gas", "khan hàng", "tích trữ"),
    "Việc làm – lương, công nhân": ("tăng lương", "lương", "công nhân", "việc làm", "thất nghiệp", "người lao động",
                                    "nghỉ việc", "bảo hiểm xã hội", "lương hưu", "sa thải", "cắt giảm", "tuyển dụng"),
    "Nông sản – giải cứu": ("nông dân", "nông sản", "giải cứu", "thanh long", "vải thiều", "dưa hấu", "lúa gạo",
                            "giá lợn", "dịch tả lợn", "thương lái", "trái cây", "xuất khẩu gạo", "mất mùa", "được mùa"),
    "Môi trường – ô nhiễm": ("ô nhiễm", "rác thải", "môi trường", "xả thải", "bụi mịn", "nước sạch", "cá chết",
                             "chất lượng không khí", "biến đổi khí hậu", "nhựa", "hạn mặn", "xâm nhập mặn"),
    "Động vật – thú cưng": ("chó", "mèo", "thú cưng", "động vật", "con rắn", "cá sấu", "con voi", "con hổ", "khỉ",
                            "chim", "rùa", "cá voi", "cá mập", "trăn", "gấu"),
    "Làm đẹp – thẩm mỹ": ("làm đẹp", "thẩm mỹ", "da mặt", "mỹ phẩm", "trang điểm", "dao kéo", "nâng mũi",
                          "giảm mỡ", "trắng da", "kem trộn", "spa", "tiêm filler"),
    "Du lịch – ẩm thực": ("du lịch", "du khách", "món ăn", "đặc sản", "nhà hàng", "khách sạn", "điểm đến",
                          "check in", "phố cổ", "ẩm thực", "quán ăn", "bãi biển"),
    "Tội phạm – án mạng, ma tuý": ("sát hại", "án mạng", "truy nã", "nghi phạm", "ma túy", "ma tuý", "trộm cắp",
                                   "cướp", "đâm chết", "hung thủ", "khởi tố", "tạm giam", "đường dây"),
    "Giao thông & CSGT": ("giao thông", "csgt", "cao tốc", "phạt nguội", "xe máy", "ô tô", "tài xế", "nồng độ cồn"),
    "Thiên tai & mưa lũ": ("bão", "mưa lũ", "lũ quét", "sạt lở", "động đất", "không khí lạnh", "thời tiết", "ngập"),
    "Lừa đảo & mạo danh": ("lừa đảo", "mạo danh", "chiếm đoạt", "giả danh", "lừa tiền"),
    "Thi cử & giáo dục": ("thi tốt nghiệp", "tuyển sinh", "học sinh", "giáo viên", "điểm chuẩn", "kỳ thi", "sinh viên"),
    "Thực phẩm bẩn VN": ("ngộ độc", "thực phẩm", "hóa chất", "an toàn thực phẩm", "hàn the", "chất cấm"),
    "Bắt cóc trẻ em VN": ("bắt cóc",),
}


_W = r"0-9a-zà-ỹđ"
_SEED_RE = {name: re.compile(r"(?<![%s])(?:%s)(?![%s])" % (_W, "|".join(re.escape(k) for k in sorted(kws, key=len, reverse=True)), _W))
            for name, kws in SEEDS.items()}


def _seed_topic(text: str):
    best, score = None, 0
    for name, rx in _SEED_RE.items():
        s = len(rx.findall(text))
        if s > score:
            best, score = name, s
    return best


CATEGORY_MAP = {
    "Thể thao (chuyên mục)": ("thể thao",),
    "Văn hoá – giải trí (chuyên mục)": ("giải trí", "giải trí & showbiz", "văn hoá", "văn hóa", "văn hóa & nghệ thuật",
                                         "hoa hậu", "giới trẻ"),
    "Giáo dục (chuyên mục)": ("giáo dục", "giáo dục - hướng nghiệp", "giáo dục & học đường", "khoa giáo"),
    "Sức khoẻ (chuyên mục)": ("sức khoẻ", "sức khỏe", "y tế", "sức khỏe & đời sống"),
    "Kinh tế – kinh doanh (chuyên mục)": ("kinh tế", "kinh doanh", "kinh doanh & kinh tế"),
    "Nhà đất (chuyên mục)": ("bất động sản", "nhà đất", "địa ốc"),
    "Công nghệ – khoa học (chuyên mục)": ("công nghệ", "số hóa", "khoa học", "khoa học công nghệ", "công nghệ & khoa học"),
    "Du lịch (chuyên mục)": ("du lịch", "du lịch & ẩm thực"),
    "Pháp luật (chuyên mục)": ("pháp luật", "an ninh trật tự"),
    "Thế giới (chuyên mục)": ("thế giới", "quốc tế"),
    "Xã hội – đời sống (chuyên mục)": ("xã hội", "thời sự", "đô thị", "đời sống", "địa phương", "nhịp sống phương nam",
                                        "bạn đọc làm báo", "tin tức tổng hợp"),
    "Xe – vận tải (chuyên mục)": ("xe & vận tải",),
}
_CAT_OF = {raw: name for name, raws in CATEGORY_MAP.items() for raw in raws}


def discover_topics(corpus: list[dict], k: int = 60, seed: int = 42, min_size: int = 30) -> dict:
    """Gán chủ đề cho từng bài (gieo từ khoá trước, phần còn lại gom cụm KMeans), rồi chấm từng chủ đề:
    số bài, tỉ lệ giả, độ thống nhất (cosine TF-IDF trung bình tới tâm chủ đề) và điểm "ứng viên buồng"."""
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = [(x["title"] + ". " + x["summary"]).lower() for x in corpus]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.05, sublinear_tf=True,
                          token_pattern=r"(?u)\b[^\W\d_]{2,}\b")
    X = vec.fit_transform(texts)
    terms = np.array(vec.get_feature_names_out())
    topic = [_seed_topic(t) for t in texts]
    for i, x in enumerate(corpus):
        if topic[i] is None and x.get("nhom_goc") in _CAT_OF:
            topic[i] = _CAT_OF[x["nhom_goc"]]
    rest = np.array([i for i, t in enumerate(topic) if t is None])
    if len(rest) > k:
        km = KMeans(n_clusters=k, n_init=4, random_state=seed).fit(X[rest])
        for c in range(k):
            top = [t for t in terms[np.argsort(-km.cluster_centers_[c])] if t not in STOP][:3]
            name = "Tin tổng hợp: " + " · ".join(top)
            for i in rest[km.labels_ == c]:
                topic[i] = name
    fake = np.array([x["label"] == "fake" for x in corpus])
    out = []
    names = sorted(set(topic), key=lambda n: (n.startswith("Tin tổng hợp"), n in CATEGORY_MAP, n))
    for name in names:
        idx = np.array([i for i, t in enumerate(topic) if t == name])
        sub = X[idx]
        cen = np.asarray(sub.mean(0)).ravel()
        cn = cen / max(np.linalg.norm(cen), 1e-12)
        sims = np.asarray(sub @ cn).ravel()
        ex = idx[np.argsort(-sims)][:6]
        top = [t for t in terms[np.argsort(-cen)] if t not in STOP][:6]
        out.append({"ten": name, "gieo_tu_khoa": name in SEEDS, "loai": ("gieo" if name in SEEDS else
                    "chuyen_muc" if name in CATEGORY_MAP else "cum"), "tu_khoa": top,
                    "nguon": pd.Series([corpus[i]["nguon"] for i in idx]).value_counts().head(4).to_dict(),
                    "tuong_tac_tb": (round(float(np.mean([sum(corpus[i]["tuong_tac"].values()) for i in idx
                                                          if corpus[i].get("tuong_tac")])), 1)
                                     if any(corpus[i].get("tuong_tac") for i in idx) else None),
                    "so_bai": int(len(idx)), "ty_le_gia": round(float(fake[idx].mean()), 3),
                    "do_thong_nhat": round(float(sims.mean()), 3), "vi_du": [corpus[i]["title"] for i in ex]})
    cohs = np.array([t["do_thong_nhat"] for t in out])
    q = float(np.quantile(cohs, 0.5))
    for t in out:
        size_ok = min(1.0, t["so_bai"] / (2 * min_size))
        fake_term = min(1.0, t["ty_le_gia"] / 0.4)
        t["diem_buong"] = round(float(t["do_thong_nhat"] / max(cohs.max(), 1e-9) * size_ok * (0.3 + 0.7 * fake_term)), 3)
        t["ung_vien_buong"] = bool(t["gieo_tu_khoa"] and t["so_bai"] >= min_size and t["ty_le_gia"] >= 0.20
                                   and t["do_thong_nhat"] >= 0.6 * q)
    out.sort(key=lambda t: -t["diem_buong"])
    for x, t in zip(corpus, topic):
        x["chu_de"] = t
    res = {"so_bai": len(corpus), "so_chu_de": len(out), "nguong_thong_nhat": round(q, 3), "chu_de": out,
           "cach_lam": "Gieo %d chủ đề bằng từ khoá (trùng tên 7 bộ bài thật); bài không khớp dùng chuyên mục gốc của nguồn "
                       "(%d chuyên mục), phần còn lại KMeans k=%d trên TF-IDF 1–2 âm tiết; độ thống nhất = cosine trung bình "
                       "của bài tới tâm chủ đề." % (len(SEEDS), len(CATEGORY_MAP), k)}
    os.makedirs(EXT_DIR, exist_ok=True)
    with open(TOPICS_PATH, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    with open(_path(CORPUS_PATH), encoding="utf-8") as f:
        blob = json.load(f)
    blob["bai"] = corpus
    with open(CORPUS_PATH, "w", encoding="utf-8") as f:
        json.dump(blob, f, ensure_ascii=False)
    _publish(TOPICS_PATH)
    _publish(CORPUS_PATH)
    return res


def load_topics() -> dict | None:
    path = _path(TOPICS_PATH)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)
