"""
topic_text.py
=============
Làm sạch văn bản và tính điểm từ khoá cho bộ lọc chủ đề, dùng chung lúc huấn luyện và lúc phân loại.

1. chuan_hoa(text): bỏ URL, @nhắc tên, "RT", tách #HashTag thành từ.
2. diem_tu_khoa(text, classes): điểm từ khoá theo chủ đề (0..1) để cộng vào xác suất của mô hình. Dùng bộ từ khoá song ngữ
   topic_analyzer.CATEGORY_KEYWORDS và một bộ từ khoá mạnh cho các chủ đề mà kho huấn luyện gốc thiếu (COVID-19, chính trị
   Mỹ/Ấn Độ...).
"""
from __future__ import annotations

import re

_URL = re.compile(r"https?\s?:?//\S+|www\.\S+|\bt\.co/\S+", re.IGNORECASE)
_MENTION = re.compile(r"(?<!\w)@\w+:?")
_RT = re.compile(r"\bRT\b:?")
_HASHTAG = re.compile(r"#(\w+)")
_CAMEL = re.compile(r"(?<=[a-zà-ỹ])(?=[A-Z])")
_SPACE = re.compile(r"\s+")


def chuan_hoa(text) -> str:
    t = "" if text is None else str(text)
    t = _URL.sub(" ", t)
    t = _MENTION.sub(" ", t)
    t = _RT.sub(" ", t)
    t = _HASHTAG.sub(lambda m: _CAMEL.sub(" ", m.group(1)), t)
    t = t.replace("&amp;", "&")
    return _SPACE.sub(" ", t).strip() or "-"


TU_KHOA_MANH: dict[str, list[str]] = {
    "Sức khoẻ - Y tế": [
        "covid", "covid19", "coronavirus", "corona virus", "sars-cov-2", "ncov", "pandemic", "epidemic", "outbreak",
        "vaccin", "quarantin", "lockdown", "social distancing", "face mask", "ventilator", "hydroxychloroquine",
        "infection", "infected", "symptom", "hospital", "patients", "virus", "cdc", "who says", "world health organization",
        "cancer", "diabetes", "disease", "doctor", "nurse", "medicine", "medical", "clinical trial", "health care",
        "healthcare", "medicare", "medicaid", "obamacare", "mental health", "surgery", "therapy",
        "dịch bệnh", "đại dịch", "vắc xin", "vaccine", "cách ly", "giãn cách", "khẩu trang", "bệnh viện", "bệnh nhân",
        "ca nhiễm", "ca mắc", "bộ y tế", "tiêm chủng", "triệu chứng", "ung thư", "tiểu đường",
    ],
    "Chính trị - Xã hội": [
        "election", "elections", "vote", "voter", "ballot", "campaign", "candidate", "president", "presidential",
        "senate", "senator", "congress", "congressman", "congresswoman", "parliament", "minister", "governor", "mayor",
        "republican", "democrat", "gop", "white house", "potus", "trump", "obama", "biden", "clinton", "hillary",
        "bernie sanders", "pelosi", "mcconnell", "romney", "immigration", "immigrant", "border wall", "refugee",
        "legislation", "legislature", "bill passed", "govt", "government", "political", "politics", "policy",
        "bjp", "modi", "narendra", "rahul gandhi", "lok sabha", "loksabha", "rajya sabha", "kejriwal", "aap",
        "inc india", "mla", "chowkidar", "syria", "assad", "isis", "airstrike", "rebels", "ceasefire", "nato", "putin",
        "kremlin", "brexit", "tổng thống", "quốc hội", "bầu cử", "chính phủ", "thủ tướng", "đảng", "nghị sĩ", "cử tri",
    ],
    "Giải trí": [
        "celebrity", "kardashian", "jenner", "hollywood", "actor", "actress", "singer", "rapper", "album", "movie",
        "film", "netflix", "tv show", "season finale", "red carpet", "grammy", "oscars", "emmy", "bachelor", "bachelorette",
        "dating", "boyfriend", "girlfriend", "engaged", "pregnant", "baby bump", "wedding", "divorce", "split from",
        "royal baby", "meghan markle", "prince harry", "taylor swift", "beyonce", "justin bieber", "selena gomez",
        "ca sĩ", "diễn viên", "phim", "showbiz", "hoa hậu", "nghệ sĩ", "mv ", "gameshow",
    ],
    "Kinh tế": [
        "economy", "economic", "tax", "taxes", "jobs", "unemployment", "inflation", "stock market", "wall street",
        "gdp", "deficit", "budget", "trade deal", "tariff", "minimum wage", "interest rate", "federal reserve", "recession",
        "kinh tế", "lạm phát", "chứng khoán", "thuế", "tỷ giá", "ngân hàng", "lãi suất", "thất nghiệp", "xuất khẩu",
    ],
    "Pháp luật - An ninh": [
        "police", "arrested", "arrest", "murder", "shooting", "shooter", "gunman", "crime", "criminal", "court",
        "lawsuit", "sentenced", "prison", "jail", "fbi", "investigation", "terrorist", "terror attack", "robbery",
        "công an", "bắt giữ", "khởi tố", "toà án", "tòa án", "bị cáo", "án tù", "tội phạm", "giết người", "ma tuý", "ma túy",
    ],
    "Môi trường - Thiên tai": [
        "climate change", "global warming", "hurricane", "earthquake", "wildfire", "flood", "tsunami", "tornado",
        "pollution", "emissions", "carbon", "renewable", "drought", "storm", "volcano",
        "biến đổi khí hậu", "bão", "lũ lụt", "động đất", "sạt lở", "ô nhiễm", "hạn hán", "cháy rừng",
    ],
    "Giáo dục": [
        "school", "schools", "student", "students", "teacher", "teachers", "university", "college", "tuition",
        "curriculum", "classroom", "education", "graduat", "scholarship",
        "học sinh", "sinh viên", "giáo viên", "trường học", "đại học", "tuyển sinh", "kỳ thi", "học phí", "bộ giáo dục",
    ],
    "Thể thao": [
        "nfl", "nba", "fifa", "world cup", "olympic", "premier league", "champions league", "football", "soccer",
        "basketball", "baseball", "tennis", "cricket", "ipl", "goal", "coach", "quarterback", "touchdown",
        "bóng đá", "đội tuyển", "cầu thủ", "huấn luyện viên", "v-league", "sea games", "bàn thắng",
    ],
    "Khoa học - Công nghệ": [
        "nasa", "spacex", "satellite", "scientists", "researchers", "study finds", "artificial intelligence",
        "smartphone", "iphone", "android", "google", "facebook", "microsoft", "apple", "software", "startup",
        "cybersecurity", "hacker", "5g", "robot", "blockchain", "bitcoin",
        "trí tuệ nhân tạo", "công nghệ", "phần mềm", "điện thoại", "vệ tinh", "nhà khoa học", "nghiên cứu",
    ],
}


def _compile() -> dict:
    out = {}
    for topic, kws in TU_KHOA_MANH.items():
        parts = []
        for kw in kws:
            e = re.escape(kw.strip())
            ascii_only = all(ord(c) < 128 for c in kw)
            parts.append(rf"(?<![a-z0-9]){e}[a-z]*(?![a-z0-9])" if ascii_only else e)
        out[topic] = re.compile("|".join(parts), re.IGNORECASE)
    return out


_MANH = _compile()
TRONG_SO_TU_KHOA = 0.75
SO_KHOP_BAO_HOA = 3


def diem_tu_khoa(text: str, classes: list[str], lang: str | None = None) -> list[float]:
    """Điểm 0..1 cho từng lớp trong `classes` theo số từ khoá khác nhau khớp (bộ mạnh + bộ song ngữ gốc)."""
    from . import topic_analyzer as ta
    lang = lang or ta.detect_language(text)
    out = []
    for c in classes:
        found = set()
        p = _MANH.get(c)
        if p is not None:
            found.update(m.lower() for m in p.findall(text))
        q = ta._KEYWORD_PATTERNS.get(c, {}).get(lang)
        if q is not None:
            found.update(m.lower() for m in q.findall(text))
        out.append(min(len(found), SO_KHOP_BAO_HOA) / SO_KHOP_BAO_HOA)
    return out
