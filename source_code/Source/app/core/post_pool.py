"""
post_pool.py
============
Kho nội dung cho "Mạng xã hội mô phỏng" (social_world_sim.py):

  1. Bài thật đã kiểm chứng (data/real_posts.json) — loai_bai = "goc".
  2. Biến thể tổng hợp sinh từ bài thật — loai_bai = "bien_the", tong_hop = True:
       dang_lai   đăng lại nguyên tiêu đề kèm lời kêu gọi ("NÓNG", "Share gấp")   giữ nhãn gốc
       giat_tit   giật tít, phóng đại                                             tin thật → gây hiểu lầm
       cat_ghep   cắt ghép / bóp méo một tin thật                                  gây hiểu lầm
       hoi_thuc_hu  "có ai biết thực hư … không?"                                 chưa xác minh
       dinh_chinh   bài đính chính / bác bỏ một tin giả                           thật, chiều phản bác
  3. TIN RÁC — loai_bai = "rac", tong_hop = True: meme, câu like, chúc buổi sáng, rao vặt,
     check-in, tử vi, chém gió bóng đá… Không mang thông tin để kiểm chứng (nhan = "rac").

Mỗi bài có thêm `huong` ∈ {+1, −1, 0}: +1 = bài cổ xuý câu chuyện (tin giả / gây hiểu lầm /
chưa xác minh), −1 = bài bác bỏ / tin thật đi ngược câu chuyện, 0 = trung tính (tin rác).
Toàn bộ là mẫu câu tự sinh; không dùng nội dung hay danh tính người dùng thật.
"""

from __future__ import annotations

import random
from datetime import date, timedelta

JUNK_TOPIC = "Đời sống – Giải trí"

_PREFIX = ["NÓNG: ", "Share gấp: ", "Mọi người cẩn thận: ", "(Đăng lại) ", "Đọc mà sợ: ", "Cả nhà ơi, ",
           "Tin mới: ", "Ai ở gần đó chú ý: "]
_SUFFIX = [" — sự thật gây sốc", "!!! Ai cũng phải biết", " — báo chí không dám đưa", " (xem đến cuối)",
           " — 99% người chưa biết", " khiến dư luận dậy sóng"]
_CUT = ["{t} – nhưng còn nhiều điều đang bị che giấu", "Clip cắt ghép: {t}, thực ra còn ghê hơn",
        "{t}? Người trong cuộc tiết lộ sự thật khác hẳn", "Đằng sau vụ \"{t}\" là cả một đường dây"]
_ASK = ["Có ai biết thực hư vụ \"{t}\" không?", "Vụ \"{t}\" là thật hay giả vậy mọi người?",
        "Nghe nói {t}, có ai xác nhận không?"]
_FIX = ["Đính chính: \"{t}\" là thông tin sai sự thật", "Cơ quan chức năng bác bỏ tin \"{t}\"",
        "Sự thật về tin \"{t}\" đang lan truyền", "Cảnh báo: đừng chia sẻ tin \"{t}\""]

JUNK_KINDS = {
    "meme": ["Thứ Hai đến rồi, ai còn sống thì điểm danh", "Khi lương về và lương đi trong 3 giây",
             "Mặt tôi khi bị hỏi bao giờ cưới", "Ảnh này mà không cười thì chịu", "Đi làm vì đam mê (đam mê tiền)",
             "Mèo nhà ai mà mặt ngáo thế này", "Tôi lúc 2 giờ sáng: thêm một video nữa thôi"],
    "cau_like": ["Bạn chọn trà sữa hay cà phê?", "Thả tim nếu bạn cũng ghét thứ Hai", "Tag đứa bạn hay đi trễ nhất",
                 "Chấm để nhận ảnh nền đẹp", "Gõ 1 nếu bạn sinh tháng 7", "Đếm đến 100 xem ai là người cuối cùng",
                 "Like nếu bạn từng ngủ gật trong lớp"],
    "chuc": ["Chúc cả nhà buổi sáng tốt lành", "Chúc mọi người cuối tuần vui vẻ", "Ngủ ngon nhé mọi người",
             "Thứ Sáu rồi, cố lên cả nhà", "Trời hôm nay đẹp quá"],
    "rao_vat": ["Pass lại xe máy đi ít, ib giá", "Shop mới về hàng, giảm 50% hôm nay", "Cần tìm phòng trọ gần trường",
                "Thanh lý bàn học còn mới", "Nhận order bánh sinh nhật", "Tuyển cộng tác viên bán hàng online tại nhà"],
    "check_in": ["Check-in quán cà phê mới mở", "Đi Đà Lạt cuối tuần, lạnh quá", "Hôm nay ăn bún bò ngon xỉu",
                 "Lần đầu đi biển năm nay", "Ngắm hoàng hôn trên sông"],
    "tu_vi": ["Tử vi hôm nay: tuổi Dần có lộc", "3 con giáp sắp đổi đời trong tháng này", "Cung hoàng đạo nào may mắn nhất tuần",
              "Bói vui: chọn một lá bài"],
    "bong_da": ["Trận tối nay ai thắng các bác?", "Đội nhà đá như chưa từng được đá", "Dự đoán tỉ số trận chung kết",
                "Thủ môn hôm nay xuất sắc thật"],
    "tam_su": ["Hôm nay mệt quá, chỉ muốn ngủ", "Có ai thấy dạo này thời gian trôi nhanh không", "Nhớ nhà quá",
               "Lại một ngày deadline dí", "Mất ngủ, ai thức thì vào nói chuyện"],
}
JUNK_COMMENTS = {
    "meme": ["Haha đúng tôi", "Cười đau bụng", "Chuẩn không cần chỉnh", "Tag {tag} vào xem", "=))", "Thật sự luôn"],
    "cau_like": ["Trà sữa", "Cà phê", "1", "Chấm", "{tag} vào đây", "Hóng", "Tôi nè"],
    "chuc": ["Chúc bạn cũng vậy", "Cảm ơn nhé", "Tốt lành", "Ngủ ngon", "Cố lên"],
    "rao_vat": ["Ib giá", "Còn không bạn", "Inbox rồi nhé", "Ship không", "Giá bao nhiêu vậy"],
    "check_in": ["Đẹp quá", "Quán ở đâu vậy", "Thèm quá", "Cho xin địa chỉ", "Đi chung không {tag}"],
    "tu_vi": ["Tuổi Dần đây", "Mong là đúng", "Tin vui", "Chấm", "Xin vía"],
    "bong_da": ["Hòa 1-1", "Đội nhà thắng chắc", "Xem mà tức", "Thủ môn hay thật", "Kèo này dễ"],
    "tam_su": ["Ôm cái nè", "Cố lên bạn", "Tôi cũng vậy", "Ngủ sớm đi", "Thương"],
}


def _shift(d: str, days: int) -> str:
    try:
        base = date.fromisoformat(d)
    except (TypeError, ValueError):
        base = date(2026, 6, 1)
    return (base + timedelta(days=days)).isoformat()


def direction(post: dict) -> int:
    """+1 cổ xuý câu chuyện, −1 bác bỏ / tin thật, 0 trung tính."""
    if post.get("loai_bai") == "rac" or post.get("label") == "rac":
        return 0
    if "huong" in post:
        return int(post["huong"])
    return -1 if post.get("label") == "real" and post.get("credibility", 0.9) >= 0.5 else 1


def _base(p: dict) -> dict:
    q = {k: p[k] for k in ("id", "title", "topic", "posted_at", "label", "credibility", "sensational",
                           "reactions", "comments", "shares", "verdict", "sources") if k in p}
    q.update({"bo": p.get("bo", ""), "loai_bai": "goc", "tong_hop": False, "goc": p["id"], "kieu": "goc",
              "huong": direction(p), "uoc_luong": bool(p.get("uoc_luong", False))})
    return q


def external_macro(chu_de: str) -> str:
    """Chủ đề vĩ mô của bài ngoài: chủ đề gieo theo câu chuyện; cụm từ vựng và chuyên mục gốc gộp chung "Tin tổng hợp"."""
    return "Tin tổng hợp" if (chu_de.startswith("Tin tổng hợp") or chu_de.endswith("(chuyên mục)")) else chu_de


def external_posts(n: int, seed: int = 42, topics=None) -> list[dict]:
    """Bài ngoài từ bộ dữ liệu nghiên cứu (external_corpus.py): tối đa một nửa là tin giả (lấy hết nếu thiếu), phần
    còn lại lấy mẫu tin thật. loai_bai = "ngoai", tong_hop = False (bài có thật trong bộ dữ liệu), nhãn là nhãn của tác
    giả bộ dữ liệu. Bài ReINTEL mang số like / bình luận / chia sẻ thật → độ lan toả ban đầu (_vir) theo số thật;
    tiêu đề có nhãn giật tít → độ giật gân cao hơn.
    topics: chỉ lấy bài thuộc các chủ đề vĩ mô này (người dùng chọn chủ đề cho mô phỏng) — None = mọi chủ đề."""
    if n <= 0:
        return []
    from . import external_corpus as ec
    corpus = [x for x in ec.load_corpus() if x.get("chu_de")]
    if topics is not None:
        topics = set(topics)
        corpus = [x for x in corpus if external_macro(x["chu_de"]) in topics]
    if not corpus:
        return []
    rnd = random.Random(seed + 99)
    fake = [x for x in corpus if x["label"] == "fake"]
    real = [x for x in corpus if x["label"] != "fake"]
    rnd.shuffle(fake)
    rnd.shuffle(real)
    pick = fake[: min(len(fake), n // 2)]
    pick += real[: max(0, n - len(pick))]
    out = []
    for x in pick:
        f = x["label"] == "fake"
        macro = external_macro(x["chu_de"])
        eng = x.get("tuong_tac") or {}
        sens = 0.75 if f else (0.7 if x.get("giat_tit") else 0.4)
        out.append({"id": x["id"], "title": x["title"], "topic": x["chu_de"], "bo": macro,
                    "posted_at": x.get("date") or "", "label": "fake" if f else "real",
                    "credibility": 0.15 if f else 0.85, "sensational": sens,
                    "reactions": int(eng.get("like", 0)), "comments": int(eng.get("binh_luan", 0)),
                    "shares": int(eng.get("chia_se", 0)),
                    "verdict": f"Nhãn {'giả' if f else 'thật'} theo bộ dữ liệu {x['nguon']} (không phải kiểm chứng của EchoScope).",
                    "sources": [], "loai_bai": "ngoai", "tong_hop": False, "goc": None, "kieu": x["nguon"],
                    "huong": 1 if f else -1, "uoc_luong": not eng, "nguon_ngoai": x["nguon"], "domain": x.get("domain", ""),
                    "tuong_tac_that": bool(eng)})
    return out


def build_pool(real_posts: list[dict], seed: int = 42, variants_fake: int = 4, variants_real: int = 2,
               n_junk: int = 1500, n_external: int = 0, topics=None) -> list[dict]:
    """Trả danh sách bài: gốc + biến thể + rác (+ bài ngoài). Tất định theo seed.
    topics: chỉ giữ bài (thật, biến thể, ngoài) thuộc các chủ đề vĩ mô này; tin rác không bị lọc (bật/tắt bằng n_junk)."""
    rnd = random.Random(seed)
    out = external_posts(n_external, seed, topics)
    keep = set(topics) if topics is not None else None
    for p in real_posts:
        if not p.get("title") or not p.get("topic"):
            continue
        if keep is not None and (p.get("bo") or p.get("topic")) not in keep:
            continue
        g = _base(p)
        out.append(g)
        fake_like = g["huong"] > 0
        n_var = variants_fake if fake_like else variants_real
        kinds = (["dang_lai", "giat_tit", "hoi_thuc_hu", "dang_lai", "dinh_chinh", "giat_tit"] if fake_like
                 else ["dang_lai", "cat_ghep", "giat_tit", "hoi_thuc_hu"])
        for k in range(n_var):
            kind = kinds[k % len(kinds)]
            t = g["title"]
            v = {**g, "id": f"{g['id']}-v{k + 1}", "goc": g["id"], "loai_bai": "bien_the", "tong_hop": True,
                 "kieu": kind, "posted_at": _shift(g.get("posted_at", ""), rnd.randint(0, 20)),
                 "reactions": 0, "comments": 0, "shares": 0, "uoc_luong": True}
            if kind == "dang_lai":
                v["title"] = rnd.choice(_PREFIX) + t
                v["sensational"] = min(1.0, g["sensational"] + 0.05)
            elif kind == "giat_tit":
                v["title"] = t + rnd.choice(_SUFFIX)
                v["sensational"] = min(1.0, g["sensational"] + 0.15)
                if not fake_like:
                    v.update(label="misleading", credibility=0.35, huong=1)
                else:
                    v["credibility"] = max(0.02, g["credibility"] - 0.05)
            elif kind == "cat_ghep":
                v["title"] = rnd.choice(_CUT).format(t=t)
                v.update(label="misleading", credibility=0.25, huong=1, sensational=min(1.0, g["sensational"] + 0.1))
            elif kind == "hoi_thuc_hu":
                v["title"] = rnd.choice(_ASK).format(t=t)
                v.update(label="unverified", credibility=0.45, sensational=max(0.2, g["sensational"] - 0.25),
                         huong=1 if fake_like else 0)
            elif kind == "dinh_chinh":
                v["title"] = rnd.choice(_FIX).format(t=t)
                v.update(label="real", credibility=0.9, huong=-1, sensational=max(0.3, g["sensational"] - 0.3))
            v["verdict"] = f"Biến thể tổng hợp ({kind}) của bài {g['id']}: {g.get('verdict', '')}"
            out.append(v)
    kinds = list(JUNK_KINDS)
    for j in range(n_junk):
        kind = kinds[j % len(kinds)]
        out.append({"id": f"J{j + 1:04d}", "title": rnd.choice(JUNK_KINDS[kind]), "topic": JUNK_TOPIC,
                    "posted_at": _shift("2026-10-01", rnd.randint(0, 59)), "label": "rac", "credibility": 0.7,
                    "sensational": round(rnd.uniform(0.1, 0.5), 2), "reactions": 0, "comments": 0, "shares": 0,
                    "verdict": "Tin rác tổng hợp – không mang thông tin để kiểm chứng.", "sources": [],
                    "bo": "Tin rác", "loai_bai": "rac", "tong_hop": True, "goc": None, "kieu": kind,
                    "huong": 0, "uoc_luong": True})
    return out


def junk_comment(kind: str, rnd: random.Random, tag: str | None = None) -> str:
    s = rnd.choice(JUNK_COMMENTS.get(kind, ["Hay", "Ok"]))
    return s.replace("{tag}", f"@{tag}" if tag else "bạn ơi")


def summary(pool: list[dict]) -> dict:
    from collections import Counter
    return {"tong": len(pool), "theo_loai": dict(Counter(p["loai_bai"] for p in pool)),
            "theo_nguon_ngoai": dict(Counter(p["nguon_ngoai"] for p in pool if p.get("nguon_ngoai"))),
            "theo_kieu": dict(Counter(p["kieu"] for p in pool)),
            "theo_nhan": dict(Counter(p["label"] for p in pool)),
            "theo_chu_de": dict(Counter(p["topic"] for p in pool))}
