"""
real_post_sim.py
================
Mô phỏng lan truyền từ các bài viết có thật đã kiểm chứng (tiêu đề, chủ đề, nhãn, tổng số cảm xúc, bình luận, chia sẻ).
Người dùng đều là ẩn danh do chương trình sinh ra.

Mỗi vòng mô phỏng:
  1. Mạng theo dõi có hướng giữa N người dùng thuộc K cộng đồng, mỗi cộng đồng có mức "dễ tin" khác nhau.
  2. Mỗi bài lan truyền theo mô hình independent cascade. Hệ số tương tác được hiệu chỉnh bằng tìm nhị phân để tổng tương
     tác mô phỏng gần bằng tương tác thật nhân hệ số co giãn.
  3. Người bình luận có thể trả lời hoặc thả cảm xúc cho nhau, ưu tiên người mình theo dõi và cùng quan điểm.
  4. Bỏ theo dõi người trái quan điểm, theo dõi người cùng quan điểm, quan điểm dịch nhẹ về trung bình hàng xóm.

Kết quả: bảng cạnh (source, target, relation, event_id, label, ...), đáp án buồng và thống kê người tiếp xúc từng bài.
Cạnh A → B là A tương tác với nội dung của B.
"""

from __future__ import annotations

import copy
import heapq
import hashlib
import json
import math
import os
import random
import threading
from collections import deque
from datetime import datetime, timedelta

import pandas as pd

_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")
POSTS_PATH = os.path.join(_DATA_DIR, "real_posts.json")
SEED_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "seed", "real_posts.json")
SEEN_PATH = os.path.join(_DATA_DIR, "real_posts_seed_seen.json")
REPORT_DIR = os.path.join(_DATA_DIR, "real_post_sims")
_lock = threading.Lock()

LABELS = {"real": "Thật", "fake": "Giả", "unverified": "Chưa xác minh", "misleading": "Gây hiểu lầm"}
ID_PREFIX = "rp"

DEFAULT_POSTS = [
    {
        "id": "P1", "title": "Nam sinh bị bạn thả xuống sông sau tai nạn giao thông",
        "topic": "Thời sự – Pháp luật", "posted_at": "2026-11-11", "label": "real",
        "credibility": 0.9, "sensational": 0.8, "reactions": 1000, "comments": 103, "shares": 17,
        "stance": {"support": 0.25, "refute": 0.05, "neutral": 0.70},
        "verdict": "Thật — Tiền Phong (11/11/2026) đưa tin; theo lời khai ban đầu, người bạn hoảng loạn thả nạn "
                   "nhân xuống sông tại cầu Lạch Vạn (Nghệ An). Vụ việc đang được điều tra.",
        "sources": ["https://tienphong.vn/tim-thay-nam-sinh-o-nghe-an-bi-ban-cung-phong-tha-xuong-song-post1893438.tpo"],
        "url": "https://www.facebook.com/share/p/19i8moVMqm/", "group": "Đại Học Đừng Học Đại",
    },
    {
        "id": "P2", "title": "Hôm nay là ngày tận thế từng được dự đoán từ 66 năm trước",
        "topic": "Khoa học", "posted_at": "2026-11-13", "label": "real",
        "credibility": 0.85, "sensational": 0.6, "reactions": 215, "comments": 15, "shares": 4,
        "stance": {"support": 0.2, "refute": 0.2, "neutral": 0.6},
        "verdict": "Thật — bài 'Doomsday: Friday, 13 November, A.D. 2026' (von Foerster, Mora, Amiot) "
                   "đăng trên Science ngày 4/11/1960.",
        "sources": ["https://ui.adsabs.harvard.edu/abs/1960Sci...132.1291V/abstract"],
        "url": "https://www.facebook.com/share/p/1CcEBQm6RK/", "group": "Đại Học Đừng Học Đại",
    },
    {
        "id": "P3", "title": "Không phải sinh viên nào cũng được gia đình gửi tiền lên chi tiêu",
        "topic": "Đời sống sinh viên", "posted_at": "2026-09-07", "label": "unverified",
        "credibility": 0.3, "sensational": 0.7, "reactions": 1600, "comments": 14, "shares": 21,
        "stance": {"support": 0.6, "refute": 0.05, "neutral": 0.35},
        "verdict": "Chưa xác minh / nghi ngụy tạo — nguồn mơ hồ ('Tin nhanh VN'), không tìm được bài gốc; "
                   "dạng bài câu cảm xúc thường bị đăng lại.",
        "sources": [],
        "url": "https://www.facebook.com/share/p/1A2GcFsTyg/", "group": "Đại Học Đừng Học Đại",
    },
    {
        "id": "P4", "title": "Anime đã cứu tôi một mạng: xe rơi xuống nước, nhớ kiến thức trong Conan",
        "topic": "Giải trí – An toàn", "posted_at": "2026-11-10", "label": "misleading",
        "credibility": 0.65, "sensational": 0.9, "reactions": 4000, "comments": 44, "shares": 146,
        "stance": {"support": 0.4, "refute": 0.25, "neutral": 0.35},
        "verdict": "Thật nhưng dễ gây hiểu lầm — tài xế Nhật kể trên X ngày 8/11/2026; ADAC khuyến cáo "
                   "không nên chờ nước ngập đầy xe mới mở cửa.",
        "sources": ["https://says.com/my/news/driver-escapes-sinking-car-detective-conan-technique",
                    "https://mein-mmo.de/detektiv-conan-anime-auto-fluss-ertrinken-geretet/"],
        "url": "https://www.facebook.com/share/p/1Q24sST3LL/", "group": "Đại Học Đừng Học Đại",
    },
]

DEFAULT_PARAMS = {
    "n_users": 600,
    "n_communities": 6,
    "homophily": 0.4,
    "min_follow": 6,
    "max_follow": 18,
    "epochs": 6,
    "unfollow_prob": 0.5,
    "stance_gap": 0.35,
    "reach_multiplier": 2.5,
    "engagement_ratio": 0.45,
    "thread_prob": 0.3,
    "no_reciprocal": 0.8,
    "triadic": 0.0,
    "include_follow": 1,
    "chamber_internal": 0.8,
    "chamber_std": 0.16,
}
PARAM_LIMITS = {
    "n_users": (60, 5000), "n_communities": (2, 12), "homophily": (0.0, 0.95), "epochs": (1, 10),
    "unfollow_prob": (0.0, 1.0), "stance_gap": (0.05, 0.8), "engagement_ratio": (0.05, 0.9),
    "thread_prob": (0.0, 1.0), "reach_multiplier": (1.0, 6.0), "include_follow": (0, 1), "triadic": (0.0, 1.0), "no_reciprocal": (0.0, 1.0),
}


def load_posts() -> list[dict]:
    with _lock:
        if os.path.isfile(POSTS_PATH):
            try:
                with open(POSTS_PATH, encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    return data
            except (OSError, ValueError):
                pass
        return copy.deepcopy(DEFAULT_POSTS)


def _write_json(path: str, data, indent=2) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)
    os.replace(tmp, path)


def _hash(p: dict) -> str:
    return hashlib.sha1(json.dumps(p, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _read_json(path: str, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _save_posts(posts: list[dict]) -> None:
    _write_json(POSTS_PATH, posts)
    _write_seed(posts)


def _write_seed(posts: list[dict]) -> None:
    """Ghi bản dùng chung + ghi nhận đã thấy, để lần đồng bộ sau không coi thay đổi của chính máy này là "từ máy khác"."""
    try:
        _write_json(SEED_PATH, posts, indent=1)
        _write_json(SEEN_PATH, {"mtime": os.path.getmtime(SEED_PATH), "bai": {p["id"]: _hash(p) for p in posts}})
    except OSError:
        pass


def sync_from_seed() -> dict:
    """Gộp kho bài dùng chung (app/seed/real_posts.json, đồng bộ qua git) vào kho của máy này.

    So với lần đồng bộ trước: bài mới → thêm; bài bị sửa ở máy khác → cập nhật; bài bị xoá ở máy khác → xoá.
    Bài máy này tự thêm/sửa mà bản chung chưa có thì giữ nguyên. Bản chung không đổi từ lần trước → không làm gì.
    """
    if not os.path.isfile(SEED_PATH):
        return {"them": 0, "sua": 0, "xoa": 0}
    seen = _read_json(SEEN_PATH, {})
    mtime = os.path.getmtime(SEED_PATH)
    if seen.get("mtime") == mtime:
        return {"them": 0, "sua": 0, "xoa": 0}
    seed = _read_json(SEED_PATH, None)
    if not isinstance(seed, list):
        return {"them": 0, "sua": 0, "xoa": 0}
    with _lock:
        cu = seen.get("bai") or {}
        moi = {p["id"]: p for p in seed if isinstance(p, dict) and p.get("id")}
        if not os.path.isfile(POSTS_PATH):
            local, n = list(moi.values()), {"them": len(moi), "sua": 0, "xoa": 0}
        else:
            local = _read_json(POSTS_PATH, [])
            if not isinstance(local, list):
                local = []
            n = {"them": 0, "sua": 0, "xoa": 0}
            out = []
            for p in local:
                pid = p.get("id")
                if pid in moi:
                    sp = moi[pid]
                    if _hash(sp) != cu.get(pid) and _hash(sp) != _hash(p):
                        out.append(sp); n["sua"] += 1
                    else:
                        out.append(p)
                elif pid in cu and _hash(p) == cu[pid]:
                    n["xoa"] += 1
                else:
                    out.append(p)
            have = {p.get("id") for p in out}
            for pid, sp in moi.items():
                if pid not in have and pid not in cu:
                    out.append(sp); n["them"] += 1
            local = out
        if any(n.values()) or not os.path.isfile(POSTS_PATH):
            _write_json(POSTS_PATH, local)
        _write_json(SEEN_PATH, {"mtime": mtime, "bai": {pid: _hash(p) for pid, p in moi.items()}})
    return n


def _num(v, lo, hi, default):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, x))


def clean_post(p: dict) -> dict:
    """Chuẩn hoá 1 bài do người dùng nhập. Ném ValueError nếu thiếu thông tin bắt buộc."""
    title = str(p.get("title") or "").strip()
    topic = str(p.get("topic") or "").strip()
    if not title:
        raise ValueError("Thiếu tiêu đề bài viết.")
    if not topic:
        raise ValueError("Thiếu chủ đề.")
    label = p.get("label") if p.get("label") in LABELS else "unverified"
    default_cred = {"real": 0.9, "fake": 0.1, "unverified": 0.3, "misleading": 0.6}[label]
    st = p.get("stance") or {}
    s, r, n = (_num(st.get(k), 0, 1, d) for k, d in (("support", 0.4), ("refute", 0.2), ("neutral", 0.4)))
    tot = s + r + n or 1.0
    reactions = int(_num(p.get("reactions"), 0, 10_000_000, 0))
    comments = int(_num(p.get("comments"), 0, 10_000_000, 0))
    shares = int(_num(p.get("shares"), 0, 10_000_000, 0))
    uoc_luong = bool(p.get("uoc_luong"))
    if reactions + comments + shares <= 0 and not uoc_luong:
        raise ValueError("Cần ít nhất 1 tương tác (cảm xúc / bình luận / chia sẻ), hoặc đánh dấu \"chưa có số — ước lượng\".")
    srcs = p.get("sources") or []
    if isinstance(srcs, str):
        srcs = [x.strip() for x in srcs.replace(",", "\n").splitlines() if x.strip()]
    return {
        "id": str(p.get("id") or "").strip()[:20],
        "title": title[:300], "topic": topic[:80],
        "posted_at": str(p.get("posted_at") or "")[:10],
        "label": label,
        "credibility": round(_num(p.get("credibility"), 0, 1, default_cred), 3),
        "sensational": round(_num(p.get("sensational"), 0, 1, 0.6), 3),
        "reactions": reactions, "comments": comments, "shares": shares,
        "stance": {"support": round(s / tot, 3), "refute": round(r / tot, 3), "neutral": round(n / tot, 3)},
        "verdict": str(p.get("verdict") or "")[:1000],
        "sources": [str(x)[:500] for x in srcs[:10]],
        "url": str(p.get("url") or "")[:500],
        "group": str(p.get("group") or "")[:120],
        "bo": str(p.get("bo") or "Khác").strip()[:80] or "Khác",
        "uoc_luong": uoc_luong,
    }


def upsert_post(p: dict) -> dict:
    post = clean_post(p)
    posts = load_posts()
    with _lock:
        ids = {x["id"] for x in posts}
        if not post["id"] or post["id"] not in ids:
            if not post["id"]:
                k = len(posts) + 1
                while f"P{k}" in ids:
                    k += 1
                post["id"] = f"P{k}"
            posts.append(post)
        else:
            posts = [post if x["id"] == post["id"] else x for x in posts]
        _save_posts(posts)
    return post


def delete_post(pid: str) -> bool:
    posts = load_posts()
    with _lock:
        rest = [x for x in posts if x["id"] != pid]
        if len(rest) == len(posts):
            return False
        _save_posts(rest)
    return True


def reset_posts() -> list[dict]:
    with _lock:
        if os.path.isfile(POSTS_PATH):
            os.remove(POSTS_PATH)
        _write_seed(copy.deepcopy(DEFAULT_POSTS))
    return copy.deepcopy(DEFAULT_POSTS)


def clean_params(raw: dict | None) -> dict:
    p = dict(DEFAULT_PARAMS)
    for k, v in (raw or {}).items():
        if k in PARAM_LIMITS:
            lo, hi = PARAM_LIMITS[k]
            x = _num(v, lo, hi, p[k])
            p[k] = int(round(x)) if isinstance(DEFAULT_PARAMS[k], int) else x
    return p


def binary_label(post: dict) -> str:
    """Nhãn fake/real cho pipeline: độ tin cậy < 0.5 (giả / chưa xác minh) → fake."""
    return "fake" if post.get("label") == "fake" or float(post.get("credibility", 0.5)) < 0.5 else "real"


def _clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else hi if x > hi else x


def _build_population(posts, p, rnd):
    topics = sorted({x["topic"] for x in posts})
    K = p["n_communities"]
    comms = []
    by_cred = sorted(posts, key=lambda x: x["credibility"])
    for c in range(K):
        susc = 0.15 + 0.7 * c / max(1, K - 1)
        ext = abs(susc - 0.5) * 2
        focus = (by_cred[0] if susc >= 0.5 else by_cred[-1])["topic"]
        interest = {t: (1.0 if t == focus else (0.3 + 0.7 * rnd.random()) * (1 - 0.75 * ext)) for t in topics}
        comms.append({"id": c, "susc": susc, "interest": interest})
    extreme = [abs(c["susc"] - 0.5) * 2 for c in comms]
    weights = [1 - 0.45 * e for e in extreme]
    cum, acc = [], 0.0
    for w in weights:
        acc += w
        cum.append(acc)
    users = []
    for i in range(p["n_users"]):
        x = (i + 0.5) / p["n_users"] * acc
        c = next(k for k, v in enumerate(cum) if x <= v)
        users.append({
            "idx": i, "community": c,
            "susc": _clamp(rnd.gauss(comms[c]["susc"], 0.1)),
            "activity": _clamp(math.exp(rnd.gauss(0, 0.5)) / 2, 0.1, 1.5),
            "interest": {t: _clamp(comms[c]["interest"][t] + rnd.gauss(0, 0.15), 0.05, 1) for t in topics},
        })
    by_com = [[u for u in users if u["community"] == c] for c in range(K)]
    following = []
    following_rev = [set() for _ in users]
    for u in users:
        k = rnd.randint(p["min_follow"], p["max_follow"])
        s, guard = set(), 0
        while len(s) < k and guard < k * 10:
            guard += 1
            h = _clamp(p["homophily"] + 0.45 * extreme[u["community"]], 0, 0.97)
            pool = by_com[u["community"]] if rnd.random() < h else users
            v = rnd.choice(pool)
            if v["idx"] != u["idx"] and not (u["idx"] in following_rev[v["idx"]] and rnd.random() < p["no_reciprocal"]):
                s.add(v["idx"])
                following_rev[u["idx"]].add(v["idx"])
        following.append(s)
    return users, comms, following


def _followers(following, n):
    f = [[] for _ in range(n)]
    for u, s in enumerate(following):
        for v in s:
            f[v].append(u)
    return f


def _cascade(post, base, users, comms, following, followers, p, rnd, target, stop_at=None):
    """Lan truyền 1 bài theo thời gian (phút kể từ lúc đăng).
    Sự kiện: (u, src, relation, stance, phút, cid, cid_cha, loại) — loại: react / comment / reply /
    share / debunk / react_back. cid = mã bình luận (để dựng chuỗi trả lời), None nếu không phải bình luận."""
    n = len(users)
    exposed = [False] * n
    engaged = [False] * n
    events = []
    total = max(1, post["reactions"] + post["comments"] + post["shares"])
    share_rate, comment_rate = post["shares"] / total, post["comments"] / total
    topic = post["topic"]
    author_com = int(round((1 - post["credibility"]) * (len(comms) - 1)))
    author = rnd.choice([u["idx"] for u in users if u["community"] == author_com])
    exposed[author] = True

    feed = min(n - 1, int(round(target * p["reach_multiplier"])))
    ranked = heapq.nlargest(feed, ((rnd.random() ** (1 / u["interest"][topic]), u["idx"])
                                   for u in users if u["idx"] != author))
    heap = []
    seq = 0
    for _, i in ranked:
        exposed[i] = True
        heapq.heappush(heap, (rnd.expovariate(1 / 150), seq, i, author, 1))
        seq += 1
    for f in followers[author]:
        if not exposed[f]:
            exposed[f] = True
            heapq.heappush(heap, (rnd.expovariate(1 / 60), seq, f, author, 1))
            seq += 1

    comments = []
    cid_next = 0
    sens = 0.5 + post["sensational"]
    n_eng = 0
    while heap:
        t_seen, _, u, src, frame = heapq.heappop(heap)
        user = users[u]
        if engaged[u]:
            continue
        p_eng = _clamp(base * user["activity"] * user["interest"][topic] * sens)
        if rnd.random() >= p_eng:
            continue
        engaged[u] = True
        n_eng += 1
        if stop_at is not None and n_eng >= stop_at:
            events.append((u, src, "reaction", "neutral", t_seen, None, None, "react"))
            break
        t = t_seen + rnd.expovariate(1 / 15)
        belief = post["credibility"] + (1 - post["credibility"]) * user["susc"]
        ws = post["stance"]["support"] * (0.5 + belief)
        wr = post["stance"]["refute"] * (1.5 - belief)
        wn = post["stance"]["neutral"]
        if frame < 0:
            ws, wr = ws * 0.5, wr * 1.8
        r = rnd.random() * (ws + wr + wn)
        stance = "support" if r < ws else "refute" if r < ws + wr else "neutral"
        rr = rnd.random()
        if stance == "support" and rr < share_rate * 4:
            events.append((u, src, "retweet", stance, t, None, None, "share"))
            for f in followers[u]:
                if not exposed[f]:
                    exposed[f] = True
                    heapq.heappush(heap, (t + rnd.expovariate(1 / 45), seq, f, u, 1))
                    seq += 1
            continue
        if stance == "refute" and post["credibility"] < 0.5 and rr < share_rate * 2:
            events.append((u, src, "quote", stance, t, None, None, "debunk"))
            for f in followers[u]:
                if not exposed[f]:
                    exposed[f] = True
                    heapq.heappush(heap, (t + rnd.expovariate(1 / 45), seq, f, u, -1))
                    seq += 1
            continue
        if rr < comment_rate * 4 + (0.3 if stance == "refute" else 0):
            cid = cid_next
            cid_next += 1
            events.append((u, src, "reply", stance, t, cid, None, "comment"))
            earlier = [c for c in comments if c[3] <= t and c[1] != u]
            if earlier and rnd.random() < p["thread_prob"]:
                pref = [c for c in earlier if c[1] in following[u] and c[2] == stance]
                same = [c for c in earlier if c[2] == stance]
                other = [c for c in earlier if c[2] != stance]
                picked = set()
                for _ in range(1 + int(rnd.random() < 0.5)):
                    pool = pref if pref and rnd.random() < 0.7 else same if same and rnd.random() < 0.8 else other
                    pool = [c for c in pool if c[0] not in picked]
                    if not pool:
                        break
                    pc = rnd.choice(pool)
                    picked.add(pc[0])
                    tr = max(t, pc[3]) + rnd.expovariate(1 / 25)
                    rid = cid_next
                    cid_next += 1
                    events.append((u, pc[1], "reply", stance, tr, rid, pc[0], "reply"))
                    if pc[2] == stance and rnd.random() < 0.6:
                        events.append((pc[1], u, "reaction", pc[2], tr + rnd.expovariate(1 / 20), None, rid,
                                       "react_back"))
            comments.append((cid, u, stance, t))
            continue
        events.append((u, src, "reaction", stance, t, None, None, "react"))
    return events, exposed, author


def _calibrate(post, target, users, comms, following, followers, p, seed, prev=None):
    lo, hi, steps = (0.0, 1.0, 14) if prev is None else (max(0.0, prev * 0.5), min(1.0, prev * 1.5 + 0.05), 7)
    mid = (lo + hi) / 2
    for _ in range(steps):
        mid = (lo + hi) / 2
        ev, _, _ = _cascade(post, mid, users, comms, following, followers, p, random.Random(seed), target,
                            stop_at=target)
        engaged = len({e[0] for e in ev})
        if engaged < target:
            lo = mid
            if engaged >= target * 0.97:
                break
        else:
            hi = mid
    return mid


def _rewire(events, users, following, p, rnd):
    changes = 0

    def replace(ui, vi):
        nonlocal changes
        following[ui].discard(vi)
        u = users[ui]
        best, gap = -1, 9.0
        fof = [x for v in following[ui] for x in following[v]]
        for _ in range(20):
            w = users[rnd.choice(fof)] if fof and rnd.random() < p["triadic"] else rnd.choice(users)
            g = abs(w["susc"] - u["susc"])
            if w["idx"] != ui and w["idx"] not in following[ui] and g < gap \
                    and not (ui in following[w["idx"]] and rnd.random() < p["no_reciprocal"]):
                best, gap = w["idx"], g
        if best >= 0:
            following[ui].add(best)
        changes += 1

    for u, src, _typ, stance, *_ in events:
        if stance == "refute" and src in following[u] \
                and abs(users[u]["susc"] - users[src]["susc"]) >= p["stance_gap"] * 0.5 \
                and rnd.random() < p["unfollow_prob"]:
            replace(u, src)
    for u in users:
        for v in list(following[u["idx"]]):
            if abs(users[v]["susc"] - u["susc"]) >= p["stance_gap"] and rnd.random() < p["unfollow_prob"]:
                replace(u["idx"], v)
    nxt = []
    for u in users:
        fs = following[u["idx"]]
        if not fs:
            nxt.append(u["susc"])
            continue
        m = sum(users[v]["susc"] for v in fs) / len(fs)
        nxt.append(_clamp(u["susc"] + 0.15 * (m - u["susc"])))
    for u, x in zip(users, nxt):
        u["susc"] = x
    return changes


def _leaning(x: float) -> str:
    return "dễ tin" if x >= 0.55 else "hay phản biện" if x <= 0.35 else "trung dung"


def _ground_truth(users, comms, following, p):
    out = []
    for c in comms:
        mem = [u for u in users if u["community"] == c["id"]]
        internal = out_n = 0
        for u in mem:
            for v in following[u["idx"]]:
                out_n += 1
                internal += users[v]["community"] == c["id"]
        vals = [u["susc"] for u in mem]
        mean = sum(vals) / len(vals)
        std = math.sqrt(sum((x - mean) ** 2 for x in vals) / len(vals))
        ratio = internal / out_n if out_n else 0.0
        out.append({"cong_dong": c["id"], "so_nguoi": len(mem), "ty_le_noi_bo": round(ratio, 3),
                    "muc_de_tin_tb": round(mean, 3), "do_lech_quan_diem": round(std, 3),
                    "la_buong": bool(ratio >= p["chamber_internal"] and std <= p["chamber_std"]),
                    "khuynh_huong": _leaning(mean)})
    return out


_cache: dict = {}


def _key(posts, p, seed):
    return hashlib.sha1(json.dumps([posts, p, seed], sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _estimate_counts(posts: list[dict]) -> tuple[list[dict], list[str]]:
    """Bài chưa có số tương tác thật (uoc_luong) → ước lượng từ trung vị các bài có số thật trong lượt
    mô phỏng (1.500 nếu không có bài nào), nhân theo mức giật gân; tỉ lệ chia sẻ cao hơn với tin giả."""
    known = sorted(x["reactions"] + x["comments"] + x["shares"] for x in posts
                   if not x.get("uoc_luong") and x["reactions"] + x["comments"] + x["shares"] > 0)
    med = known[len(known) // 2] if known else 1500
    out, est_ids = [], []
    for x in posts:
        if x.get("uoc_luong") or x["reactions"] + x["comments"] + x["shares"] <= 0:
            tot = max(50, round(med * (0.4 + x.get("sensational", 0.6))))
            sh = {"fake": 0.05, "misleading": 0.04, "unverified": 0.045}.get(x["label"], 0.025)
            x = {**x, "comments": round(tot * 0.08), "shares": round(tot * sh)}
            x["reactions"] = tot - x["comments"] - x["shares"]
            est_ids.append(x["id"])
        out.append(x)
    return out, est_ids


def _fmt_age(minutes: float) -> str:
    m = int(minutes)
    if m < 60:
        return f"{max(1, m)} phút"
    if m < 1440:
        return f"{m // 60} giờ"
    return f"{m // 1440} ngày"


def simulate(posts: list[dict], params: dict | None = None, seed: int = 42) -> dict:
    """Chạy mô phỏng. Trả về {"df": DataFrame cạnh, "report": dict thống kê + đáp án}."""
    from . import comment_gen as cg
    if not posts:
        raise ValueError("Chưa chọn bài viết nào.")
    p = clean_params(params)
    key = _key(posts, p, seed)
    if key in _cache:
        return _cache[key]
    posts, est_ids = _estimate_counts(posts)
    rnd = random.Random(seed)
    users, comms, following = _build_population(posts, p, rnd)
    rs = random.Random(seed + 7)
    for u in users:
        u["style"] = rs.choices(cg.STYLES, cg.STYLE_WEIGHTS)[0]
    totals = [x["reactions"] + x["comments"] + x["shares"] for x in posts]
    scale = p["engagement_ratio"] * p["n_users"] / max(totals)
    targets = [max(5, round(t * scale)) for t in totals]

    run, log, bases = [], [], [None] * len(posts)
    for ep in range(p["epochs"]):
        fol = _followers(following, p["n_users"])
        run = []
        for i, post in enumerate(posts):
            s = seed + 101 * (i + 1) + ep
            base = _calibrate(post, targets[i], users, comms, following, fol, p, s, bases[i])
            bases[i] = base
            ev, exposed, author = _cascade(post, base, users, comms, following, fol, p, random.Random(s), targets[i])
            run.append((post, base, ev, exposed, author))
        all_ev = [e for r in run for e in r[2]]
        ch = _rewire(all_ev, users, following, p, rnd) if ep < p["epochs"] - 1 else 0
        log.append({"epoch": ep + 1, "tuong_tac": len(all_ev), "doi_theo_doi": ch})

    truth = _ground_truth(users, comms, following, p)
    chambers = {t["cong_dong"] for t in truth if t["la_buong"]}
    uid = lambda i: f"u{i:04d}"

    rows, post_stats = [], []
    for i, (post, base, ev, exposed, author) in enumerate(run):
        t0 = datetime.fromisoformat(post["posted_at"]) if post.get("posted_at") else datetime(2026, 1, 1)
        lab = binary_label(post)
        kind = cg.post_kind(post)
        rt = random.Random(seed * 31 + i)
        texts, likes = {}, {}
        parent_stance = {e[5]: e[3] for e in ev if e[5] is not None}
        for e in ev:
            u, v, typ, stance, t, cid, pcid, kd = e
            st = users[u]["style"]
            if kd == "comment":
                tag = uid(rt.choice(list(following[u]))) if following[u] else None
                texts[id(e)] = cg.comment(post, kind, stance, st, rt, tag)
            elif kd == "reply":
                texts[id(e)] = cg.reply(stance, parent_stance.get(pcid, "neutral"), st, rt, kind)
            elif kd in ("share", "debunk"):
                texts[id(e)] = cg.share_caption(kd == "debunk", st, rt, kind)
            elif kd == "react_back" and pcid is not None:
                likes[pcid] = likes.get(pcid, 0) + 1
        for e in sorted(ev, key=lambda x: x[4]):
            u, v, typ, stance, t, cid, pcid, kd = e
            rows.append({"source": uid(u), "target": uid(v), "relation": typ, "event_id": post["id"],
                         "label": lab, "content": post["title"],
                         "timestamp": (t0 + timedelta(minutes=t)).isoformat(timespec="minutes"),
                         "source_stance": _leaning(users[u]["susc"]),
                         "target_stance": _leaning(users[v]["susc"]),
                         "chu_de": post["topic"], "lap_truong": stance, "nhan_kiem_chung": post["label"],
                         "binh_luan": texts.get(id(e), "")})
        cmts = [e for e in ev if e[7] == "comment"]
        reps = {}
        for e in ev:
            if e[7] == "reply":
                reps.setdefault(e[6], []).append(e)
        for c in cmts:
            likes[c[5]] = likes.get(c[5], 0) + sum(1 for r in reps.get(c[5], []) if r[3] == c[3])
        def _c(e):
            return {"nguoi": uid(e[0]), "giong": cg.STYLE_VI[users[e[0]]["style"]], "lap_truong": e[3],
                    "noi_dung": texts.get(id(e), ""), "sau": _fmt_age(e[4]), "thich": likes.get(e[5], 0)}
        top = sorted(cmts, key=lambda e: (-(likes.get(e[5], 0) + 2 * len(reps.get(e[5], []))), e[4]))[:8]
        sample = [{**_c(c), "tra_loi": [_c(r) for r in sorted(reps.get(c[5], []), key=lambda x: x[4])[:3]]}
                  for c in top]
        shares_ev = [e for e in ev if e[7] in ("share", "debunk")]
        share_sample = [{"nguoi": uid(e[0]), "bac_bo": e[7] == "debunk", "noi_dung": texts.get(id(e), ""),
                         "sau": _fmt_age(e[4])} for e in sorted(shares_ev, key=lambda x: x[4])[:5]]
        times = sorted(e[4] for e in ev)
        t90 = times[int(0.9 * (len(times) - 1))] if times else 0

        by_type = {"reaction": 0, "reply": 0, "retweet": 0, "quote": 0}
        by_stance = {"support": 0, "refute": 0, "neutral": 0}
        for e in ev:
            by_type[e[2]] += 1
            by_stance[e[3]] += 1
        exp_by_com = [0] * p["n_communities"]
        for idx, x in enumerate(exposed):
            if x:
                exp_by_com[users[idx]["community"]] += 1
        n_exp = sum(exp_by_com)
        in_ch = sum(exp_by_com[c] for c in chambers)
        eng_users = {e[0] for e in ev}
        believers = sum(1 for e in ev if e[3] == "support")
        post_stats.append({
            "id": post["id"], "tieu_de": post["title"], "chu_de": post["topic"], "nhan": post["label"],
            "bo": post.get("bo", ""), "uoc_luong": post["id"] in est_ids,
            "nhan_pipeline": lab, "do_tin_cay": post["credibility"],
            "that": {"reactions": post["reactions"], "comments": post["comments"], "shares": post["shares"]},
            "muc_tieu": targets[i], "nguoi_tuong_tac": len(eng_users), "so_canh": len(ev),
            "theo_loai": by_type, "theo_lap_truong": by_stance,
            "tiep_xuc": n_exp, "tiep_xuc_trong_buong_pct": round(100 * in_ch / n_exp, 1) if n_exp else 0.0,
            "tiep_xuc_theo_cong_dong": exp_by_com,
            "ty_le_tin_pct": round(100 * believers / max(1, len(ev)), 1),
            "nguoi_dang": uid(author), "he_so_hieu_chinh": round(base, 4),
            "so_binh_luan": len(cmts), "so_tra_loi": sum(len(v) for v in reps.values()),
            "so_chia_se": sum(1 for e in shares_ev if e[7] == "share"),
            "so_chia_se_bac_bo": sum(1 for e in shares_ev if e[7] == "debunk"),
            "lan_truyen_90pct": _fmt_age(t90),
            "binh_luan_mau": sample, "chia_se_mau": share_sample,
        })

    if p["include_follow"]:
        active = {e[0] for r in run for e in r[2]} | {r[4] for r in run}
        fake_spreader = {e[0] for r in run if binary_label(r[0]) == "fake" for e in r[2] if e[3] == "support"}
        fake_spreader |= {r[4] for r in run if binary_label(r[0]) == "fake"}
        t_end = datetime(2026, 11, 15)
        dom = {}
        for r in run:
            for e in r[2]:
                dom.setdefault(e[0], {}).setdefault(r[0]["topic"], 0)
                dom[e[0]][r[0]["topic"]] += 1
        dom_topic = {u: max(d, key=d.get) for u, d in dom.items()}
        for r in run:
            dom_topic.setdefault(r[4], r[0]["topic"])
        for u in sorted(active):
            for v in sorted(following[u]):
                if v in active:
                    rows.append({"source": uid(u), "target": uid(v), "relation": "follow", "event_id": "follow",
                                 "label": "fake" if v in fake_spreader else "real", "content": "",
                                 "timestamp": t_end.isoformat(timespec="minutes"),
                                 "source_stance": _leaning(users[u]["susc"]),
                                 "target_stance": _leaning(users[v]["susc"]),
                                 "chu_de": dom_topic.get(v, ""), "lap_truong": "", "nhan_kiem_chung": "",
                                 "binh_luan": ""})
    df = pd.DataFrame(rows)
    if len(df):
        df = df[df["source"] != df["target"]].reset_index(drop=True)
    nodes = [{"id": uid(u["idx"]), "cong_dong": u["community"], "muc_de_tin": round(u["susc"], 3),
              "giong": cg.STYLE_VI[u["style"]],
              "buong_dap_an": u["community"] if u["community"] in chambers else None} for u in users]
    report = {
        "tao_luc": datetime.now().isoformat(timespec="seconds"),
        "seed": seed, "tham_so": p, "he_so_co_gian": round(scale, 6), "epochs": log,
        "bai_viet": post_stats, "dap_an_buong": truth, "nut": nodes, "bai_uoc_luong": est_ids,
        "so_dong": int(len(df)), "so_nguoi_dung": int(len(set(df["source"]) | set(df["target"]))) if len(df) else 0,
        "y_nghia_canh": "A → B: A tương tác (cảm xúc / trả lời / retweet = chia sẻ / quote = chia sẻ kèm bác bỏ) "
                        "với nội dung do B đăng, chia sẻ hoặc bình luận.",
        "ghi_chu": "Người dùng hoàn toàn ẩn danh, sinh ra bởi mô phỏng; bình luận do bộ sinh mẫu câu tạo ra, không "
                   "phải bình luận thật. Số tương tác của bài có đánh dấu \"ước lượng\" không phải số thật.",
    }
    res = {"df": df, "report": report}
    if len(_cache) > 16:
        _cache.clear()
    _cache[key] = res
    return res


def save_report(stored_filename: str, report: dict) -> None:
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, os.path.basename(stored_filename) + ".json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


def load_report(stored_filename: str) -> dict | None:
    path = os.path.join(REPORT_DIR, os.path.basename(stored_filename) + ".json")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def nodes_csv(report: dict) -> str:
    lines = ["id,cong_dong,muc_de_tin,buong_dap_an"]
    for n in report.get("nut", []):
        lines.append(f"{n['id']},{n['cong_dong']},{n['muc_de_tin']},{'' if n['buong_dap_an'] is None else n['buong_dap_an']}")
    return "\n".join(lines)
