"""
social_world_sim.py
===================
Mô phỏng mạng xã hội quy mô lớn (mặc định 20.000, tối đa 50.000 người dùng ẩn danh) chạy trên kho bài post_pool.py.

Các bước:
  1. _topics, _communities   chủ đề và cộng đồng, gồm cộng đồng thường và cộng đồng buồng thiết kế.
  2. _users                  vai trò (người thường, người im lặng, KOL, trang tin, bot, người kiểm chứng, người hay cãi),
                             mức hoạt động, sở thích và quan điểm theo từng chủ đề.
  3. _follow_graph           đồ thị theo dõi có hướng, buồng có vòng theo dõi nội bộ.
  4. _assign_authors         phân người đăng cho từng bài.
  5. _cascade                lan truyền một bài: người thấy bài chọn bỏ qua, thả cảm xúc, bình luận, chia sẻ hoặc chia sẻ
                             kèm bác bỏ. Chia sẻ mở làn sóng mới.
  6. _rewire                 sau mỗi giai đoạn bỏ theo dõi người bất đồng, theo dõi người đồng quan điểm, quan điểm dịch dần.
     _join_schedule, _grow, _triadic, _drift   mạng tự lớn: tham gia theo lời mời, theo dõi bạn của bạn, sở thích thay
                             đổi theo tương tác, người ít hoạt động rời mạng.
  7. _ground_truth           đáp án buồng đo trên mạng cuối cùng, kèm cờ "buồng thiết kế".
  8. simulate                xuất bảng cạnh cùng định dạng dữ liệu đầu vào của EchoScope và báo cáo.

Cạnh A → B là A tương tác với nội dung của B. Không dùng dữ liệu người dùng thật, bình luận sinh từ mẫu câu.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from . import comment_gen as cg
from . import post_pool as pp

_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")
REPORT_DIR = os.path.join(_DATA_DIR, "social_world_sims")

ROLES = ("thuong", "im_lang", "kol", "trang_tin", "bot", "kiem_chung", "hay_cai")
ROLE_VI = {"thuong": "Người dùng thường", "im_lang": "Người im lặng (chỉ xem, thả cảm xúc)", "kol": "người có ảnh hưởng / người có ảnh hưởng",
           "trang_tin": "Trang tin / fanpage", "bot": "Tài khoản tài khoản tự động / tin rác", "kiem_chung": "Người kiểm chứng",
           "hay_cai": "Người hay tranh cãi"}
REACTIONS_SUPPORT = ("thich", "phan_no", "buon", "wow")
REACTIONS_REFUTE = ("haha", "phan_no", "thich")
REACTIONS_NEUTRAL = ("thich", "thuong", "haha", "wow")
REACTIONS_JUNK = ("thich", "haha", "thuong")
REACT_VI = {"thich": "Thích", "thuong": "Thương thương", "haha": "Haha", "wow": "Wow", "buon": "Buồn", "phan_no": "Phẫn nộ"}

DEFAULT_PARAMS = {
    "n_users": 20000,
    "n_communities": 80,
    "n_chambers": 6,
    "chamber_size_min": 150,
    "chamber_size_max": 450,
    "skeptic_chambers": 1,
    "follow_mean": 22,
    "homophily_main": 0.85,
    "homophily_chamber": 0.92,
    "reciprocity_main": 0.08,
    "reciprocity_chamber": 0.12,
    "lurker_visibility": 0.01,
    "chamber_activity": 2.0,
    "chamber_ring": 3,
    "junk_posts": 1500,
    "tin_rac": 1,
    "junk_appeal": 3.0,
    "variants_fake": 4,
    "variants_real": 2,
    "external_posts": 6000,
    "chamber_from_candidates": 1,
    "days": 60,
    "epochs": 6,
    "growth_frac": 0.3,
    "join_via_friend": 0.7,
    "invite_follows": 5,
    "triadic_prob": 0.15,
    "interest_drift": 0.15,
    "churn_frac": 0.02,
    "tag_prob": 0.08,
    "diurnal": 1,
    "algo_bias": 0.6,
    "backfire": 0.03,
    "emergent_frac": 0.1,
    "conformity": 0.2,
    "group_polarization": 0.05,
    "selective_unfollow": 0.3,
    "eng_base": 0.06,
    "share_base": 0.1,
    "comment_base": 0.14,
    "quote_base": 0.25,
    "thread_prob": 0.35,
    "comment_like": 1.2,
    "algo_reach": 120,
    "group_feed": 0.85,
    "chamber_inflow": 0.25,
    "max_waves": 5,
    "max_exposure_frac": 0.3,
    "unfollow_prob": 0.4,
    "new_follow_prob": 0.25,
    "stance_gap": 0.9,
    "influence": 0.04,
    "confidence": 0.8,
    "include_follow": 1,
    "text": 1,
    "chamber_internal": 0.75,
    "chamber_std": 0.25,
    "chamber_extreme": 0.45,
}
PARAM_LIMITS = {
    "n_users": (1000, 50000), "n_communities": (6, 120), "n_chambers": (-1, 30), "chamber_size_min": (30, 5000),
    "chamber_size_max": (30, 5000), "skeptic_chambers": (0, 10), "follow_mean": (5, 80),
    "homophily_main": (0.0, 0.99), "homophily_chamber": (0.0, 0.99), "reciprocity_main": (0.0, 0.9),
    "reciprocity_chamber": (0.0, 0.9), "chamber_ring": (0, 10), "chamber_activity": (0.5, 5.0), "lurker_visibility": (0.0, 1.0), "junk_posts": (0, 20000), "tin_rac": (0, 1), "junk_appeal": (0.0, 10.0),
    "variants_fake": (0, 10), "variants_real": (0, 10), "external_posts": (0, 20000),
    "chamber_from_candidates": (0, 1), "days": (7, 365), "epochs": (1, 12),
    "growth_frac": (0.0, 0.8), "join_via_friend": (0.0, 1.0), "invite_follows": (0, 30), "triadic_prob": (0.0, 1.0),
    "interest_drift": (0.0, 1.0), "churn_frac": (0.0, 0.3), "tag_prob": (0.0, 1.0), "diurnal": (0, 1),
    "algo_bias": (0.0, 3.0), "backfire": (0.0, 0.3), "emergent_frac": (0.0, 0.5), "conformity": (0.0, 1.0),
    "group_polarization": (0.0, 0.3), "selective_unfollow": (0.0, 1.0),
    "eng_base": (0.005, 0.5), "share_base": (0.0, 1.0), "comment_base": (0.0, 1.0), "quote_base": (0.0, 1.0),
    "thread_prob": (0.0, 1.0), "comment_like": (0.0, 10.0), "algo_reach": (0, 5000), "group_feed": (0.0, 1.0),
    "chamber_inflow": (0.0, 1.0), "max_waves": (1, 10),
    "max_exposure_frac": (0.01, 1.0), "unfollow_prob": (0.0, 1.0), "new_follow_prob": (0.0, 1.0),
    "stance_gap": (0.1, 2.0), "influence": (0.0, 0.5), "confidence": (0.1, 2.0), "include_follow": (0, 1),
    "text": (0, 1), "chamber_internal": (0.0, 1.0), "chamber_std": (0.0, 1.0), "chamber_extreme": (0.0, 1.0),
}
PRESETS = {
    "nho": {"n_users": 5000, "n_communities": 30, "n_chambers": 3, "junk_posts": 600},
    "chuan": {"n_users": 20000, "n_communities": 80, "n_chambers": 6},
    "lon": {"n_users": 50000, "n_communities": 120, "n_chambers": 12, "junk_posts": 3000, "follow_mean": 20},
    "mxh": {"n_users": 40000, "n_communities": 120, "n_chambers": 10, "junk_posts": 2500, "external_posts": 10000,
            "follow_mean": 20, "emergent_frac": 0.08, "epochs": 8},
}

_cache: dict = {}

MIN_TOPICS = 2
MIN_POSTS_PER_TOPIC = 20
WEIGHT_LIMITS = (0.1, 5.0)
CHAMBER_KINDS = ("de_tin", "phan_bac")


def _clean_topic_choice(raw: dict, p: dict) -> None:
    def name(v):
        return str(v).strip()[:120] if v is not None else ""
    chon = raw.get("chu_de_chon")
    if isinstance(chon, (list, tuple)):
        xs = list(dict.fromkeys(n for n in map(name, chon) if n))[:200]
        if xs:
            p["chu_de_chon"] = sorted(xs)
    tt = raw.get("ty_trong")
    if isinstance(tt, dict):
        w = {}
        for k, v in tt.items():
            try:
                x = float(v)
            except (TypeError, ValueError):
                continue
            x = round(min(WEIGHT_LIMITS[1], max(WEIGHT_LIMITS[0], x)), 2)
            if name(k) and x != 1.0:
                w[name(k)] = x
        if p.get("chu_de_chon"):
            w = {k: v for k, v in w.items() if k in p["chu_de_chon"]}
        if w:
            p["ty_trong"] = dict(sorted(w.items()))
    bd = raw.get("buong_chi_dinh")
    if isinstance(bd, (list, tuple)):
        rows = []
        for r in bd:
            if not isinstance(r, dict) or not name(r.get("chu_de")):
                continue
            kieu = r.get("kieu") if r.get("kieu") in CHAMBER_KINDS else "de_tin"
            rows.append({"chu_de": name(r.get("chu_de")), "kieu": kieu})
        if rows:
            if len(rows) > min(PARAM_LIMITS["n_chambers"][1], p["n_communities"] - 2):
                raise ValueError(f"Chỉ định tối đa {min(PARAM_LIMITS['n_chambers'][1], p['n_communities'] - 2)} buồng "
                                 f"(số cộng đồng tiềm ẩn hiện là {p['n_communities']}, phải còn ít nhất 2 cộng đồng thường).")
            p["buong_chi_dinh"] = rows
            p["n_chambers"] = len(rows)
            p["skeptic_chambers"] = sum(1 for r in rows if r["kieu"] == "phan_bac")


def clean_params(raw: dict | None) -> dict:
    p = dict(DEFAULT_PARAMS)
    for k, v in (raw or {}).items():
        if k not in DEFAULT_PARAMS:
            continue
        try:
            x = float(v)
        except (TypeError, ValueError):
            continue
        lo, hi = PARAM_LIMITS[k]
        x = min(hi, max(lo, x))
        p[k] = int(round(x)) if isinstance(DEFAULT_PARAMS[k], int) else x
    p["chamber_size_max"] = max(p["chamber_size_max"], p["chamber_size_min"])
    p["n_communities"] = min(p["n_communities"], max(6, p["n_users"] // 40))
    p["n_chambers"] = min(p["n_chambers"], p["n_communities"] - 2)
    if p["n_chambers"] >= 0:
        p["skeptic_chambers"] = min(p["skeptic_chambers"], p["n_chambers"])
    _clean_topic_choice(raw or {}, p)
    return p


def make_pool(posts: list[dict], p: dict, seed: int = 42) -> list[dict]:
    """Kho bài cho một lần mô phỏng; chọn chủ đề thì chỉ lấy bài của các chủ đề đó (cả bài ngoài lẫn bài thật)."""
    return pp.build_pool(posts, seed=seed, variants_fake=p["variants_fake"], variants_real=p["variants_real"],
                         n_junk=p["junk_posts"] if p.get("tin_rac", 1) else 0, n_external=p["external_posts"],
                         topics=p.get("chu_de_chon"))


def topic_catalog(posts: list[dict]) -> list[dict]:
    """Mọi chủ đề có thể đưa vào mô phỏng: số bài sẵn có (bài thật + biến thể + toàn bộ bài ngoài của chủ đề), tỉ lệ
    bài cổ xuý tin giả / sai lệch, chủ đề có phải ứng viên buồng không. Xếp theo số bài giảm dần."""
    pool = pp.build_pool(posts, n_junk=0, n_external=10 ** 7)
    from . import external_corpus as ec
    cands = {t["ten"] for t in (ec.load_topics() or {}).get("chu_de", []) if t.get("ung_vien_buong")}
    acc = defaultdict(lambda: {"so_bai": 0, "so_gia": 0, "so_bai_that": 0, "so_bai_ngoai": 0})
    for x in pool:
        a = acc[macro_topic(x)]
        a["so_bai"] += 1
        a["so_gia"] += pp.direction(x) > 0
        a["so_bai_that"] += x["loai_bai"] == "goc"
        a["so_bai_ngoai"] += x["loai_bai"] == "ngoai"
    out = [{"ten": t, **a, "ty_le_gia": round(a["so_gia"] / max(1, a["so_bai"]), 4), "ung_vien_buong": t in cands}
           for t, a in acc.items()]
    return sorted(out, key=lambda r: (-r["so_bai"], r["ten"]))


def check_topic_choice(p: dict, pool: list[dict]) -> None:
    """Báo lỗi dễ hiểu khi lựa chọn chủ đề không chạy được: ít hơn 2 chủ đề, chủ đề quá ít bài, buồng chỉ định
    quanh chủ đề không có trong mô phỏng."""
    have = Counter(macro_topic(x) for x in pool if x["loai_bai"] != "rac")
    chon = p.get("chu_de_chon")
    if chon:
        if len(chon) < MIN_TOPICS:
            raise ValueError(f"Chọn ít nhất {MIN_TOPICS} chủ đề để mô phỏng (đang chọn {len(chon)}).")
        thieu = [t for t in chon if have.get(t, 0) < MIN_POSTS_PER_TOPIC]
        if thieu:
            raise ValueError(f"Mỗi chủ đề cần ít nhất {MIN_POSTS_PER_TOPIC} bài; chưa đủ: "
                             + "; ".join(f"“{t}” ({have.get(t, 0)} bài)" for t in thieu[:6])
                             + ". Bỏ chủ đề đó hoặc tăng số bài từ bộ dữ liệu ngoài.")
    for r in p.get("buong_chi_dinh") or []:
        if r["chu_de"] not in have:
            raise ValueError(f"Buồng chỉ định quanh chủ đề “{r['chu_de']}” nhưng chủ đề này không có trong mô phỏng"
                             + (" — hãy tích chọn chủ đề đó." if chon else "."))


RANDOM_CHAMBERS = -1


def resolve_random_chambers(p: dict, seed: int) -> dict:
    """n_chambers = -1 → bốc số buồng thiết kế theo seed: 0 (25%), 1 (25%) hoặc 2…~12% số cộng đồng (50%).
    Người dùng không biết trước kết quả có 0, 1 hay nhiều buồng; cộng đồng dễ phân cực (emergent_frac) vẫn có
    thể tự thành buồng hoặc không (tỉ lệ của chúng cũng bốc ngẫu nhiên: 0, một nửa hoặc giữ nguyên). Số thật được ghi vào báo cáo (tham_so.n_chambers, so_buong_ngau_nhien)."""
    if p.get("n_chambers", 0) >= 0:
        return p
    p = dict(p)
    K = p["n_communities"]
    r = random.Random(f"so_buong:{seed}:{K}:{p['n_users']}")
    u = r.random()
    hi = max(2, round(0.12 * K))
    n = 0 if u < 0.25 else 1 if u < 0.5 else r.randint(2, hi)
    p["n_chambers"] = max(0, min(n, K - 2))
    p["skeptic_chambers"] = min(DEFAULT_PARAMS["skeptic_chambers"], p["n_chambers"])
    r2 = random.Random(f"phan_cuc:{seed}:{K}")
    p["emergent_frac"] = round(p.get("emergent_frac", 0) * r2.choice([0.0, 0.5, 1.0]), 4)
    p["so_buong_ngau_nhien"] = True
    return p


def macro_topic(post: dict) -> str:
    if post.get("loai_bai") == "rac":
        return pp.JUNK_TOPIC
    return post.get("bo") or post.get("topic") or "Khác"


def _topics(pool):
    topics = sorted({macro_topic(x) for x in pool} - {pp.JUNK_TOPIC}) + [pp.JUNK_TOPIC]
    fake_share = []
    for t in topics:
        xs = [x for x in pool if macro_topic(x) == t]
        fake_share.append(sum(1 for x in xs if pp.direction(x) > 0) / max(1, len(xs)))
    return topics, np.array(fake_share)


def candidate_topics(p) -> list[str]:
    """Chủ đề thống nhất ứng viên làm buồng (external_corpus.discover_topics), xếp theo điểm."""
    if not (p.get("chamber_from_candidates") and p.get("external_posts")):
        return []
    from . import external_corpus as ec
    meta = ec.load_topics() or {}
    return [t["ten"] for t in meta.get("chu_de", []) if t.get("ung_vien_buong")]


def _pick_other(order, start, avoid):
    """Chủ đề đầu tiên trong order (bắt đầu từ vị trí start, xoay vòng) khác các chủ đề cần tránh."""
    for k in range(len(order)):
        t = order[(start + k) % len(order)]
        if t not in avoid:
            return t
    return order[start % len(order)]


def _communities(p, topics, fake_share, rng, candidates=(), weight=None):
    """weight: hệ số chú ý theo chủ đề (None = như nhau) — dồn sở thích của cộng đồng thường / dễ phân cực về chủ đề
    được chú ý nhiều và chọn chúng làm chủ đề trọng tâm thường xuyên hơn. Buồng giữ nguyên chủ đề lõi."""
    T = len(topics)
    J = T - 1
    K, KC = p["n_communities"], p["n_chambers"]
    N = p["n_users"]
    news_topics = list(range(J))
    order = sorted(news_topics, key=lambda t: -fake_share[t])
    tmap = {t: k for k, t in enumerate(topics)}
    cand = [tmap[c] for c in candidates if c in tmap]
    order = cand + [t for t in order if t not in cand]
    comms = []
    n_emerg = int(round(p.get("emergent_frac", 0) * (K - KC)))
    sizes_ch = rng.integers(p["chamber_size_min"], p["chamber_size_max"] + 1, size=KC) if KC else np.array([], int)
    sizes_ch = np.minimum(sizes_ch, max(30, int(0.5 * N / max(1, KC))))
    rest = N - int(sizes_ch.sum())
    w = rng.dirichlet(np.full(K - KC, 2.0))
    lo = min(60, max(5, rest // max(1, K - KC)))
    sizes_main = np.maximum(lo, np.floor(w * rest).astype(int))
    diff = rest - int(sizes_main.sum())
    while diff != 0:
        if diff > 0:
            sizes_main[int(np.argmin(sizes_main))] += diff
            break
        k = int(np.argmax(sizes_main))
        cut = min(-diff, int(sizes_main[k] - lo))
        if cut <= 0:
            break
        sizes_main[k] -= cut
        diff += cut
    for c in range(K):
        is_ch = c < KC
        interest = np.full(T, 0.02)
        mean = np.zeros(T)
        std = np.full(T, 0.45)
        spec = (p.get("buong_chi_dinh") or [None] * KC)[c] if is_ch else None
        if is_ch:
            if spec:
                core = tmap[spec["chu_de"]]
                second = _pick_other(order, c + 3, {core})
                skeptic = spec["kieu"] == "phan_bac"
            else:
                core = order[c % len(order)]
                second = _pick_other(order, c + 3, {core})
                skeptic = c >= KC - p["skeptic_chambers"]
            sgn = -1.0 if skeptic else 1.0
            interest[core] = 0.62
            interest[second] = 0.14
            interest[J] = 0.14
            mean[core], std[core] = 0.78 * sgn, 0.12
            mean[second], std[second] = 0.5 * sgn, 0.2
            for t in news_topics:
                if t not in (core, second):
                    mean[t], std[t] = 0.25 * sgn, 0.35
            comms.append({"id": c, "buong_thiet_ke": True, "kieu": "phan_bac" if skeptic else "de_tin",
                          "chu_de_loi": [int(core), int(second)], "size": int(sizes_ch[c]),
                          "interest": interest / interest.sum(), "mean": mean, "std": std})
        elif c - KC < n_emerg:
            core = order[(KC + c) % len(order)]
            second = _pick_other(order, KC + c + 5, {core})
            sgn = 1.0 if rng.random() < 0.75 else -1.0
            interest[core] = 0.5
            interest[second] = 0.15
            interest[J] = 0.2
            if weight is not None:
                interest[news_topics] *= weight[news_topics]
            mean[news_topics] = rng.uniform(-0.2, 0.2, size=len(news_topics)) + 0.15 * sgn
            mean[core], std[core] = 0.5 * sgn, 0.3
            mean[second], std[second] = 0.35 * sgn, 0.35
            std[[t for t in news_topics if t not in (core, second)]] = 0.45
            comms.append({"id": c, "buong_thiet_ke": False, "kieu": "de_phan_cuc", "chu_de_loi": [int(core), int(second)],
                          "size": int(sizes_main[c - KC]), "interest": interest / interest.sum(), "mean": mean,
                          "std": std})
        else:
            if weight is None:
                focus = rng.choice(news_topics, size=min(3, len(news_topics)), replace=False)
            else:
                wn = weight[news_topics] / weight[news_topics].sum()
                focus = rng.choice(news_topics, size=min(3, len(news_topics)), replace=False, p=wn)
            interest[focus] = rng.dirichlet(np.ones(len(focus))) * 0.65
            interest[J] = 0.3
            if weight is not None:
                interest[news_topics] = np.maximum(interest[news_topics], 0.02) * weight[news_topics]
            mean[news_topics] = rng.uniform(-0.3, 0.3, size=len(news_topics))
            std[:] = 0.5
            comms.append({"id": c, "buong_thiet_ke": False, "kieu": "thuong", "chu_de_loi": [int(x) for x in focus],
                          "size": int(sizes_main[c - KC]), "interest": interest / interest.sum(), "mean": mean,
                          "std": std})
    if not p.get("tin_rac", 1):
        for c in comms:
            c["interest"][J] = 0.0
            c["interest"] = c["interest"] / c["interest"].sum()
    return comms


def _users(p, comms, T, rng):
    N = p["n_users"]
    comm = np.concatenate([np.full(c["size"], c["id"]) for c in comms])[:N]
    if len(comm) < N:
        comm = np.concatenate([comm, np.full(N - len(comm), comms[-1]["id"])])
    is_ch = np.array([comms[c]["buong_thiet_ke"] for c in comm])
    role = np.full(N, "thuong", dtype=object)
    r = rng.random(N)
    acc = 0.0
    for name in ("im_lang", "kol", "trang_tin", "bot", "kiem_chung", "hay_cai"):
        q = {"im_lang": 0.25, "kol": 0.01, "trang_tin": 0.005, "bot": 0.01, "kiem_chung": 0.004, "hay_cai": 0.012}[name]
        if name == "bot":
            q_arr = np.where(is_ch, 0.03, 0.006)
        elif name in ("kiem_chung", "trang_tin"):
            q_arr = np.where(is_ch, 0.0, q * 1.2)
        elif name == "im_lang":
            q_arr = np.where(is_ch, 0.05, q)
        else:
            q_arr = np.full(N, q)
        m = (r >= acc) & (r < acc + q_arr) & (role == "thuong")
        role[m] = name
        acc = acc + q_arr
    act = np.exp(rng.normal(0, 0.6, N)) * 0.5
    act[role == "im_lang"] *= 0.6
    act[role == "bot"] *= 3.0
    act[role == "kol"] *= 1.8
    act[role == "trang_tin"] *= 2.5
    act[is_ch] *= p["chamber_activity"]
    act = np.clip(act, 0.05, 4.0)
    interest = np.zeros((N, T))
    stance = np.zeros((N, T))
    for c in comms:
        idx = np.where(comm == c["id"])[0]
        if not len(idx):
            continue
        conc = 30.0 if c["buong_thiet_ke"] else 12.0
        interest[idx] = rng.dirichlet(c["interest"] * conc + 0.05, size=len(idx))
        stance[idx] = np.clip(rng.normal(c["mean"], c["std"], size=(len(idx), T)), -1, 1)
    stance[:, T - 1] = 0.0
    kc = role == "kiem_chung"
    stance[kc, :T - 1] = np.clip(rng.normal(-0.8, 0.1, size=(kc.sum(), T - 1)), -1, 1)
    tn = role == "trang_tin"
    stance[tn, :T - 1] = np.clip(stance[tn, :T - 1] * 0.3 - 0.4, -1, 1)
    bt = (role == "bot") & is_ch
    for c in comms:
        if c["buong_thiet_ke"]:
            m = bt & (comm == c["id"])
            stance[np.ix_(np.where(m)[0], c["chu_de_loi"])] = 0.95 * np.sign(c["mean"][c["chu_de_loi"][0]])
    style = rng.choice(len(cg.STYLES), size=N, p=np.array(cg.STYLE_WEIGHTS) / sum(cg.STYLE_WEIGHTS))
    return {"comm": comm, "is_ch": is_ch, "role": role, "act": act, "interest": interest,
            "stance": stance, "style": style}


def _sample_weighted(cum, k, rng):
    """k mẫu theo trọng số đã cộng dồn (có lặp)."""
    if k <= 0 or not len(cum):
        return np.array([], dtype=np.int64)
    return np.searchsorted(cum, rng.random(k) * cum[-1], side="right").clip(0, len(cum) - 1)


def _follow_graph(p, comms, U, rng):
    N = p["n_users"]
    comm, role, act, is_ch = U["comm"], U["role"], U["act"], U["is_ch"]
    pop = act.copy()
    pop[role == "kol"] *= 30
    pop[role == "trang_tin"] *= 40
    pop[role == "im_lang"] *= p["lurker_visibility"]
    pop[role == "bot"] *= 0.3
    members = [np.where(comm == c["id"])[0] for c in comms]
    cums = [np.cumsum(pop[m]) for m in members]
    I = np.array([c["interest"][:-1] for c in comms])
    S = I @ I.T
    np.fill_diagonal(S, 0)
    ch_cols = np.array([c["buong_thiet_ke"] for c in comms])
    S[:, ch_cols] *= p["chamber_inflow"]
    S[np.ix_(ch_cols, ch_cols)] *= p["chamber_inflow"]
    S = S / S.sum(1, keepdims=True)
    cumS = np.cumsum(S, 1)
    kdeg = np.clip(np.round(np.exp(rng.normal(math.log(p["follow_mean"]) - 0.18, 0.6, N))), 3, 400).astype(int)
    kdeg[role == "im_lang"] = (kdeg[role == "im_lang"] * 1.4).astype(int)
    kdeg[role == "trang_tin"] = np.minimum(kdeg[role == "trang_tin"], 10)
    h = np.where(is_ch, p["homophily_chamber"], p["homophily_main"])
    n_in = rng.binomial(kdeg, h)
    n_out = kdeg - n_in
    src, dst = [], []
    for c, m in enumerate(members):
        if not len(m):
            continue
        mask = comm == c
        us = np.where(mask)[0]
        s_in = np.repeat(us, n_in[us])
        src.append(s_in)
        dst.append(m[_sample_weighted(cums[c], len(s_in), rng)])
        s_out = np.repeat(us, n_out[us])
        if len(s_out):
            tc = np.searchsorted(cumS[c], rng.random(len(s_out)), side="right").clip(0, len(comms) - 1)
            d = np.empty(len(s_out), dtype=np.int64)
            for c2 in np.unique(tc):
                sel = tc == c2
                d[sel] = members[c2][_sample_weighted(cums[c2], int(sel.sum()), rng)]
            src.append(s_out)
            dst.append(d)
    ring = p["chamber_ring"]
    for c in comms:
        if c["buong_thiet_ke"] and ring:
            m = rng.permutation(members[c["id"]])
            for j in range(1, ring + 1):
                src.append(m)
                dst.append(np.roll(m, -j * 2 + 1))
    src = np.concatenate(src).astype(np.int64)
    dst = np.concatenate(dst).astype(np.int64)
    keep = src != dst
    src, dst = src[keep], dst[keep]
    same = comm[src] == comm[dst]
    rp = np.where(is_ch[src], p["reciprocity_chamber"], p["reciprocity_main"])
    back = same & (rng.random(len(src)) < rp) & (role[src] != "im_lang")
    src = np.concatenate([src, dst[back]])
    dst = np.concatenate([dst, src[:len(back)][back]])
    code = np.unique(src * N + dst)
    return code


def _csr(code, N):
    """code = u*N+v (u theo dõi v). Trả (followers_ptr, followers_idx) = ai theo dõi v."""
    u, v = code // N, code % N
    order = np.argsort(v, kind="stable")
    ptr = np.zeros(N + 1, dtype=np.int64)
    np.add.at(ptr, v + 1, 1)
    return np.cumsum(ptr), u[order]


def _assign_authors(pool, tix, U, rng):
    N = len(U["comm"])
    role, act, interest, stance = U["role"], U["act"], U["interest"], U["stance"]
    is_page = (role == "trang_tin").astype(float)
    is_fc = (role == "kiem_chung").astype(float)
    is_bot = (role == "bot").astype(float)
    base = act * (role != "im_lang")
    authors = np.empty(len(pool), dtype=np.int64)
    cache = {}
    for i, x in enumerate(pool):
        t = tix[i]
        h = pp.direction(x)
        key = (t, h, x.get("kieu") == "dinh_chinh", x.get("kieu") == "rao_vat")
        if key not in cache:
            if h == 0:
                w = base * (1 + 3 * is_bot * (x.get("kieu") == "rao_vat")) * (0.3 + interest[:, t])
            elif x.get("kieu") == "dinh_chinh":
                w = base * (0.05 + 20 * is_page + 30 * is_fc) * (0.2 + interest[:, t])
            elif h < 0:
                w = base * (0.05 + 40 * is_page) * (0.2 + interest[:, t]) * (1 + np.clip(-stance[:, t], 0, 1))
            else:
                w = base * (np.clip(stance[:, t], 0, 1) ** 2 + 0.01) * interest[:, t] * (1 + 4 * is_bot)
            if not (w > 0).any():
                w = act.astype(float)
            cache[key] = np.cumsum(w)
        authors[i] = _sample_weighted(cache[key], 1, rng)[0]
    return authors


def _cascade(x, i, t, author, t0, U, fptr, fidx, topic_cum, p, rng, seen, out, group_cum=None, members=None,
             stats=None):
    """Ghi sự kiện vào out (dict các list). Trả số sự kiện."""
    N = len(U["comm"])
    h = pp.direction(x)
    junk = h == 0
    sens = float(x.get("sensational", 0.5))
    cred = float(x.get("credibility", 0.5))
    vir = float(x.get("_vir", 0.3))
    act, interest, stance, role = U["act"], U["interest"], U["stance"], U["role"]
    cap = int(p["max_exposure_frac"] * N)
    touched = [author]
    seen[author] = True
    fol = fidx[fptr[author]:fptr[author + 1]]
    n_algo = int(p["algo_reach"] * (0.3 + vir))
    n_grp = int(round(n_algo * p["group_feed"])) if group_cum is not None else 0
    c_a = int(U["comm"][author])
    tc = topic_cum[t] if not isinstance(topic_cum[t], dict) else topic_cum[t].get(int(np.sign(h)), topic_cum[t][0])
    algo = _sample_weighted(tc, n_algo - n_grp, rng)
    if n_grp:
        algo = np.concatenate([algo, members[c_a][_sample_weighted(group_cum[c_a][t], n_grp, rng)]])
    viewers = np.concatenate([fol, algo])
    via = np.full(len(viewers), author, dtype=np.int64)
    branch = np.ones(len(viewers))
    tdelay = rng.exponential(60, len(viewers))
    n_ev = 0
    commenters = []
    engagers_by_stance = defaultdict(list)
    for wave in range(p["max_waves"]):
        if not len(viewers):
            break
        viewers, uidx = np.unique(viewers, return_index=True)
        via, branch, tdelay = via[uidx], branch[uidx], tdelay[uidx]
        fresh = ~seen[viewers]
        viewers, via, branch, tdelay = viewers[fresh], via[fresh], branch[fresh], tdelay[fresh]
        if len(touched) + len(viewers) > cap:
            k = max(0, cap - len(touched))
            sel = rng.permutation(len(viewers))[:k]
            viewers, via, branch, tdelay = viewers[sel], via[sel], branch[sel], tdelay[sel]
        if not len(viewers):
            break
        seen[viewers] = True
        touched.extend(viewers.tolist())
        iv = interest[viewers, t]
        hh = h * branch
        align = stance[viewers, t] * hh if not junk else np.zeros(len(viewers))
        r = role[viewers]
        pe = p["eng_base"] * act[viewers] * (0.15 + 4.0 * iv) * (0.5 + sens) * (1 + 0.9 * np.abs(align))
        if junk:
            pe = pe * p["junk_appeal"]
        pe = np.where(r == "bot", np.where(align > 0, 0.9, 0.05), pe)
        pe = np.clip(pe, 0, 0.95)
        eng = rng.random(len(viewers)) < pe
        V, Vv, Va, Vt, Vr, Vb = viewers[eng], via[eng], align[eng], tdelay[eng], r[eng], branch[eng]
        if not len(V):
            break
        ps = p["share_base"] * (0.25 + sens) * np.clip(Va, 0, 1) * (1.6 if not junk else 0.1)
        ps = np.where(junk, 0.02 + 0.2 * (Vr == "bot"), ps)
        ps = np.where((Vr == "bot") & (Va > 0), 0.85, ps)
        ps = np.where(Vr == "im_lang", 0.0, ps)
        pq = np.where((h * Vb > 0) & (Va < -0.2), p["quote_base"] * np.clip(-Va, 0, 1), 0.0)
        pq = np.where(Vr == "kiem_chung", np.where(h * Vb > 0, 0.8, 0.0), pq)
        pq = np.where(Vr == "im_lang", 0.0, pq)
        pc = p["comment_base"] * (0.3 + np.abs(Va)) * np.where(junk, 0.7, 1.0)
        pc = np.where(Vr == "hay_cai", 0.7, pc)
        pc = np.where(Vr == "im_lang", 0.0, pc)
        tot = np.clip(ps + pq + pc, 0, 0.95)
        scale = np.where(ps + pq + pc > 0.95, 0.95 / np.maximum(ps + pq + pc, 1e-9), 1.0)
        ps, pq, pc = ps * scale, pq * scale, pc * scale
        u = rng.random(len(V))
        a_share = u < ps
        a_quote = (~a_share) & (u < ps + pq)
        a_comm = (~a_share) & (~a_quote) & (u < ps + pq + pc)
        st = np.where(Va > 0.15, 0, np.where(Va < -0.15, 1, 2))
        st = np.where(Vr == "hay_cai", np.where(rng.random(len(V)) < 0.7, 1, st), st)
        times = t0 + Vt + rng.exponential(30 * (wave + 1), len(V))
        for k in range(len(V)):
            if a_share[k]:
                rel, kind = "retweet", "chia_se"
            elif a_quote[k]:
                rel, kind = "quote", "chia_se_bac_bo"
            elif a_comm[k]:
                rel, kind = "reply", "binh_luan"
            else:
                rel, kind = "reaction", "cam_xuc"
            ev = len(out["source"])
            out["source"].append(int(V[k])); out["target"].append(int(Vv[k])); out["rel"].append(rel)
            out["kind"].append(kind); out["post"].append(i); out["stance"].append(int(st[k]))
            out["time"].append(float(times[k])); out["parent"].append(-1); out["react"].append("")
            n_ev += 1
            if kind == "cam_xuc":
                bank = REACTIONS_JUNK if junk else (REACTIONS_SUPPORT if st[k] == 0 else
                                                    REACTIONS_REFUTE if st[k] == 1 else REACTIONS_NEUTRAL)
                out["react"][-1] = bank[int(rng.integers(len(bank)))]
            elif kind == "binh_luan":
                commenters.append((int(V[k]), int(st[k]), ev, float(times[k])))
            engagers_by_stance[int(st[k])].append(int(V[k]))
        sh = np.where(a_share | a_quote)[0]
        nxt, nvia, nbr, nt = [], [], [], []
        if p.get("tag_prob", 0) > 0:
            tg = np.where(a_comm & (rng.random(len(V)) < p["tag_prob"]))[0]
            for k in tg:
                s = int(V[k])
                f = fidx[fptr[s]:fptr[s + 1]]
                if not len(f):
                    continue
                nxt.append(f[rng.integers(len(f), size=1)])
                nvia.append(np.full(1, s))
                nbr.append(np.full(1, Vb[k]))
                nt.append(np.full(1, times[k] - t0))
            if stats is not None:
                stats["gan_the"] = stats.get("gan_the", 0) + len(tg)
        if not len(sh) and not nxt:
            break
        for k in sh:
            s = int(V[k])
            f = fidx[fptr[s]:fptr[s + 1]]
            if not len(f):
                continue
            nxt.append(f)
            nvia.append(np.full(len(f), s))
            nbr.append(np.full(len(f), -Vb[k] if a_quote[k] else Vb[k]))
            nt.append(np.full(len(f), times[k] - t0))
        if not nxt:
            break
        viewers = np.concatenate(nxt)
        via = np.concatenate(nvia)
        branch = np.concatenate(nbr)
        tdelay = np.concatenate(nt) + rng.exponential(45, len(viewers))
    if len(commenters) >= 2:
        cu = [c[0] for c in commenters]
        for j, (uu, s, ev, tt) in enumerate(commenters):
            if rng.random() >= p["thread_prob"] or j == 0:
                continue
            if rng.random() < 0.5:
                opp = [c for c in commenters[:j] if c[1] != s and c[1] != 2]
                tgt = opp[int(rng.integers(len(opp)))] if opp else commenters[int(rng.integers(j))]
            else:
                same = [c for c in commenters[:j] if c[1] == s]
                tgt = same[int(rng.integers(len(same)))] if same else commenters[int(rng.integers(j))]
            if tgt[0] == uu:
                continue
            out["source"].append(uu); out["target"].append(tgt[0]); out["rel"].append("reply")
            out["kind"].append("tra_loi"); out["post"].append(i); out["stance"].append(s)
            out["time"].append(max(tt, tgt[3]) + float(rng.exponential(20))); out["parent"].append(tgt[2])
            out["react"].append("")
            n_ev += 1
        for (uu, s, ev, tt) in commenters:
            pool_s = engagers_by_stance.get(s, [])
            k = int(rng.poisson(p["comment_like"]))
            for _ in range(min(k, len(pool_s))):
                v = pool_s[int(rng.integers(len(pool_s)))]
                if v == uu:
                    continue
                out["source"].append(v); out["target"].append(uu); out["rel"].append("reaction")
                out["kind"].append("thich_binh_luan"); out["post"].append(i); out["stance"].append(s)
                out["time"].append(tt + float(rng.exponential(25))); out["parent"].append(ev)
                out["react"].append("thich")
                n_ev += 1
    seen[np.array(touched, dtype=np.int64)] = False
    return n_ev, len(touched)


def _rewire(code, ev_slice, out, tix, U, p, rng):
    N = len(U["comm"])
    src = np.array(out["source"][ev_slice], dtype=np.int64)
    dst = np.array(out["target"][ev_slice], dtype=np.int64)
    pid = np.array(out["post"][ev_slice], dtype=np.int64)
    st = np.array(out["stance"][ev_slice])
    t = tix[pid]
    stance = U["stance"]
    news = t < stance.shape[1] - 1
    src, dst, t, st = src[news], dst[news], t[news], st[news]
    gap = np.abs(stance[src, t] - stance[dst, t])
    fol = set(code.tolist())
    dis = (gap > p["stance_gap"]) & (rng.random(len(src)) < p["unfollow_prob"])
    rm = set((src[dis] * N + dst[dis]).tolist()) & fol
    agree = (gap < 0.3) & (st == 0) & (rng.random(len(src)) < p["new_follow_prob"])
    add = set((src[agree] * N + dst[agree]).tolist()) - fol
    fol = (fol - rm) | add
    close = (gap < p["confidence"]) & (st != 2)
    if close.any():
        delta = p["influence"] * (stance[dst[close], t[close]] - stance[src[close], t[close]])
        np.add.at(stance, (src[close], t[close]), delta)
        np.clip(stance, -1, 1, out=stance)
    far = (gap >= p["confidence"]) & (st == 1)
    if p.get("backfire", 0) > 0 and far.any():
        sg = np.sign(stance[src[far], t[far]])
        np.add.at(stance, (src[far], t[far]), p["backfire"] * sg)
        np.clip(stance, -1, 1, out=stance)
    return np.array(sorted(fol), dtype=np.int64), len(rm), len(add)


_DIURNAL = np.array([0.15, 0.08, 0.05, 0.05, 0.08, 0.2, 0.45, 0.7, 0.8, 0.8, 0.85, 1.0,
                     1.3, 1.1, 0.8, 0.75, 0.8, 0.9, 1.0, 1.15, 1.45, 1.6, 1.35, 0.7])


def _post_times(n, minutes, p, rng):
    """Thời điểm đăng bài (phút từ đầu kỳ). diurnal = 1: giờ trong ngày theo nhịp hoạt động mạng xã hội VN."""
    if not p.get("diurnal"):
        return rng.uniform(0, minutes * 0.95, n)
    days = max(1, int(minutes * 0.95 // 1440))
    hour = rng.choice(24, size=n, p=_DIURNAL / _DIURNAL.sum())
    return rng.integers(0, days, n) * 1440.0 + hour * 60.0 + rng.uniform(0, 60, n)


def _join_schedule(p, U, rng):
    """Giai đoạn tham gia / rời mạng của từng người (tính trước, không phụ thuộc sự kiện).
    join = 0: có mặt từ đầu. leave = E: không rời. Trang tin, KOL có mặt từ đầu; thành viên buồng thường là người dùng
    sớm (trọng số tham gia muộn × 0,4); người rời mạng là người ít hoạt động."""
    N, E = len(U["comm"]), p["epochs"]
    join = np.zeros(N, dtype=np.int64)
    leave = np.full(N, E, dtype=np.int64)
    role = U["role"]
    if E > 1 and p["growth_frac"] > 0:
        w = np.where(U["is_ch"], 0.4, 1.0) * ~np.isin(role, ("trang_tin", "kol"))
        k = int(p["growth_frac"] * N)
        if k and w.sum() > 0:
            late = rng.choice(N, size=min(k, int((w > 0).sum())), replace=False, p=w / w.sum())
            join[late] = rng.integers(1, E, size=len(late))
    if E > 1 and p["churn_frac"] > 0:
        w = (1.0 / U["act"]) * ~np.isin(role, ("trang_tin", "kol"))
        for e in range(1, E):
            cand = np.where((join < e) & (leave == E) & (w > 0))[0]
            k = int(p["churn_frac"] * len(cand))
            if k:
                out = rng.choice(cand, size=k, replace=False, p=w[cand] / w[cand].sum())
                leave[out] = e
    return join, leave


def _out_csr(code, N):
    """code đã sắp xếp (u*N+v): ptr theo người theo dõi u → danh sách v."""
    u = code // N
    return np.searchsorted(u, np.arange(N + 1)), code % N


def _grow(code, pending, e, join, leave, U, p, rng):
    """Người tham gia ở giai đoạn e: vào qua lời mời (theo dõi lẫn nhau với người mời + vài người người mời theo dõi),
    rồi khôi phục các quan hệ theo sở thích đã định (pending) có hai đầu đang hoạt động. Bỏ quan hệ của người rời mạng."""
    N = len(U["comm"])
    active = (join <= e) & (leave > e)
    new = np.where(join == e)[0]
    add = []
    n_inv = 0
    if len(new) and p["join_via_friend"] > 0:
        optr, oidx = _out_csr(code, N)
        comm, act = U["comm"], U["act"]
        old = active & (join < e)
        by_c = defaultdict(list)
        for k in np.where(old)[0]:
            by_c[int(comm[k])].append(k)
        cums = {c: (np.array(m), np.cumsum(act[m])) for c, m in by_c.items()}
        for u in new[rng.random(len(new)) < p["join_via_friend"]]:
            c = int(comm[u])
            if c not in cums:
                continue
            m, cm = cums[c]
            inv = int(m[_sample_weighted(cm, 1, rng)[0]])
            add += [u * N + inv, inv * N + u]
            fo = oidx[optr[inv]:optr[inv + 1]]
            fo = fo[active[fo] & (fo != u)]
            if len(fo):
                pick = rng.choice(fo, size=min(len(fo), p["invite_follows"]), replace=False)
                add += (u * N + pick).tolist()
            n_inv += 1
    pu, pv = pending // N, pending % N
    ready = active[pu] & active[pv]
    code = np.union1d(code, np.concatenate([np.array(add, dtype=np.int64), pending[ready]]))
    pending = pending[~ready]
    gone = np.where(leave == e)[0]
    n_drop = 0
    if len(gone):
        u, v = code // N, code % N
        dead = np.isin(u, gone) | np.isin(v, gone)
        n_drop = int(dead.sum())
        code = code[~dead]
        pending = pending[~(np.isin(pending // N, gone) | np.isin(pending % N, gone))]
    return code, pending, {"tham_gia_moi": int(len(new)), "vao_qua_loi_moi": n_inv, "roi_mang": int(len(gone)),
                           "quan_he_mat_do_roi_mang": n_drop}


def _triadic(code, active, U, p, rng):
    """Khép tam giác: một phần người dùng theo dõi thêm người mà người mình theo dõi đang theo dõi (bạn của bạn),
    nếu quan điểm về chủ đề chính của người đó gần nhau."""
    N = len(U["comm"])
    if p["triadic_prob"] <= 0 or not len(code):
        return code, 0
    optr, oidx = _out_csr(code, N)
    deg = np.diff(optr)
    cand = np.where(active & (deg > 0) & (U["role"] != "trang_tin"))[0]
    us = cand[rng.random(len(cand)) < p["triadic_prob"]]
    if not len(us):
        return code, 0
    v = oidx[optr[us] + (rng.random(len(us)) * deg[us]).astype(np.int64)]
    ok = deg[v] > 0
    us, v = us[ok], v[ok]
    w = oidx[optr[v] + (rng.random(len(v)) * deg[v]).astype(np.int64)]
    dom = np.argmax(U["interest"][us, :-1], 1)
    gap = np.abs(U["stance"][us, dom] - U["stance"][w, dom])
    ok = (w != us) & active[w] & (gap < 0.6)
    new = np.setdiff1d(us[ok] * N + w[ok], code)
    return np.union1d(code, new), int(len(new))


def _drift(U, src, t, p):
    """Sở thích dịch về các chủ đề người dùng vừa tương tác (thuật toán gợi ý thêm chủ đề đó ở giai đoạn sau)."""
    d = p["interest_drift"]
    if d <= 0 or not len(src):
        return 0
    I = U["interest"]
    E = np.zeros_like(I)
    np.add.at(E, (src, t), 1.0)
    tot = E.sum(1)
    m = tot > 0
    I[m] = (1 - d) * I[m] + d * E[m] / tot[m, None]
    I[m] /= I[m].sum(1, keepdims=True)
    return int(m.sum())


def _conform(code, active, U, p):
    """Chịu ảnh hưởng số đông (mô hình Hegselmann–Krause có ngưỡng tin cậy): mỗi người đang hoạt động dịch quan điểm
    từng chủ đề về trung bình quan điểm của những người mình theo dõi, chỉ khi trung bình đó cách mình dưới ngưỡng
    `confidence`. Trả số cặp (người, chủ đề) đã dịch."""
    c = p.get("conformity", 0)
    if c <= 0 or not len(code):
        return 0
    from scipy import sparse
    N = len(U["comm"])
    u, v = code // N, code % N
    m = active[u] & active[v]
    u, v = u[m], v[m]
    A = sparse.csr_matrix((np.ones(len(u)), (u, v)), shape=(N, N))
    deg = np.asarray(A.sum(1)).ravel()
    S = U["stance"][:, :-1]
    M = A @ S
    has = deg > 0
    M[has] /= deg[has, None]
    D = M - S
    ok = has[:, None] & (np.abs(D) < p["confidence"]) & (U["role"] != "bot")[:, None]
    S[ok] += c * D[ok]
    g = p.get("group_polarization", 0)
    if g > 0:
        same = ok & (np.sign(S) == np.sign(M)) & (np.abs(M) > 0.2)
        S[same] += g * np.sign(M[same])
    np.clip(S, -1, 1, out=S)
    return int(ok.sum())


def _selective(code, active, U, p, rng):
    """Bỏ theo dõi chọn lọc: người đã phân cực ở chủ đề chính (|s| ≥ 0,5) bỏ theo dõi người lệch xa (≥ 0,6) với xác
    suất `selective_unfollow`, rồi theo dõi một người cùng cộng đồng cùng phe (giữ nguyên bậc ra). Ranh giới quan điểm
    dần thành ranh giới mạng. Trả (code mới, số quan hệ đã thay)."""
    q = p.get("selective_unfollow", 0)
    if q <= 0 or not len(code):
        return code, 0
    N = len(U["comm"])
    u, v = code // N, code % N
    S = U["stance"]
    dom = np.argmax(U["interest"][:, :-1], 1)
    su = S[u, dom[u]]
    gap = np.abs(su - S[v, dom[u]])
    cut = active[u] & (np.abs(su) >= 0.5) & (gap >= 0.6) & (U["role"][u] != "trang_tin") & (rng.random(len(code)) < q)
    if not cut.any():
        return code, 0
    keep = code[~cut]
    cu = u[cut]
    comm = U["comm"]
    new = []
    by_c = defaultdict(list)
    for k in np.where(active)[0]:
        by_c[int(comm[k])].append(k)
    by_c = {c: np.array(m) for c, m in by_c.items()}
    for x in cu:
        m = by_c.get(int(comm[x]))
        if m is None or len(m) < 2:
            continue
        cand = m[rng.integers(len(m), size=6)]
        ok = cand[(cand != x) & (np.sign(S[cand, dom[x]]) == np.sign(S[x, dom[x]]))]
        if len(ok):
            new.append(x * N + ok[0])
    return np.union1d(keep, np.array(new, dtype=np.int64)), int(cut.sum())


def _net_stats(code, active, N, rng, k=4000):
    """Chỉ số mạng theo dõi: bậc ra trung bình (người hoạt động), tỉ lệ theo dõi lại, hệ số khép tam giác (ước lượng
    trên k đường u→v→w ngẫu nhiên: tỉ lệ có u→w)."""
    if not len(code):
        return {"bac_ra_tb": 0.0, "ty_le_theo_doi_lai": 0.0, "he_so_khep_tam_giac": 0.0}
    u, v = code // N, code % N
    recip = float(np.isin(v * N + u, code).mean())
    optr, oidx = _out_csr(code, N)
    deg = np.diff(optr)
    a = rng.choice(len(code), size=min(k, len(code)), replace=False)
    uu, vv = u[a], v[a]
    ok = deg[vv] > 0
    uu, vv = uu[ok], vv[ok]
    ww = oidx[optr[vv] + (rng.random(len(vv)) * deg[vv]).astype(np.int64)]
    ok = ww != uu
    clos = float(np.isin(uu[ok] * N + ww[ok], code).mean()) if ok.any() else 0.0
    return {"bac_ra_tb": round(float(len(code) / max(1, active.sum())), 2), "ty_le_theo_doi_lai": round(recip, 3),
            "he_so_khep_tam_giac": round(clos, 3)}


def _leaning_arr(U):
    w = U["interest"][:, :-1]
    s = (U["stance"][:, :-1] * w).sum(1) / np.maximum(w.sum(1), 1e-9)
    lab = np.where(s >= 0.3, "dễ tin", np.where(s <= -0.3, "hay phản biện", "trung dung"))
    return s, lab


def _ground_truth(code, comms, U, p):
    N = len(U["comm"])
    comm = U["comm"]
    u, v = code // N, code % N
    out_n = np.bincount(comm[u], minlength=len(comms))
    inn = np.bincount(comm[u][comm[u] == comm[v]], minlength=len(comms))
    res = []
    for c in comms:
        m = comm == c["id"]
        core = c["chu_de_loi"][0]
        vals = U["stance"][m, core]
        mean, std = float(vals.mean()), float(vals.std())
        ratio = float(inn[c["id"]] / max(1, out_n[c["id"]]))
        la = ratio >= p["chamber_internal"] and std <= p["chamber_std"] and abs(mean) >= p["chamber_extreme"]
        res.append({"cong_dong": c["id"], "so_nguoi": int(m.sum()), "buong_thiet_ke": c["buong_thiet_ke"],
                    "kieu": c["kieu"], "chu_de_loi": c["_ten_chu_de"], "ty_le_noi_bo": round(ratio, 3),
                    "quan_diem_tb": round(mean, 3), "do_lech_quan_diem": round(std, 3), "la_buong": bool(la)})
    return res


def _fmt_age(minutes: float) -> str:
    if minutes < 60:
        return f"{int(minutes)} phút"
    if minutes < 1440:
        return f"{int(minutes // 60)} giờ"
    return f"{int(minutes // 1440)} ngày"


def _key(n_posts, p, seed):
    return hashlib.sha1(json.dumps([n_posts, p, seed], sort_keys=True).encode()).hexdigest()


def simulate(real_posts: list[dict], params: dict | None = None, seed: int = 42, on_progress=None) -> dict:
    """Trả {"df": bảng cạnh, "report": báo cáo, "pool": kho bài}."""
    def prog(frac, text):
        if on_progress:
            on_progress(max(0.0, min(1.0, frac)), text)

    p = resolve_random_chambers(clean_params(params), seed)
    key = _key(hashlib.sha1(json.dumps([x.get("id") for x in real_posts]).encode()).hexdigest(), p, seed)
    if key in _cache:
        return _cache[key]
    T0 = time.time()
    timing = {}
    rng = np.random.default_rng(seed)
    pool = make_pool(real_posts, p, seed)
    check_topic_choice(p, pool)
    cands = candidate_topics(p)
    topics, fake_share = _topics(pool)
    T = len(topics)
    tmap = {t: k for k, t in enumerate(topics)}
    tix = np.array([tmap[macro_topic(x)] for x in pool])
    totals = np.array([x.get("reactions", 0) + x.get("comments", 0) + x.get("shares", 0) for x in pool], float)
    for k, x in enumerate(pool):
        x["_vir"] = float(np.log1p(totals[k]) / np.log1p(max(totals.max(), 1))) if totals[k] else \
            float(0.15 + 0.5 * x.get("sensational", 0.5) * (x["loai_bai"] != "rac"))
    weight = None
    if p.get("ty_trong"):
        weight = np.array([p["ty_trong"].get(t, 1.0) for t in topics], float)
        weight[T - 1] = 1.0
        for k in range(len(pool)):
            pool[k]["_vir"] = float(min(1.5, pool[k]["_vir"] * math.sqrt(weight[tix[k]])))
    comms = _communities(p, topics, fake_share, rng, cands, weight)
    for c in comms:
        c["_ten_chu_de"] = [topics[k] for k in c["chu_de_loi"]]
    U = _users(p, comms, T, rng)
    N = p["n_users"]
    timing["dan_so"] = time.time() - T0
    prog(0.05, "Đã tạo người dùng và cộng đồng")
    t = time.time()
    code = _follow_graph(p, comms, U, rng)
    join, leave = _join_schedule(p, U, rng)
    late = join > 0
    pend_mask = late[code // N] | late[code % N]
    pending = code[pend_mask]
    code = code[~pend_mask]
    code0 = code.copy()
    timing["theo_doi"] = time.time() - t
    prog(0.1, f"Đã tạo {len(code):,} quan hệ theo dõi")
    t = time.time()
    minutes = p["days"] * 1440
    t_post = np.sort(_post_times(len(pool), minutes, p, rng))
    order = rng.permutation(len(pool))
    post_time = np.empty(len(pool))
    post_time[order] = t_post
    bounds = np.linspace(0, minutes, p["epochs"] + 1)
    ep_of_post = np.clip(np.searchsorted(bounds, post_time, side="right") - 1, 0, p["epochs"] - 1)
    authors = np.empty(len(pool), dtype=np.int64)
    for e in range(p["epochs"]):
        sel = np.where(ep_of_post == e)[0]
        if not len(sel):
            continue
        act_e = (join <= e) & (leave > e)
        Ue = dict(U, act=U["act"] * act_e)
        authors[sel] = _assign_authors([pool[i] for i in sel], tix[sel], Ue, rng)
    timing["tac_gia"] = time.time() - t
    out = {k: [] for k in ("source", "target", "rel", "kind", "post", "stance", "time", "parent", "react")}
    seen = np.zeros(N, dtype=bool)
    epoch_log = []
    reach = np.zeros(len(pool), dtype=np.int64)
    n_events = np.zeros(len(pool), dtype=np.int64)
    stats = {}
    net_rng = np.random.default_rng(seed + 7)
    t = time.time()
    for e in range(p["epochs"]):
        grow = {"tham_gia_moi": 0, "vao_qua_loi_moi": 0, "roi_mang": 0, "quan_he_mat_do_roi_mang": 0}
        if e > 0:
            code, pending, grow = _grow(code, pending, e, join, leave, U, p, rng)
        active = (join <= e) & (leave > e)
        seen[:] = ~active
        fptr, fidx = _csr(code, N)
        wact = U["act"] * (U["role"] != "bot") * active
        topic_cum = []
        for k in range(T):
            base_w = wact * (U["interest"][:, k] ** 2 + 1e-4)
            if p["algo_bias"] > 0 and k < T - 1:
                sk = U["stance"][:, k]
                topic_cum.append({0: np.cumsum(base_w),
                                  1: np.cumsum(base_w * (1 + 4 * p["algo_bias"] * np.clip(sk, 0, 1))),
                                  -1: np.cumsum(base_w * (1 + 4 * p["algo_bias"] * np.clip(-sk, 0, 1)))})
            else:
                topic_cum.append(np.cumsum(base_w))
        members = [np.where(U["comm"] == c["id"])[0] for c in comms]
        group_cum = [[np.cumsum(wact[m] * (U["interest"][m, k] + 1e-3)) for k in range(T)] for m in members]
        idx = np.where((post_time >= bounds[e]) & (post_time < bounds[e + 1]))[0]
        idx = idx[np.argsort(post_time[idx])]
        ev0 = len(out["source"])
        for j, i in enumerate(idx):
            ne, nr = _cascade(pool[i], int(i), int(tix[i]), int(authors[i]), float(post_time[i]), U, fptr, fidx,
                              topic_cum, p, rng, seen, out, group_cum, members, stats)
            n_events[i], reach[i] = ne, nr
            if j % 200 == 0:
                prog(0.12 + 0.6 * (e + j / max(1, len(idx))) / p["epochs"],
                     f"Giai đoạn {e + 1}/{p['epochs']}: {j}/{len(idx)} bài, {len(out['source']):,} sự kiện")
        rm = add = tri = drift = sel = 0
        if e < p["epochs"] - 1:
            code, rm, add = _rewire(code, slice(ev0, len(out["source"])), out, tix, U, p, rng)
            code, tri = _triadic(code, active, U, p, rng)
            es = np.array(out["source"][ev0:], dtype=np.int64)
            drift = _drift(U, es, tix[np.array(out["post"][ev0:], dtype=np.int64)], p)
            _conform(code, active, U, p)
            code, sel = _selective(code, active, U, p, rng)
        epoch_log.append({"giai_doan": e + 1, "so_bai": int(len(idx)), "su_kien": len(out["source"]) - ev0,
                          "nguoi_hoat_dong": int(active.sum()), **grow,
                          "bo_theo_doi": int(rm), "theo_doi_moi": int(add), "khep_tam_giac": int(tri),
                          "troi_so_thich": int(drift), "bo_theo_doi_chon_loc": int(sel),
                          "so_quan_he_theo_doi": int(len(code)),
                          **_net_stats(code, active, N, net_rng)})
    timing["lan_truyen"] = time.time() - t
    prog(0.75, "Đang dựng bảng cạnh")
    t = time.time()
    truth = _ground_truth(code, comms, U, p)
    chambers = {x["cong_dong"] for x in truth if x["la_buong"]}
    lean_val, lean = _leaning_arr(U)
    src = np.array(out["source"], dtype=np.int64)
    dst = np.array(out["target"], dtype=np.int64)
    pid = np.array(out["post"], dtype=np.int64)
    stn = np.array(out["stance"], dtype=np.int64)
    tm = np.array(out["time"])
    ok = src != dst
    keep_idx = np.where(ok)[0]
    width = len(str(N))
    uid = np.array([f"u{k:0{width}d}" for k in range(N)], dtype=object)
    lab_bin = np.array(["fake" if (x["label"] in ("fake", "misleading") or
                                   (x["label"] != "rac" and x.get("credibility", 0.9) < 0.5)) else "real"
                        for x in pool], dtype=object)
    stance_vi = np.array(["support", "refute", "neutral"], dtype=object)
    titles = np.array([x["title"] for x in pool], dtype=object)
    pids = np.array([x["id"] for x in pool], dtype=object)
    tnames = np.array(topics, dtype=object)
    labels = np.array([x["label"] for x in pool], dtype=object)
    loai = np.array([x["loai_bai"] for x in pool], dtype=object)
    start = datetime(2026, 10, 1)
    ts = np.array([(start + timedelta(minutes=float(m))).isoformat(timespec="minutes") for m in tm[keep_idx]],
                  dtype=object)
    texts = np.full(len(src), "", dtype=object)
    if p["text"]:
        rt = random.Random(seed * 13 + 1)
        kinds_cache = {}
        styles = cg.STYLES
        kinds_arr = out["kind"]
        parent = out["parent"]
        fol_by = None
        for k in keep_idx:
            kd = kinds_arr[k]
            if kd in ("cam_xuc", "thich_binh_luan"):
                continue
            x = pool[pid[k]]
            sty = styles[U["style"][src[k]]]
            if x["loai_bai"] == "rac":
                texts[k] = pp.junk_comment(x["kieu"], rt, uid[dst[k]] if kd == "binh_luan" and rt.random() < 0.3 else None)
                continue
            g = x.get("goc") or x["id"]
            if g not in kinds_cache:
                kinds_cache[g] = cg.post_kind(x)
            pk = kinds_cache[g]
            s = stance_vi[stn[k]]
            if kd == "binh_luan":
                texts[k] = cg.comment(x, pk, s, sty, rt, None)
            elif kd == "tra_loi":
                ps = stance_vi[stn[parent[k]]] if parent[k] >= 0 else "neutral"
                texts[k] = cg.reply(s, ps, sty, rt, pk)
            elif kd in ("chia_se", "chia_se_bac_bo"):
                texts[k] = cg.share_caption(kd == "chia_se_bac_bo", sty, rt, pk)
    react = np.array(out["react"], dtype=object)
    kind = np.array(out["kind"], dtype=object)
    rel = np.array(out["rel"], dtype=object)
    cols = {
        "source": uid[src[keep_idx]], "target": uid[dst[keep_idx]], "relation": rel[keep_idx],
        "event_id": pids[pid[keep_idx]], "label": lab_bin[pid[keep_idx]], "content": titles[pid[keep_idx]],
        "timestamp": ts, "source_stance": lean[src[keep_idx]], "target_stance": lean[dst[keep_idx]],
        "chu_de": tnames[tix[pid[keep_idx]]], "lap_truong": stance_vi[stn[keep_idx]],
        "nhan_kiem_chung": labels[pid[keep_idx]], "binh_luan": texts[keep_idx], "cam_xuc": react[keep_idx],
        "hanh_dong": kind[keep_idx], "loai_bai": loai[pid[keep_idx]],
    }
    df = pd.DataFrame(cols)
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    n_follow = 0
    if p["include_follow"]:
        active = np.zeros(N, bool)
        active[src[keep_idx]] = True
        active[dst[keep_idx]] = True
        active[authors] = True
        fu, fv = code // N, code % N
        m = active[fu] & active[fv]
        fu, fv = fu[m], fv[m]
        spreader = np.zeros(N, bool)
        fk = (lab_bin[pid] == "fake") & (stn == 0)
        spreader[src[fk]] = True
        spreader[authors[lab_bin == "fake"]] = True
        dom = np.argmax(U["interest"][:, :-1], 1)
        fdf = pd.DataFrame({
            "source": uid[fu], "target": uid[fv], "relation": "follow", "event_id": "follow",
            "label": np.where(spreader[fv], "fake", "real"), "content": "",
            "timestamp": (start + timedelta(minutes=minutes)).isoformat(timespec="minutes"),
            "source_stance": lean[fu], "target_stance": lean[fv], "chu_de": tnames[dom[fv]], "lap_truong": "",
            "nhan_kiem_chung": "", "binh_luan": "", "cam_xuc": "", "hanh_dong": "theo_doi", "loai_bai": ""})
        n_follow = len(fdf)
        df = pd.concat([df, fdf], ignore_index=True)
    timing["bang_canh"] = time.time() - t
    prog(0.9, "Đang tổng hợp báo cáo")
    nodes = [{"id": uid[k], "cong_dong": int(U["comm"][k]), "vai_tro": U["role"][k],
              "khuynh_huong": lean[k], "quan_diem": round(float(lean_val[k]), 3),
              "buong_dap_an": int(U["comm"][k]) if int(U["comm"][k]) in chambers else None,
              "tham_gia_giai_doan": int(join[k]) + 1,
              "roi_mang_giai_doan": int(leave[k]) + 1 if leave[k] < p["epochs"] else None} for k in range(N)]
    per_post = []
    ev_post = pd.Series(pid[keep_idx])
    kind_k = kind[keep_idx]
    by_post_kind = pd.crosstab(ev_post, kind_k) if len(keep_idx) else pd.DataFrame()
    top = np.argsort(-n_events)[:60]
    for i in top:
        x = pool[i]
        row = by_post_kind.loc[i].to_dict() if i in by_post_kind.index else {}
        per_post.append({"id": x["id"], "tieu_de": x["title"], "chu_de": topics[tix[i]], "nhan": x["label"],
                         "loai_bai": x["loai_bai"], "kieu": x["kieu"], "nguoi_dang": uid[authors[i]],
                         "vai_tro_nguoi_dang": ROLE_VI[U["role"][authors[i]]], "tiep_xuc": int(reach[i]),
                         "su_kien": int(n_events[i]), "theo_hanh_dong": {k: int(v) for k, v in row.items()}})
    styl_vi = cg.STYLE_VI
    parent_arr = np.array(out["parent"], dtype=np.int64)
    for item in per_post[:12]:
        i = next(k for k, x in enumerate(pool) if x["id"] == item["id"])
        evs = np.where((pid == i) & ok)[0]
        cmt = [e for e in evs if out["kind"][e] == "binh_luan"]
        rep_by = defaultdict(list)
        like_by = Counter()
        for e in evs:
            if out["kind"][e] == "tra_loi" and parent_arr[e] >= 0:
                rep_by[int(parent_arr[e])].append(e)
            elif out["kind"][e] == "thich_binh_luan" and parent_arr[e] >= 0:
                like_by[int(parent_arr[e])] += 1
        def _c(e):
            return {"nguoi": uid[src[e]], "giong": styl_vi[cg.STYLES[U["style"][src[e]]]],
                    "lap_truong": stance_vi[stn[e]], "noi_dung": texts[e], "sau": _fmt_age(tm[e] - post_time[i]),
                    "thich": int(like_by.get(int(e), 0)), "vai_tro": ROLE_VI[U["role"][src[e]]]}
        top_c = sorted(cmt, key=lambda e: (-(like_by.get(int(e), 0) + 2 * len(rep_by.get(int(e), []))), tm[e]))[:6]
        item["binh_luan_mau"] = [{**_c(e), "tra_loi": [_c(r) for r in sorted(rep_by.get(int(e), []), key=lambda r: tm[r])[:3]]}
                                 for e in top_c]
        shs = [e for e in evs if out["kind"][e] in ("chia_se", "chia_se_bac_bo")][:5]
        item["chia_se_mau"] = [{"nguoi": uid[src[e]], "bac_bo": out["kind"][e] == "chia_se_bac_bo", "noi_dung": texts[e],
                                "sau": _fmt_age(tm[e] - post_time[i])} for e in shs]
    role_counts = Counter(U["role"].tolist())
    report = {
        "tao_luc": datetime.now().isoformat(timespec="seconds"), "seed": seed, "tham_so": p,
        "kho_bai": pp.summary(pool), "chu_de": topics, "chu_de_ung_vien_buong": cands,
        "cong_dong": [{"cong_dong": c["id"], "so_nguoi": int((U["comm"] == c["id"]).sum()),
                       "buong_thiet_ke": c["buong_thiet_ke"], "kieu": c["kieu"], "chu_de_loi": c["_ten_chu_de"]}
                      for c in comms],
        "vai_tro": {ROLE_VI[k]: int(v) for k, v in role_counts.items()},
        "giai_doan": epoch_log, "dap_an_buong": truth,
        "mang_luoi": {"nguoi_tham_gia_muon": int((join > 0).sum()), "nguoi_roi_mang": int((leave < p["epochs"]).sum()),
                      "gan_the_ban_be": int(stats.get("gan_the", 0)),
                      "bai_co_tuong_tac_that": int(sum(1 for x in pool if x.get("tuong_tac_that"))),
                      "gio_dang_bai": np.bincount(((post_time % 1440) // 60).astype(int), minlength=24).tolist()},
        "so_buong_dap_an": len(chambers),
        "so_buong_tu_hinh_thanh": sum(1 for x in truth if x["la_buong"] and not x["buong_thiet_ke"]),
        "so_su_kien": int(len(keep_idx)), "so_canh_theo_doi": int(n_follow), "so_dong": int(len(df)),
        "so_quan_he_theo_doi_dau": int(len(code0)), "so_quan_he_theo_doi_cuoi": int(len(code)),
        "theo_hanh_dong": {k: int(v) for k, v in Counter(kind_k.tolist()).items()},
        "theo_loai_bai": {k: int(v) for k, v in Counter(loai[pid[keep_idx]].tolist()).items()},
        "bai_nhieu_tuong_tac": per_post, "nut": nodes,
        "thoi_gian_giay": {k: round(v, 1) for k, v in timing.items()},
        "tong_thoi_gian_giay": round(time.time() - T0, 1),
        "y_nghia_canh": "A → B: A tương tác (cảm xúc / bình luận / trả lời / chia sẻ / chia sẻ kèm bác bỏ) với nội "
                        "dung do B đăng, chia sẻ hoặc bình luận; follow = A theo dõi B.",
        "ghi_chu": "Người dùng ẩn danh, sinh ra. Biến thể và tin rác là nội dung tổng hợp (tong_hop). "
                   "Bình luận sinh từ mẫu câu, không phải bình luận thật.",
    }
    prog(1.0, "Xong")
    res = {"df": df, "report": report, "pool": pool}
    if len(_cache) > 2:
        _cache.clear()
    _cache[key] = res
    return res


def public_report(report: dict) -> dict:
    return {k: v for k, v in report.items() if k != "nut"}


def save_report(name: str, report: dict) -> str:
    """Lưu báo cáo (không kèm bảng nút) + bảng nút đáp án dạng CSV cạnh nhau."""
    os.makedirs(REPORT_DIR, exist_ok=True)
    base = os.path.join(REPORT_DIR, os.path.basename(name))
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(public_report(report), f, ensure_ascii=False, indent=1)
    pd.DataFrame(report["nut"]).to_csv(base + ".nodes.csv", index=False, encoding="utf-8-sig")
    return base + ".json"


def load_report(name: str) -> dict | None:
    path = os.path.join(REPORT_DIR, os.path.basename(name) + ".json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def nodes_csv_path(name: str) -> str | None:
    path = os.path.join(REPORT_DIR, os.path.basename(name) + ".nodes.csv")
    return path if os.path.exists(path) else None
