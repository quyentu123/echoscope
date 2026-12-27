"""
dataset_simulator.py
=====================
"Tạo dữ liệu thử đa nguồn": ghép mẫu từ nhiều dataset đã xác nhận trong thư
mục dataset (mặc định C:\\dataset_echochamber) thành 1 dataset social chuẩn
(source, target, relation, event_id, label, ...) để thử phát hiện buồng âm vang.

Mỗi nguồn được lấy mẫu bằng "snowball" (lan theo hàng xóm từ các nút bậc cao)
để giữ nguyên cấu trúc cộng đồng, ID người dùng được gắn tiền tố nguồn để
không trùng giữa các nguồn. Kèm theo là bảng tham khảo: nguồn nào, dataset gì,
chủ đề nào, bao nhiêu người dùng / tương tác.

Thêm nguồn mới: thêm 1 mục vào SOURCES + 1 hàm loader trả về DataFrame có
các cột chuẩn (xem _finish()).
"""

from __future__ import annotations

import json
import os
import random
import threading
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from . import sample_data

EXTRACTED = os.path.join("DATASET MỚI", "extracted_for_app")
CONTRO = os.path.join(EXTRACTED, "controversy_detection")

GARIMELLA_TOPICS = {
    "beefban": ("Lệnh cấm thịt bò ở Ấn Độ (#beefban)", True),
    "gunsense": ("Kiểm soát súng ở Mỹ (#gunsense)", True),
    "baltimore": ("Bạo loạn Baltimore 2015 (#baltimore)", True),
    "indiana": ("Luật tự do tôn giáo Indiana (#indiana)", True),
    "indiasdaughter": ("Phim tài liệu India's Daughter (#indiasdaughter)", True),
    "nemtsov": ("Vụ ám sát Boris Nemtsov (#nemtsov)", True),
    "netanyahu": ("Bài phát biểu của Netanyahu tại Quốc hội Mỹ (#netanyahu)", True),
    "russia_march": ("Tuần hành ở Nga (#russia_march)", True),
    "ukraine": ("Xung đột Ukraine 2015 (#ukraine)", True),
    "leadersdebate": ("Tranh luận bầu cử Anh 2015 (#leadersdebate)", True),
    "germanwings": ("Tai nạn máy bay Germanwings (#germanwings) — đối chứng", False),
    "sxsw": ("Lễ hội SXSW (#sxsw) — đối chứng", False),
    "mothersday": ("Ngày của mẹ (#mothersday) — đối chứng", False),
    "jurassicworld": ("Phim Jurassic World (#jurassicworld) — đối chứng", False),
    "onedirection": ("Nhóm nhạc One Direction (#onedirection) — đối chứng", False),
    "ultralive": ("Lễ hội Ultra Music (#ultralive) — đối chứng", False),
    "nationalkissingday": ("Ngày quốc tế nụ hôn (#nationalkissingday) — đối chứng", False),
    "ff": ("Follow Friday (#ff) — đối chứng", False),
    "wcw": ("Women Crush Wednesday (#wcw) — đối chứng", False),
}

MCFAKE_TOPICS = {
    "politics": "Chính trị", "covid19": "COVID-19", "health": "Sức khoẻ",
    "entertainment": "Giải trí", "syria_conflict": "Xung đột Syria",
}

SOURCES = [
    {
        "key": "politisky24",
        "ten": "PolitiSky24 — Bluesky, bầu cử Mỹ 2024",
        "tac_gia": "Rostami et al., Findings of EMNLP 2025",
        "link": "https://arxiv.org/abs/2506.07606",
        "loai": "quan_diem",
        "chu_de": "Bầu cử Tổng thống Mỹ 2024 (Trump – Harris)",
        "files": [os.path.join(EXTRACTED, "user_network.csv"), os.path.join(EXTRACTED, "llm_user_stance_full.csv")],
        "mo_ta": "Mạng tương tác repost/quote giữa người dùng Bluesky có nhãn lập trường với Trump/Harris.",
        "ghi_chu_nhan": "Không có nhãn thật/giả → nhãn = thật; điều kiện 5 dùng độ đồng nhất quan điểm.",
    },
    {
        "key": "garimella",
        "ten": "Quantifying Controversy — mạng đăng lại trên Twitter",
        "tac_gia": "Garimella et al., WSDM 2016 / ACM TSC 2018",
        "link": "https://arxiv.org/abs/1507.05224",
        "loai": "quan_diem",
        "chu_de": "Thẻ # tranh cãi và đối chứng (2015)",
        "files": [os.path.join(CONTRO, "retweet_networks"), os.path.join(CONTRO, "communities_retweet_networks")],
        "mo_ta": "Mạng đăng lại của từng thẻ # kèm phân chia 2 phe (METIS) do tác giả công bố.",
        "ghi_chu_nhan": "Phe 1/Phe 2 dùng làm quan điểm; không có nhãn thật/giả → nhãn = thật.",
    },
    {
        "key": "mcfake",
        "ten": "MC-Fake — tin giả đa lĩnh vực trên Twitter",
        "tac_gia": "Min et al., WWW 2022 (NaCTeM)",
        "link": "https://www.nactem.ac.uk/mc-fake/",
        "loai": "tin_gia",
        "chu_de": "Chính trị, COVID-19, sức khoẻ, giải trí, xung đột Syria",
        "files": [os.path.join("mc_fake_100k", "mixed_by_topic")],
        "mo_ta": "Cây lan truyền đăng lại/trả lời với mã người dùng thật (lặp lại giữa nhiều tin) và nhãn giả/thật đã kiểm chứng.",
        "ghi_chu_nhan": "Nhãn thật/giả gốc của bộ dữ liệu.",
    },
    {
        "key": "pheme",
        "ten": "PHEME — luồng tin đồn trên Twitter",
        "tac_gia": "Zubiaga et al., PLoS ONE 2016; Kochkina et al., COLING 2018",
        "link": "https://doi.org/10.6084/m9.figshare.6392078",
        "loai": "tin_gia",
        "chu_de": "9 sự kiện thời sự (Charlie Hebdo, Ferguson, vụ bắt cóc con tin ở Sydney…)",
        "files": ["pheme_tweets_full.csv"],
        "mo_ta": "Quan hệ trả lời giữa người dùng trong các luồng tin đồn / không phải tin đồn.",
        "ghi_chu_nhan": "chuỗi không phải tin đồn và tin đồn 'true' → thật; tin đồn 'false' hoặc chưa xác minh → giả.",
    },
    {
        "key": "twitter16",
        "ten": "Twitter16 — cây lan truyền tin đồn (đối chứng)",
        "tac_gia": "Ma et al., ACL 2017",
        "link": "https://aclanthology.org/P17-1066/",
        "loai": "tin_gia",
        "chu_de": "Tin đồn Twitter đa chủ đề",
        "files": ["twitter16_rumor_propagation.csv"],
        "mo_ta": "Mỗi sự kiện là 1 cây độc lập → Betti₁ = 0. Dùng làm nhóm đối chứng 'không phải buồng'.",
        "ghi_chu_nhan": "Nhãn gốc của bộ dữ liệu.",
    },
    {
        "key": "synthetic",
        "ten": "Buồng cấy mô phỏng (sinh tự động)",
        "tac_gia": "EchoScope — planted partition",
        "link": None,
        "loai": "tong_hop",
        "chu_de": "Dữ liệu tổng hợp có buồng âm vang được cấy sẵn",
        "files": [],
        "mo_ta": "Cộng đồng dày, có chu trình khép kín và tỷ lệ tin giả cao — dùng làm 'đáp án mẫu' để kiểm tra ứng dụng tìm ra buồng.",
        "ghi_chu_nhan": "Dữ liệu sinh ngẫu nhiên, không phải dữ liệu thật.",
    },
    {
        "key": "real_posts",
        "ten": "Mô phỏng từ bài viết thật (Facebook)",
        "tac_gia": "EchoScope — mô phỏng lan truyền hiệu chỉnh theo tương tác thật",
        "link": None,
        "loai": "bai_that",
        "chu_de": "Các bài viết thật đã kiểm chứng (mục \"Từ bài viết thật\")",
        "files": [],
        "an_khoi_luoi": True,
        "mo_ta": "Nội dung, nhãn kiểm chứng và số tương tác tổng hợp là thật; người dùng là ẩn danh, sinh bởi mô phỏng.",
        "ghi_chu_nhan": "Độ tin cậy < 0.5 (giả / chưa xác minh) → giả; thật / gây hiểu lầm → thật.",
    },
    {
        "key": "social_world",
        "ten": "Mạng xã hội mô phỏng quy mô lớn",
        "tac_gia": "EchoScope — social_world_sim (đa chủ đề, 20k–50k người dùng)",
        "link": None,
        "loai": "tong_hop",
        "chu_de": "Toàn bộ kho bài thật + biến thể tổng hợp + tin rác, nhiều chủ đề",
        "files": [],
        "an_khoi_luoi": True,
        "mo_ta": "Bài gốc là thật đã kiểm chứng; biến thể và tin rác là nội dung tổng hợp; người dùng ẩn danh, sinh ra.",
        "ghi_chu_nhan": "Nhãn giả: bài giả / gây hiểu lầm / chưa xác minh (độ tin cậy < 0,5); nhãn thật: bài thật, đính chính, tin rác.",
    },
]

EXTERNAL_REFERENCES = [
    {"ten": "Higgs Twitter Dataset (SNAP)", "link": "https://snap.stanford.edu/data/higgs-twitter.html",
     "chu_de": "Lan truyền tin phát hiện hạt Higgs, 4 loại quan hệ", "quy_mo": "~456 nghìn người dùng"},
    {"ten": "Reddit Hyperlink Network (SNAP)", "link": "https://snap.stanford.edu/data/soc-RedditHyperlinks.html",
     "chu_de": "Liên kết giữa các nhóm thảo luận Reddit kèm cảm xúc", "quy_mo": "~55 nghìn nhóm thảo luận Reddit"},
    {"ten": "FakeNewsNet", "link": "https://github.com/KaiDMML/FakeNewsNet",
     "chu_de": "PolitiFact / GossipCop kèm bối cảnh mạng xã hội", "quy_mo": "~23 nghìn tin"},
    {"ten": "MuMiN", "link": "https://mumin-dataset.github.io/",
     "chu_de": "Tin giả đa ngôn ngữ, đa phương tiện kèm đồ thị Twitter", "quy_mo": "~21 triệu bài đăng"},
]


def source_catalog(root: str) -> list[dict]:
    """Danh sách nguồn kèm trạng thái có sẵn trên máy hay không."""
    out = []
    for s in SOURCES:
        missing = [f for f in s["files"] if not os.path.exists(os.path.join(root, f))]
        item = {k: v for k, v in s.items() if k != "files"}
        item["co_san"] = not missing
        item["thieu"] = missing
        if s["key"] == "garimella" and not missing:
            rt = os.path.join(root, CONTRO, "retweet_networks")
            item["chu_de_con"] = [{"key": k, "ten": v[0], "tranh_cai": v[1]} for k, v in GARIMELLA_TOPICS.items()
                                  if os.path.exists(os.path.join(rt, f"{k}_threshold_largest_CC.csv"))]
        if s["key"] == "mcfake" and not missing:
            d = os.path.join(root, "mc_fake_100k", "mixed_by_topic")
            item["chu_de_con"] = [{"key": k, "ten": v} for k, v in MCFAKE_TOPICS.items()
                                  if os.path.exists(os.path.join(d, f"mc_fake_{k}_mixed_part01.csv"))]
        out.append(item)
    return out


def snowball_nodes(src: pd.Series, tgt: pd.Series, budget: int, seed: int = 42,
                   seed_groups: dict | None = None) -> set:
    adj = defaultdict(set)
    for u, v in zip(src.tolist(), tgt.tolist()):
        if u != v:
            adj[u].add(v)
            adj[v].add(u)
    if len(adj) <= budget:
        return set(adj)
    deg = {n: len(nb) for n, nb in adj.items()}
    rnd = random.Random(seed)
    seeds = []
    if seed_groups:
        for nodes in seed_groups.values():
            cand = sorted((n for n in nodes if n in adj), key=lambda n: -deg[n])[:3]
            seeds.extend(cand)
    seeds += sorted(adj, key=lambda n: -deg[n])[:5]
    chosen, q = set(), deque()
    for s in seeds:
        if s not in chosen:
            chosen.add(s)
            q.append(s)
    while q and len(chosen) < budget:
        u = q.popleft()
        nbrs = list(adj[u])
        rnd.shuffle(nbrs)
        nbrs.sort(key=lambda n: -deg[n])
        added = 0
        for v in nbrs:
            if v not in chosen:
                chosen.add(v)
                q.append(v)
                added += 1
                if len(chosen) >= budget or added >= 12:
                    break
    return chosen


PROVENANCE_COLS = ("nguon_key", "nguon_file", "id_dong_goc", "loai_dong", "ma_thao_tac", "su_kien_muon")
LOAI_DONG = ("goc", "muon", "va", "tong_hop")


def _finish(df: pd.DataFrame, key: str, chu_de, ten_nguon: str, nguon_key: str | None = None,
            nguon_file=None, loai_dong: str = "goc") -> pd.DataFrame:
    """Chuẩn schema chung + tiền tố ID theo nguồn. `df.index` = chỉ số dòng trong file gốc (id_dong_goc)."""
    cols = ["source", "target", "relation", "event_id", "label"]
    for c in ("content", "timestamp", "source_stance", "target_stance", "binh_luan"):
        if c in df.columns:
            cols.append(c)
    out = df[cols].copy()
    out["source"] = key + ":" + out["source"].astype(str)
    out["target"] = key + ":" + out["target"].astype(str)
    out["event_id"] = key + ":" + out["event_id"].astype(str)
    out["nguon_dataset"] = ten_nguon
    out["chu_de"] = chu_de if isinstance(chu_de, str) else chu_de.values
    out["nguon_key"] = nguon_key or key
    out["nguon_file"] = nguon_file if isinstance(nguon_file, str) or nguon_file is None else nguon_file.values
    out["id_dong_goc"] = None if loai_dong == "tong_hop" else [str(i) for i in df.index]
    out["loai_dong"] = loai_dong
    out["ma_thao_tac"] = None
    out["su_kien_muon"] = None
    return out.reset_index(drop=True)


def load_politisky24(root: str, budget: int, opts: dict, seed: int) -> pd.DataFrame:
    net = pd.read_csv(os.path.join(root, EXTRACTED, "user_network.csv"))
    st = pd.read_csv(os.path.join(root, EXTRACTED, "llm_user_stance_full.csv"),
                     usecols=["UserId", "TargetEntity", "StanceLabel"])
    piv = st.pivot_table(index="UserId", columns="TargetEntity", values="StanceLabel", aggfunc="first")
    sc = {"Favor": 1, "Against": -1}
    score = piv.get("Trump", pd.Series(dtype=object)).map(sc).fillna(0) - piv.get("Harris", pd.Series(dtype=object)).map(sc).fillna(0)
    stance = score.map(lambda x: "Ủng hộ Trump" if x > 0 else ("Ủng hộ Harris" if x < 0 else "Trung lập"))
    types = opts.get("interaction_types") or ["Repost", "Quote"]
    min_count = int(opts.get("min_count", 2))
    users = set(stance.index)
    e = net[net["SourceUserId"].isin(users) & net["TargetUserId"].isin(users)
            & (net["SourceUserId"] != net["TargetUserId"]) & net["InteractionType"].isin(types)
            & (net["Count"] >= min_count)]
    groups = {s: set(stance[stance == s].index) for s in stance.unique()}
    keep = snowball_nodes(e["SourceUserId"], e["TargetUserId"], budget, seed, groups)
    e = e[e["SourceUserId"].isin(keep) & e["TargetUserId"].isin(keep)].copy()
    top_k = int(opts.get("top_k", 6))
    e = e.sort_values("Count", ascending=False).groupby("SourceUserId", sort=False).head(top_k)
    df = pd.DataFrame({
        "source": e["SourceUserId"].values, "target": e["TargetUserId"].values,
        "relation": e["InteractionType"].str.lower().values,
        "event_id": e["InteractionType"].str.lower().values,
        "label": "real",
        "source_stance": e["SourceUserId"].map(stance).values,
        "target_stance": e["TargetUserId"].map(stance).values,
    }, index=e.index)
    return _finish(df, "bsky", "Bầu cử Mỹ 2024 (Trump – Harris)", "PolitiSky24 (Bluesky)", "politisky24",
                   os.path.join(EXTRACTED, "user_network.csv"))


def load_garimella(root: str, budget: int, opts: dict, seed: int) -> pd.DataFrame:
    topics = opts.get("topics") or ["beefban", "gunsense", "baltimore", "germanwings"]
    per = max(30, budget // max(1, len(topics)))
    parts = []
    for t in topics:
        if t not in GARIMELLA_TOPICS:
            continue
        ep = os.path.join(root, CONTRO, "retweet_networks", f"{t}_threshold_largest_CC.csv")
        cp = os.path.join(root, CONTRO, "communities_retweet_networks", f"{t}.csv")
        if not os.path.exists(ep):
            continue
        e = pd.read_csv(ep, dtype={"source": str, "target": str})
        e = e[e["source"] != e["target"]]
        comm = {}
        if os.path.exists(cp):
            c = pd.read_csv(cp, dtype={"node": str, "community": str})
            comm = dict(zip(c["node"], "Phe " + c["community"]))
        groups = defaultdict(set)
        for n, g in comm.items():
            groups[g].add(n)
        keep = snowball_nodes(e["source"], e["target"], per, seed, groups or None)
        e = e[e["source"].isin(keep) & e["target"].isin(keep)]
        df = pd.DataFrame({
            "source": t + "_" + e["source"], "target": t + "_" + e["target"],
            "relation": "retweet", "event_id": t, "label": "real",
            "source_stance": [f"#{t} · {comm.get(x, '?')}" if comm.get(x) else None for x in e["source"]],
            "target_stance": [f"#{t} · {comm.get(x, '?')}" if comm.get(x) else None for x in e["target"]],
        })
        parts.append(_finish(df, "rt", GARIMELLA_TOPICS[t][0], "Garimella et al. (retweet)", "garimella",
                             os.path.join(CONTRO, "retweet_networks", f"{t}_threshold_largest_CC.csv")))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def load_mcfake(root: str, budget: int, opts: dict, seed: int) -> pd.DataFrame:
    topics = opts.get("topics") or ["politics", "covid19"]
    per = max(50, budget // max(1, len(topics)))
    parts = []
    for t in topics:
        p = os.path.join(root, "mc_fake_100k", "mixed_by_topic", f"mc_fake_{t}_mixed_part01.csv")
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p, dtype={"source": str, "target": str, "event_id": str})
        d = d[d["source"] != d["target"]]
        multi = pd.concat([d[["source", "event_id"]].rename(columns={"source": "u"}),
                           d[["target", "event_id"]].rename(columns={"target": "u"})]).drop_duplicates()
        ev_count = multi.groupby("u").size()
        core = set(ev_count[ev_count >= 2].index)
        dd = d[d["source"].isin(core) | d["target"].isin(core)]
        keep = snowball_nodes(dd["source"], dd["target"], per, seed)
        dd = dd[dd["source"].isin(keep) & dd["target"].isin(keep)].copy()
        if "content" not in dd.columns:
            dd["content"] = None
        parts.append(_finish(dd, "mcf", MCFAKE_TOPICS.get(t, t), "MC-Fake", "mcfake",
                             os.path.join("mc_fake_100k", "mixed_by_topic", f"mc_fake_{t}_mixed_part01.csv")))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def load_pheme(root: str, budget: int, opts: dict, seed: int) -> pd.DataFrame:
    d = pd.read_csv(os.path.join(root, "pheme_tweets_full.csv"),
                    usecols=["event", "thread_type", "thread_id", "tweet_id", "in_reply_to_status_id",
                             "user_id", "veracity", "text", "created_at"],
                    dtype={"tweet_id": str, "in_reply_to_status_id": str, "user_id": str, "thread_id": str})
    tweet_user = dict(zip(d["tweet_id"], d["user_id"]))
    r = d[d["in_reply_to_status_id"].notna()].copy()
    r["target"] = r["in_reply_to_status_id"].map(tweet_user)
    r = r[r["target"].notna() & (r["user_id"] != r["target"])]
    lab = np.where(r["thread_type"] == "non-rumour", "real", np.where(r["veracity"] == "true", "real", "fake"))
    df = pd.DataFrame({"source": r["user_id"], "target": r["target"], "relation": "reply",
                       "event_id": r["thread_id"], "label": lab, "content": r["text"], "timestamp": r["created_at"],
                       "chu_de_goc": r["event"]})
    keep = snowball_nodes(df["source"], df["target"], budget, seed)
    df = df[df["source"].isin(keep) & df["target"].isin(keep)]
    names = {"charliehebdo": "Vụ xả súng Charlie Hebdo", "ferguson": "Bạo loạn Ferguson", "sydneysiege": "Vụ bắt con tin Sydney",
             "ottawashooting": "Vụ xả súng Ottawa", "germanwings-crash": "Tai nạn Germanwings", "prince-toronto": "Tin đồn Prince ở Toronto",
             "putinmissing": "Tin đồn Putin mất tích", "ebola-essien": "Tin đồn Essien nhiễm Ebola", "gurlitt": "Bộ sưu tập tranh Gurlitt"}
    return _finish(df, "pheme", df["chu_de_goc"].map(lambda x: names.get(x, x)), "PHEME", "pheme", "pheme_tweets_full.csv")


def load_twitter16(root: str, budget: int, opts: dict, seed: int) -> pd.DataFrame:
    d = pd.read_csv(os.path.join(root, "twitter16_rumor_propagation.csv"), dtype=str)
    events = d["event_id"].unique().tolist()
    random.Random(seed).shuffle(events)
    chosen, n_users = [], 0
    sizes = d.groupby("event_id").size()
    for ev in events:
        chosen.append(ev)
        n_users += int(sizes[ev]) + 1
        if n_users >= budget:
            break
    df = d[d["event_id"].isin(chosen)]
    return _finish(df, "t16", "Tin đồn Twitter (đối chứng dạng cây)", "Twitter16", "twitter16",
                   "twitter16_rumor_propagation.csv")


def generate_planted(n_communities: int = 6, users_per_community: int = 33, echo_ratio: float = 0.5,
                     seed: int = 42, echo_density: float | None = None) -> pd.DataFrame:
    """Sinh dữ liệu có buồng âm vang cấy sẵn: buồng = nhiều chu trình có hướng
    dài 4–5 chồng lấn (ít "dây cung" nên Betti₁ cao), khép kín, tỉ lệ tin giả
    cao; cộng đồng thường = cạnh ngẫu nhiên thưa, ít tin giả."""
    rnd = np.random.default_rng(seed)
    n_echo = max(1, int(round(n_communities * echo_ratio)))
    members = {c: [f"c{c}_u{i}" for i in range(users_per_community)] for c in range(n_communities)}
    rows, ev = [], 0

    def add(u, v, fake_p, rel="retweet"):
        nonlocal ev
        ev += 1
        rows.append({"source": u, "target": v, "relation": rel, "event_id": f"E{ev:05d}",
                     "label": "fake" if rnd.random() < fake_p else "real"})

    everyone = [u for m in members.values() for u in m]
    for c, mem in members.items():
        n = len(mem)
        if c < n_echo:
            n_cyc = n // 2 + 2
            if echo_density:
                n_cyc = max(n_cyc, int(round(echo_density * n * (n - 1) / 5.5)))
            for _ in range(n_cyc):
                k = 5 if rnd.random() < 0.5 else 6
                cyc = rnd.choice(mem, size=min(k, n), replace=False)
                for i in range(len(cyc)):
                    add(cyc[i], cyc[(i + 1) % len(cyc)], 0.8)
            n_out = max(1, int(0.03 * n))
        else:
            for u in mem:
                for v in mem:
                    if u != v and rnd.random() < 0.04:
                        add(u, v, 0.12, rnd.choice(["retweet", "reply", "mention"]))
            n_out = max(2, int(0.12 * n))
        others = [u for u in everyone if not u.startswith(f"c{c}_")]
        for _ in range(n_out):
            add(rnd.choice(mem), rnd.choice(others), 0.2, "mention")
    return pd.DataFrame(rows).drop_duplicates(subset=["source", "target"]).reset_index(drop=True)


def load_synthetic(root: str, budget: int, opts: dict, seed: int) -> pd.DataFrame:
    n_comm = int(opts.get("n_communities", 6))
    upc = max(10, budget // max(1, n_comm))
    df = generate_planted(n_comm, upc, float(opts.get("echo_ratio", 0.5)), seed)
    return _finish(df, "syn", "Dữ liệu tổng hợp có buồng cấy sẵn", "Buồng cấy mô phỏng", "synthetic",
                   "(sinh tự động)", loai_dong="tong_hop")


def load_real_posts(root: str, budget: int, opts: dict, seed: int) -> pd.DataFrame:
    """Mô phỏng từ bài viết thật (core/real_post_sim.py). budget = số người dùng mô phỏng."""
    from . import real_post_sim as rps
    posts = rps.load_posts()
    ids = opts.get("post_ids")
    if ids:
        posts = [p for p in posts if p["id"] in set(ids)]
    res = rps.simulate(posts, {**(opts.get("params") or {}), "n_users": budget}, seed)
    df = res["df"].copy()
    return _finish(df, "rp", df["chu_de"], "Bài viết thật (mô phỏng)", "real_posts",
                   "(mô phỏng từ bài viết thật)", loai_dong="tong_hop")


def load_social_world(root: str, budget: int, opts: dict, seed: int) -> pd.DataFrame:
    """Mạng xã hội mô phỏng quy mô lớn (core/social_world_sim.py). budget = số người dùng."""
    from . import real_post_sim as rps, social_world_sim as sw
    posts = rps.load_posts()
    ids = opts.get("post_ids")
    if ids:
        posts = [p for p in posts if p["id"] in set(ids)]
    res = sw.simulate(posts, {**(opts.get("params") or {}), "n_users": budget}, seed)
    df = res["df"]
    return _finish(df, "sw", df["chu_de"], "Mạng xã hội mô phỏng", "social_world",
                   "(mạng xã hội mô phỏng quy mô lớn)", loai_dong="tong_hop")


LOADERS = {
    "politisky24": load_politisky24, "garimella": load_garimella, "mcfake": load_mcfake,
    "pheme": load_pheme, "twitter16": load_twitter16, "synthetic": load_synthetic,
    "real_posts": load_real_posts, "social_world": load_social_world,
}


UPLOAD_KEY_PREFIX = "up_"
_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")
INSPECT_CACHE_PATH = os.path.join(_DATA_DIR, "uploaded_inspect_cache.json")
_inspect_lock = threading.Lock()

NGUON_NHAN = {
    "upload": "Tải lên", "add_local_dataset": "Chọn từ thư mục", "reuse_uploaded_file": "Dùng lại",
    "finalize_mapping": "Đã ánh xạ cột", "apply_ai_filter": "Đã lọc tự động", "khoi_phuc_tu_backup": "Khôi phục",
    "mo_phong_dataset": "Bản mô phỏng",
}


def uploaded_key(stored_filename: str) -> str:
    return UPLOAD_KEY_PREFIX + os.path.splitext(stored_filename)[0][:8]


def _lower_cols(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def inspect_uploaded_file(path: str) -> dict:
    from .column_mapper import missing_required_columns
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext in (".csv", ".tsv"):
            from .column_mapper import read_raw
            head = read_raw(path, nrows=200)
        elif ext in (".xls", ".xlsx"):
            head = pd.read_excel(path, nrows=200)
        elif ext == ".json":
            from .column_mapper import read_raw
            head = read_raw(path).head(200)
        else:
            return {"dung_duoc": False, "ly_do": f"Định dạng {ext} chưa hỗ trợ", "cot": [], "thieu_cot": [],
                    "co_quan_diem": False, "co_nhan_fake": None, "la_ban_mo_phong": False}
    except Exception as e:
        return {"dung_duoc": False, "ly_do": "Không đọc được nội dung", "cot": [], "thieu_cot": [],
                "co_quan_diem": False, "co_nhan_fake": None, "la_ban_mo_phong": False}
    head = _lower_cols(head)
    cols = list(head.columns)
    thieu = missing_required_columns(head, "social")
    co_fake = None
    if "label" in head.columns:
        co_fake = bool(head["label"].astype(str).str.strip().str.lower().isin(["fake", "false", "1"]).any())
    return {
        "dung_duoc": not thieu,
        "ly_do": ("Thiếu cột: " + ", ".join(thieu)) if thieu else None,
        "cot": cols, "thieu_cot": thieu,
        "co_quan_diem": "source_stance" in cols or "target_stance" in cols,
        "co_nhan_fake": co_fake,
        "la_ban_mo_phong": "nguon_dataset" in cols,
    }


def _load_inspect_cache() -> dict:
    try:
        with open(INSPECT_CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save_inspect_cache(cache: dict) -> None:
    os.makedirs(_DATA_DIR, exist_ok=True)
    tmp = INSPECT_CACHE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False)
    os.replace(tmp, INSPECT_CACHE_PATH)


def forget_uploaded_inspect(stored_filename: str) -> None:
    with _inspect_lock:
        cache = _load_inspect_cache()
        if cache.pop(stored_filename, None) is not None:
            _save_inspect_cache(cache)


def uploaded_catalog(registry: dict, upload_dir: str) -> list[dict]:
    """Danh sách file đã thêm vào web (mới nhất trước), kèm kết quả kiểm tra dùng được hay không."""
    out = []
    with _inspect_lock:
        cache = _load_inspect_cache()
        changed = False
        for stored, meta in registry.items():
            if meta.get("dataset_type", "social") != "social":
                continue
            p = os.path.join(upload_dir, stored)
            if not os.path.isfile(p):
                continue
            stt = os.stat(p)
            hit = cache.get(stored)
            if not hit or hit.get("mtime") != stt.st_mtime or hit.get("size") != stt.st_size:
                hit = {**inspect_uploaded_file(p), "mtime": stt.st_mtime, "size": stt.st_size}
                cache[stored] = hit
                changed = True
            nguon = meta.get("nguon") or ""
            out.append({
                "key": uploaded_key(stored), "stored_filename": stored,
                "ten_goc": meta.get("ten_goc") or stored, "nguon": nguon,
                "nguon_nhan": NGUON_NHAN.get(nguon, nguon), "them_luc": meta.get("them_luc"),
                "kich_thuoc": stt.st_size, "dung_duoc": hit["dung_duoc"], "ly_do": hit["ly_do"],
                "thieu_cot": hit["thieu_cot"], "co_quan_diem": hit["co_quan_diem"],
                "la_ban_mo_phong": hit["la_ban_mo_phong"],
            })
        stale = [k for k in cache if k not in registry]
        for k in stale:
            cache.pop(k)
        if changed or stale:
            _save_inspect_cache(cache)
    out.sort(key=lambda r: r.get("them_luc") or "", reverse=True)
    return out


def uploaded_meta(ten_goc: str, nguon_nhan: str, them_luc: str | None) -> dict:
    ngay = (them_luc or "")[:10]
    return {"ten": "Tải lên — " + ten_goc, "tac_gia": f"Người dùng tải lên ({nguon_nhan}{', ' + ngay if ngay else ''})",
            "link": None, "loai": "tai_len", "ghi_chu_nhan": "Nhãn theo tệp gốc."}


def load_uploaded(path: str, key: str, ten_goc: str, budget: int, opts: dict, seed: int) -> pd.DataFrame:
    from .column_mapper import read_raw, missing_required_columns
    from .data_loader import load_dataframe
    raw = _lower_cols(read_raw(path))
    thieu = missing_required_columns(raw, "social")
    if thieu:
        raise ValueError(f"Tệp '{ten_goc}' còn thiếu cột: {', '.join(thieu)} — hãy ánh xạ cột ở trang Nạp dữ liệu trước.")
    raw = raw.reset_index(drop=True)
    raw["__dong_goc__"] = raw.index
    from .data_loader import DataValidationError, KHONG_NHAN
    from .file_checker import nhan_ngau_nhien
    if "label" in raw.columns and (nhan_ngau_nhien(raw) or (raw["label"].astype(str) == KHONG_NHAN).all()):
        if not {"source_stance", "target_stance"} & set(raw.columns):
            raise DataValidationError(f"Tệp '{ten_goc}' không có nhãn thật/giả nên không trộn vào bộ mô phỏng được. "
                                      "Cách sửa: bỏ chọn tệp này, hoặc thêm cột label (fake/real) rồi nạp lại.")
        raw["label"] = "real"
    df = load_dataframe(raw, "social")
    if "chu_de" not in df.columns and "topic" in df.columns:
        df = df.rename(columns={"topic": "chu_de"})

    groups = None
    if "source_stance" in df.columns:
        st = df[["source", "source_stance"]].dropna().drop_duplicates("source")
        groups = {s: set(g["source"]) for s, g in st.groupby("source_stance")}
    nodes = snowball_nodes(df["source"], df["target"], budget, seed, groups)
    df = df[df["source"].isin(nodes) & df["target"].isin(nodes)].copy()

    if "nguon_dataset" in df.columns:
        cols = ["source", "target", "relation", "event_id", "label"]
        cols += [c for c in ("content", "timestamp", "source_stance", "target_stance") if c in df.columns]
        out = df[cols].copy()
        out["nguon_dataset"] = df["nguon_dataset"].values
        out["chu_de"] = df["chu_de"].values if "chu_de" in df.columns else (opts.get("chu_de") or ten_goc)
        cay = out["nguon_dataset"].astype(str).eq("Buồng cấy mô phỏng")
        for c in PROVENANCE_COLS:
            out[c] = df[c].values if c in df.columns else None
        out["nguon_key"] = out["nguon_key"].where(out["nguon_key"].notna(), key)
        out["nguon_file"] = out["nguon_file"].where(out["nguon_file"].notna(), ten_goc)
        out["id_dong_goc"] = out["id_dong_goc"].where(out["id_dong_goc"].notna(), df["__dong_goc__"].astype(str).values)
        out["loai_dong"] = out["loai_dong"].where(out["loai_dong"].notna(), np.where(cay, "tong_hop", "goc"))
        return out.reset_index(drop=True)

    chu_de = df["chu_de"] if "chu_de" in df.columns else (opts.get("chu_de") or ten_goc)
    out = _finish(df.set_index("__dong_goc__"), key, chu_de, "Tải lên — " + ten_goc, key, ten_goc)
    if opts.get("giu_id_goc"):
        out["source"] = df["source"].astype(str).values
        out["target"] = df["target"].astype(str).values
    return out


LABEL_TO_KEY = {
    "PolitiSky24 (Bluesky)": "politisky24", "Garimella et al. (retweet)": "garimella", "MC-Fake": "mcfake",
    "PHEME": "pheme", "Twitter16": "twitter16", "Buồng cấy mô phỏng": "synthetic",
    "Bài viết thật (mô phỏng)": "real_posts", "Mạng xã hội mô phỏng": "social_world",
}


def source_meta_by_label() -> dict:
    by_key = {s["key"]: s for s in SOURCES}
    return {lbl: by_key[k] for lbl, k in LABEL_TO_KEY.items()}


def summarize(df: pd.DataFrame, source_meta: dict | None = None) -> list[dict]:
    """Bảng tham khảo: mỗi (nguồn, chủ đề) bao nhiêu người dùng / tương tác / sự kiện."""
    source_meta = source_meta or source_meta_by_label()
    rows = []
    for (ten, chu_de), g in df.groupby(["nguon_dataset", "chu_de"], sort=False):
        users = pd.unique(pd.concat([g["source"], g["target"]]))
        meta = source_meta.get(ten, {})
        rows.append({
            "nguon": meta.get("tac_gia"), "dataset": meta.get("ten", ten), "link": meta.get("link"),
            "loai": meta.get("loai"), "chu_de": chu_de, "so_nguoi_dung": int(len(users)),
            "so_tuong_tac": int(len(g)), "so_su_kien": int(g["event_id"].nunique()),
            "ty_le_fake": round(float((g["label"] == "fake").mean()) * 100, 1),
            "co_quan_diem": bool("source_stance" in g.columns and g["source_stance"].notna().any()),
            "ghi_chu_nhan": meta.get("ghi_chu_nhan"),
        })
    return rows


TRUOT_TEN = {"dieu_kien_1_density": "mat_do", "dieu_kien_2_external_thap": "ket_noi_ngoai",
             "dieu_kien_3_scc": "scc", "dieu_kien_4_betti1": "beta_1", "dieu_kien_5": "tin_gia"}
TEN_DIEU_KIEN = {"mat_do": "mật độ", "ket_noi_ngoai": "kết nối ngoài", "scc": "SCC", "beta_1": "β₁",
                 "tin_gia": "tin giả/đồng nhất", "ca_nhan": "cấp cá nhân"}


def tree_ratio(df: pd.DataFrame) -> dict:
    """nguon_key -> tỉ lệ sự kiện có đồ thị lan truyền dạng cây/rừng (vô hướng không chu trình ⇒ β₁ = 0).
    Chỉ xét sự kiện lan qua ≥ 3 người (sự kiện 1 cạnh luôn là "cây" nên không nói lên gì); nguồn không có thì bỏ."""
    out = {}
    if "nguon_key" not in df.columns or df.empty:
        return out
    for key, g in df[df["source"] != df["target"]].groupby("nguon_key", sort=True):
        n_ev = n_cay = 0
        for _, e in g.groupby("event_id", sort=False):
            pairs = {tuple(sorted((u, v))) for u, v in zip(e["source"], e["target"])}
            nodes = {x for p in pairs for x in p}
            if len(nodes) < 3:
                continue
            n_ev += 1
            n_cay += int(len(pairs) <= len(nodes) - 1)
        if n_ev:
            out[str(key)] = round(n_cay / n_ev, 4)
    return out


def diagnose(df: pd.DataFrame, out: dict) -> dict:
    """Chẩn đoán trên kết quả pipeline: số cộng đồng/buồng, điều kiện trượt, lý do chính."""
    from collections import Counter
    cls = out["classification"]
    comms = []
    truot = Counter()
    for cid, c in cls.items():
        fail = [TRUOT_TEN[k] for k, v in (c.get("chi_tiet_dieu_kien") or {}).items() if not v and k in TRUOT_TEN]
        if c.get("dat_dieu_kien_6") is False:
            fail.append("ca_nhan")
        truot.update(fail)
        comms.append({"id": cid, "so_dieu_kien_dat": c.get("so_dieu_kien_dat", 0), "truot": fail,
                      "beta_1": c.get("betti_1"), "mat_do": c.get("internal_density"),
                      "ket_noi_ngoai": c.get("external_connectivity"), "kich_thuoc": c.get("so_thanh_vien"),
                      "la_buong": bool(c.get("la_echo_chamber"))})
    comms.sort(key=lambda r: (-r["so_dieu_kien_dat"], -(r["beta_1"] or 0), str(r["id"])))
    cay = tree_ratio(df)
    names = {s["key"]: s["ten"].split(" — ")[0] for s in SOURCES}
    ly_do = [f"{names.get(k, k)}: {round(r * 100)}% sự kiện là cây lan truyền (β₁ = 0)" for k, r in cay.items() if r >= 0.8]
    n_buong = sum(1 for c in cls.values() if c.get("la_echo_chamber"))
    if not n_buong and truot:
        k, n = truot.most_common(1)[0]
        ly_do.append(f"Điều kiện trượt nhiều nhất: {TEN_DIEU_KIEN[k]} ({n}/{len(cls)} cộng đồng).")
    return {"so_cong_dong": len(cls), "so_buong": n_buong, "ly_do_chinh": ly_do,
            "ty_le_su_kien_cay": cay, "cong_dong": comms[:15], "nguong": out.get("thresholds")}


POTENTIAL_SAMPLE = 1000


def _source_signature(root: str, key: str) -> list:
    s = next((x for x in SOURCES if x["key"] == key), None)
    sig = []
    for f in (s or {}).get("files", []):
        p = os.path.join(root, f)
        if os.path.isfile(p):
            sig.append([f, int(os.path.getmtime(p)), os.path.getsize(p)])
        elif os.path.isdir(p):
            sig.append([f, int(os.path.getmtime(p)), len(os.listdir(p))])
    return sig


def potential_units(root: str) -> list:
    """(nguồn, chủ đề con) có sẵn trên máy để tính tiềm năng; bỏ nguồn tổng hợp."""
    units = []
    for s in source_catalog(root):
        if not s["co_san"] or s["key"] == "synthetic":
            continue
        subs = s.get("chu_de_con") or []
        units += [(s["key"], t["key"]) for t in subs] if subs else [(s["key"], None)]
    return units


def _load_unit(root: str, key: str, topic, seed: int) -> pd.DataFrame:
    return LOADERS[key](root, POTENTIAL_SAMPLE, {"topics": [topic]} if topic else {}, seed)


def potential_index(root: str, params: dict, seed: int = 42, time_budget: float = 150.0, on_detail=None) -> dict:
    """Chạy phát hiện một lần trên mẫu chuẩn (1.000 người) của từng nguồn/chủ đề; lưu cache,
    vô hiệu khi file nguồn đổi. Hết ngân sách thời gian thì dừng, phần còn lại tính ở lần sau."""
    import time
    from . import pipeline_core as pcore
    from . import sim_manifest as sman
    cache = sman.load_potential()
    t0 = time.time()
    changed = False
    for key, topic in potential_units(root):
        uid = f"{key}|{topic or ''}"
        sig = _source_signature(root, key)
        hit = cache.get(uid)
        if hit and hit.get("chu_ky") == sig and hit.get("seed") == seed:
            continue
        if time.time() - t0 > time_budget:
            break
        if on_detail:
            on_detail(f"B1 · tính tiềm năng buồng: {uid.rstrip('|')}")
        try:
            d = _load_unit(root, key, topic, seed)
            if d.empty:
                continue
            out = pcore.run_headless(d, params, seed=seed)
            best = max(out["classification"].items(), key=lambda kv: (kv[1].get("so_dieu_kien_dat", 0),
                                                                   kv[1].get("betti_1", 0)), default=None)
            mem = [n for n, c in out["partition"].items() if best and c == best[0]]
            cache[uid] = {"nguon_key": key, "chu_de_con": topic, "chu_ky": sig, "seed": seed,
                          "so_cong_dong": len(out["classification"]),
                          "tot_nhat_dat": best[1].get("so_dieu_kien_dat", 0) if best else 0,
                          "beta_1_lon_nhat": max((c.get("betti_1", 0) for c in out["classification"].values()), default=0),
                          "la_cay": tree_ratio(d).get(key, 0.0) >= 0.8, "thanh_vien": sorted(map(str, mem))[:300]}
        except Exception as e:
            cache[uid] = {"nguon_key": key, "chu_de_con": topic, "chu_ky": sig, "seed": seed, "loi": str(e)[:200],
                          "tot_nhat_dat": 0}
        changed = True
    if changed:
        sman.save_potential(cache)
    return cache


def borrow_real_data(root: str, df: pd.DataFrame, params: dict, seed: int = 42, on_detail=None):
    """B1: nguồn/chủ đề có cộng đồng đạt ≥ 4/5 điều kiện (chưa có trong dataset) -> mẫu snowball quanh cộng đồng đó."""
    cache = potential_index(root, params, seed, on_detail=on_detail)
    have = set(df["nguon_key"].dropna().astype(str)) if "nguon_key" in df.columns else set()
    have_topics = set(df["chu_de"].dropna().astype(str)) if "chu_de" in df.columns else set()
    cands = []
    for uid, r in cache.items():
        if r.get("loi") or r.get("tot_nhat_dat", 0) < 4 or not r.get("thanh_vien"):
            continue
        topic_name = (GARIMELLA_TOPICS.get(r["chu_de_con"], [None])[0] if r["nguon_key"] == "garimella"
                      else MCFAKE_TOPICS.get(r["chu_de_con"]) if r["nguon_key"] == "mcfake" else None)
        if r["nguon_key"] in have and (topic_name is None or topic_name in have_topics):
            continue
        cands.append((-r["tot_nhat_dat"], -r.get("beta_1_lon_nhat", 0), uid, r))
    if not cands:
        return None
    _, _, uid, r = sorted(cands, key=lambda x: (x[0], x[1], x[2]))[0]
    d = _load_unit(root, r["nguon_key"], r["chu_de_con"], seed)
    core = set(r["thanh_vien"])
    nb = set()
    for u, v in zip(d["source"], d["target"]):
        if u in core or v in core:
            nb.update((u, v))
    keep = core | set(sorted(nb - core)[:max(10, len(core))])
    add = d[d["source"].isin(keep) & d["target"].isin(keep)].copy()
    if "event_id" in df.columns and len(df):
        k = ["source", "target", "relation", "event_id"]
        add = add.merge(df[k].drop_duplicates(), on=k, how="left", indicator=True)
        add = add[add["_merge"] == "left_only"].drop(columns="_merge")
    if add.empty:
        return None
    mo_ta = {"nguon_key": r["nguon_key"], "chu_de_con": [r["chu_de_con"]] if r["chu_de_con"] else [],
             "ly_do": f"cộng đồng tốt nhất đạt {r['tot_nhat_dat']}/5 điều kiện", "so_dong": int(len(add))}
    return add.reset_index(drop=True), mo_ta
