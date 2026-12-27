"""
sample_data.py
=================
Sinh dữ liệu mẫu (synthetic) cho dataset "social", dùng khi người dùng chưa
có file thật để tải lên, hoặc muốn có baseline để thử nghiệm nhanh giao diện.

Được sinh theo mô hình khối ngẫu nhiên có cấu trúc
(planted partition / stochastic block model đơn giản):
  - Chia N người dùng thành K cộng đồng.
  - Trong mỗi cộng đồng: xác suất tạo cạnh cao (mật độ nội bộ cao).
  - Giữa các cộng đồng: xác suất tạo cạnh thấp (ít liên kết ra ngoài).
  - Một số cộng đồng được "gán" là thiên về tin giả (fake_bias cao) và có
    xu hướng tạo nhiều chu trình khép kín (a->b->c->a) để mô phỏng đúng
    cấu trúc Echo Chamber mà Directed Path Homology cần phát hiện.
"""

from __future__ import annotations
import numpy as np
import pandas as pd


def generate_social_sample(
    n_communities: int = 5,
    users_per_community: int = 25,
    p_internal: float = 0.06,
    p_external: float = 0.01,
    echo_community_ratio: float = 0.4,
    cycle_boost: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Sinh bảng cạnh (source, target, relation, event_id, label) mô phỏng lan truyền tin.

    echo_community_ratio: tỉ lệ cộng đồng được dựng thành buồng âm vang (mật độ nội bộ cao, ít liên kết ngoài, nhiều tin giả).

    Lưu ý: đồ thị dày sinh ngẫu nhiên kiểu Erdos-Renyi thường có Betti_1 thấp vì các dây cung lấp gần hết chu trình. Do đó cộng
    đồng buồng được sinh chủ yếu từ nhiều chu trình ngắn chồng lấn (cycle_boost chu trình độ dài 3-4).
    """
    rng = np.random.default_rng(seed)
    relations = ["retweet", "reply", "mention", "follow", "quote"]

    users = []
    community_of = {}
    for c in range(n_communities):
        for i in range(users_per_community):
            uid = f"c{c}_u{i}"
            users.append(uid)
            community_of[uid] = c

    n_echo = max(1, int(round(n_communities * echo_community_ratio)))
    echo_communities = set(range(n_echo))

    rows = []
    event_counter = 0
    seen_edges = set()

    def new_event():
        nonlocal event_counter
        event_counter += 1
        return f"E{event_counter:05d}"

    def add_edge(u, v, relation, label):
        rows.append({"source": u, "target": v, "relation": relation, "event_id": new_event(), "label": label})

    community_members = {
        c: [u for u in users if community_of[u] == c] for c in range(n_communities)
    }

    for c in range(n_communities):
        members = community_members[c]
        is_echo = c in echo_communities
        fake_bias = 0.78 if is_echo else 0.15
        n_members = len(members)

        if is_echo and n_members >= 3:
            n_cycles = max(cycle_boost, n_members)
            for _ in range(n_cycles):
                k = 3 if rng.random() < 0.6 else 4
                cyc = rng.choice(members, size=min(k, n_members), replace=False)
                for i in range(len(cyc)):
                    u, v = cyc[i], cyc[(i + 1) % len(cyc)]
                    label = "fake" if rng.random() < fake_bias else "real"
                    add_edge(u, v, "retweet", label)
            p_in_light = p_internal * 0.5
            for u in members:
                for v in members:
                    if u == v:
                        continue
                    if rng.random() < p_in_light:
                        label = "fake" if rng.random() < fake_bias else "real"
                        add_edge(u, v, rng.choice(relations), label)
        else:
            for u in members:
                for v in members:
                    if u == v:
                        continue
                    if rng.random() < p_internal:
                        label = "fake" if rng.random() < fake_bias else "real"
                        add_edge(u, v, rng.choice(relations), label)

        other_users = [u for u in users if community_of[u] != c]
        if other_users:
            for u in members:
                n_out = max(1, int(len(other_users) * p_external))
                for v in rng.choice(other_users, size=min(n_out, len(other_users)), replace=False):
                    label = "fake" if rng.random() < 0.2 else "real"
                    add_edge(u, v, rng.choice(relations), label)

    df = pd.DataFrame(rows).drop_duplicates(subset=["source", "target", "event_id"]).reset_index(drop=True)
    return df
