"""Dữ liệu dựng tay cho test mô phỏng/vá (không đọc dataset thật)."""
import random

import pandas as pd

from core import dataset_simulator as dsim


def tree_group(key: str, n_users: int = 20, n_events: int = 1, seed: int = 1, fake: bool = True) -> pd.DataFrame:
    """Cây lan truyền: n_users người cùng tham gia n_events sự kiện, mỗi sự kiện là 1 cây trả lời."""
    rnd = random.Random(seed)
    users = [f"u{i}" for i in range(n_users)]
    rows = []
    for e in range(n_events):
        order = users[:]
        rnd.shuffle(order)
        for i in range(1, len(order)):
            rows.append({"source": order[i], "target": order[rnd.randrange(0, i)], "relation": "reply",
                         "event_id": f"e{e}", "label": "fake" if fake else "real"})
    return dsim._finish(pd.DataFrame(rows), key, "Chủ đề " + key, "Nguồn " + key, key, key + ".csv")


def background(key: str, n_comm: int = 4, size: int = 25, seed: int = 3) -> pd.DataFrame:
    """Nền: cộng đồng ngẫu nhiên thưa, ít tin giả, vài cạnh nối sang nhau (không có buồng cấy)."""
    rnd = random.Random(seed)
    rows, ev = [], 0
    for c in range(n_comm):
        mem = [f"{c}_{i}" for i in range(size)]
        for u in mem:
            for v in mem:
                if u != v and rnd.random() < 0.06:
                    ev += 1
                    rows.append({"source": u, "target": v, "relation": "retweet", "event_id": f"bg{ev}",
                                 "label": "fake" if rnd.random() < 0.1 else "real"})
        for _ in range(3):
            ev += 1
            rows.append({"source": rnd.choice(mem), "target": f"{(c + 1) % n_comm}_0", "relation": "mention",
                         "event_id": f"bg{ev}", "label": "real"})
    return dsim._finish(pd.DataFrame(rows), key, "Nền", "Nền " + key, key, key + ".csv")


def planted_real(key: str = "nat", seed: int = 42) -> pd.DataFrame:
    """Dữ liệu 'thật' dựng tay có sẵn buồng (đánh dấu loai_dong = goc như dữ liệu người dùng chọn)."""
    d = dsim.generate_planted(n_communities=6, users_per_community=25, echo_ratio=0.5, seed=seed)
    return dsim._finish(d, key, "Thật dựng tay", "Nguồn " + key, key, key + ".csv")
