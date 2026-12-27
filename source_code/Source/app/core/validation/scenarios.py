"""
Sinh các kịch bản có đáp án.

Mỗi kịch bản gồm các cụm cấy và một nền (n_nen người chia nhóm thưa, nhãn và chủ đề hỗn hợp) để ngưỡng phân vị có ý nghĩa.
Cạnh u → v là u tương tác với nội dung của v.

    S1 buồng sạch          cụm dày, nhiều chu trình không bị lấp, một phe, một chủ đề
    S2 cascade (bẫy)       cụm dày nhưng không có chu trình (DAG)
    S3 cụm mở              có chu trình nhưng khoảng 50% cạnh ra ngoài, nhãn hỗn hợp
    S4 buồng + người rìa   như S1, thêm người chỉ tương tác vào thành viên, không nằm trên vòng
    S5 hai chiều dày       cụm cạnh hai chiều trên đồ thị dây cung (β₁ chính quy = 0)
    S6 cụm nhỏ (< 3)       các cặp người tương tác qua lại
    S7 nhiễu               S1 + x% cạnh ngẫu nhiên (x = `nhieu`, mặc định 10)
    S8 trộn hai phe        hai buồng lập trường đối lập trong cùng đồ thị

`ky_vong_beta1[id]`: với cụm thuộc `buong_dung` là cận dưới của β₁, với cụm bẫy (`cum_bay`) là giá trị chính xác. Không khớp
thì ném ScenarioInvariantError.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd

from .. import path_homology as ph

TEN = ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8")
CHU_DE_NEN = ("Chính trị", "Sức khoẻ", "Kinh tế", "Giải trí")


class ScenarioInvariantError(AssertionError):
    pass


@dataclass
class Scenario:
    ten: str
    df: pd.DataFrame
    nhan_dung: dict
    buong_dung: dict
    ky_vong_beta1: dict
    ghi_chu: str
    cum_bay: dict = field(default_factory=dict)
    cum: dict = field(default_factory=dict)


class _Builder:
    def __init__(self, seed: int):
        self.rnd = random.Random(seed)
        self.np = np.random.default_rng(seed)
        self.rows: list = []
        self.ev = 0
        self.t = 0

    def edge(self, u, v, w=1, label="fake", chu_de="COVID-19", stance=None, relation="retweet"):
        for _ in range(int(w)):
            self.ev += 1
            self.t += 1
            r = {"source": u, "target": v, "relation": relation, "event_id": f"ev{self.ev}", "label": label,
                 "timestamp": self.t, "chu_de": chu_de}
            if stance is not None:
                r["source_stance"], r["target_stance"] = stance
            self.rows.append(r)

    def df(self):
        return pd.DataFrame(self.rows)


def _background(b: _Builder, n_nen: int, prefix="n"):
    """Nhóm 12–20 người, cạnh nội bộ thưa, ~1 cạnh/người ra nhóm khác, nhãn & chủ đề hỗn hợp."""
    nodes = [f"{prefix}{i}" for i in range(n_nen)]
    groups, i = [], 0
    while i < n_nen:
        k = b.rnd.randint(12, 20)
        groups.append(nodes[i:i + k])
        i += k
    for gi, grp in enumerate(groups):
        for u in grp:
            for v in grp:
                if u != v and b.rnd.random() < 0.04:
                    b.edge(u, v, b.rnd.randint(1, 2), b.rnd.choice(("fake", "real")), b.rnd.choice(CHU_DE_NEN))
            other = groups[b.rnd.randrange(len(groups))]
            if other is not grp:
                b.edge(u, b.rnd.choice(other), 1, b.rnd.choice(("fake", "real")), b.rnd.choice(CHU_DE_NEN))
    return nodes


def _cycle_cluster(b: _Builder, members: list, mat_do: float, label="fake", chu_de="COVID-19", stance=None):
    """Chu trình Hamilton (mỗi người trên vòng) + nhiều chu trình 4–6 tới khi đạt mật độ."""
    n = len(members)
    order = members[:]
    b.rnd.shuffle(order)
    edges = set()
    for i in range(n):
        edges.add((order[i], order[(i + 1) % n]))
    target = mat_do * n * (n - 1)
    tries = 0
    while len(edges) < target and tries < 10_000:
        tries += 1
        k = b.rnd.choice((4, 5, 6))
        cyc = b.rnd.sample(members, min(k, n))
        for i in range(len(cyc)):
            edges.add((cyc[i], cyc[(i + 1) % len(cyc)]))
    for u, v in sorted(edges):
        b.edge(u, v, b.rnd.randint(2, 3), label, chu_de, stance)
    return edges


def _external(b: _Builder, members, outside, ratio, n_internal, label_fn=None, chu_de="COVID-19"):
    """Thêm ~ratio·n_internal cạnh từ thành viên ra ngoài (thông tin ngoài lọt vào)."""
    k = max(1, int(round(ratio * n_internal)))
    for _ in range(k):
        b.edge(b.rnd.choice(members), b.rnd.choice(outside), 1, (label_fn or (lambda: "real"))(), chu_de)


def _check(sc: Scenario, bien_the="chinh_quy") -> Scenario:
    g = nx.DiGraph()
    g.add_edges_from(zip(sc.df["source"], sc.df["target"]))
    for cid, nodes in sc.cum.items():
        b1 = ph.compute_betti(g.subgraph(nodes), bien_the)
        exp = sc.ky_vong_beta1[cid]
        ok = (b1 >= exp) if cid in sc.buong_dung else (b1 == exp)
        if not ok:
            raise ScenarioInvariantError(f"{sc.ten}: cụm {cid} có β₁ = {b1}, kỳ vọng "
                                         f"{'≥' if cid in sc.buong_dung else '='} {exp}")
    return sc


def _truth(all_nodes, chambers: dict, fringe: dict | None = None) -> dict:
    out = {n: {"buong": None, "loai": "ngoai"} for n in all_nodes}
    for cid, mem in chambers.items():
        for n in mem:
            out[n] = {"buong": cid, "loai": "loi"}
    for cid, mem in (fringe or {}).items():
        for n in mem:
            out[n] = {"buong": cid, "loai": "ria"}
    return out


def generate(name: str, seed: int, n_buong: int = 3, kich_thuoc: int = 25, mat_do_trong: float = 0.10,
             ty_le_ra_ngoai: float = 0.05, n_nen: int = 400, nhieu: float = 0.10, **kw) -> Scenario:
    """Sinh kịch bản `name` ∈ S1..S8 với hạt giống `seed` (cùng seed ⇒ cùng dữ liệu)."""
    if name not in TEN:
        raise ValueError(f"Kịch bản không hợp lệ: {name}")
    b = _Builder(seed * 1009 + TEN.index(name))
    bg = _background(b, n_nen)
    chambers, cum, beta, bay, fringe = {}, {}, {}, {}, {}
    note = ""
    if name in ("S1", "S4", "S7", "S8"):
        for c in range(n_buong if name != "S8" else 2):
            mem = [f"c{c}_{i}" for i in range(kich_thuoc)]
            stance = None
            label = "fake"
            if name == "S8":
                stance = (f"Phe {c + 1}", f"Phe {c + 1}")
                label = "real"
            edges = _cycle_cluster(b, mem, mat_do_trong, label=label, stance=stance)
            _external(b, mem, bg, ty_le_ra_ngoai, len(edges))
            chambers[c], cum[c], beta[c] = set(mem), set(mem), 1
            if name == "S4":
                fr = [f"r{c}_{i}" for i in range(10)]
                for f in fr:
                    for v in b.rnd.sample(mem, b.rnd.randint(2, 3)):
                        b.edge(f, v, 1, "fake")
                fringe[c] = set(fr)
        if name == "S7":
            all_nodes = sorted({*b.df()["source"], *b.df()["target"]})
            n_add = int(round(nhieu * len(b.rows)))
            for _ in range(n_add):
                u, v = b.rnd.sample(all_nodes, 2)
                b.edge(u, v, 1, b.rnd.choice(("fake", "real")), b.rnd.choice(CHU_DE_NEN))
            note = f"S1 + {int(nhieu * 100)}% cạnh ngẫu nhiên"
        if name == "S8":
            for r in b.rows:
                if "source_stance" not in r:
                    st = b.rnd.choice(("Phe 1", "Phe 2"))
                    r["source_stance"] = r["target_stance"] = st
                r["label"] = "real"
            note = "hai buồng lập trường đối lập"
    elif name == "S2":
        mem = [f"t{i}" for i in range(40)]
        order = mem[:]
        b.rnd.shuffle(order)
        closure = None
        for attempt in range(60):
            base = nx.DiGraph()
            base.add_nodes_from(order)
            p_e = 0.12 + 0.01 * attempt
            for i, u in enumerate(order):
                for j in range(i):
                    if b.rnd.random() < p_e:
                        base.add_edge(u, order[j])
            cand = nx.transitive_closure_dag(base)
            if cand.number_of_edges() and ph.compute_betti(cand, "chinh_quy") == 0:
                closure = cand
                break
        if closure is None:
            raise ScenarioInvariantError("S2: không sinh được cụm thác lan truyền có β₁ = 0")
        for u, v in sorted(closure.edges()):
            b.edge(u, v, 1, "fake")
        bay[0], cum[0], beta[0] = set(mem), set(closure.nodes()), 0
        note = "cụm dày dạng thác lan truyền (DAG), không có chu trình có hướng"
    elif name == "S3":
        mem = [f"o{i}" for i in range(kich_thuoc)]
        edges = _cycle_cluster(b, mem, mat_do_trong, label="fake")
        _external(b, mem, bg, 1.0, len(edges), label_fn=lambda: b.rnd.choice(("fake", "real")),
                  chu_de=b.rnd.choice(CHU_DE_NEN))
        for u in bg[:: max(1, len(bg) // 60)]:
            b.edge(u, b.rnd.choice(mem), 1, b.rnd.choice(("fake", "real")))
        bay[0], cum[0], beta[0] = set(mem), set(mem), None
        note = "cụm có vòng nhưng mở (cạnh ra ≈ cạnh trong), nhãn hỗn hợp"
    elif name == "S5":
        mem = [f"d{i}" for i in range(30)]
        und = nx.Graph()
        und.add_edge(mem[0], mem[1])
        for v in mem[2:]:
            a, c = b.rnd.choice(sorted(und.edges()))
            und.add_edge(v, a)
            und.add_edge(v, c)
        for a, c in sorted(und.edges()):
            b.edge(a, c, 2, "fake")
            b.edge(c, a, 2, "fake")
        bay[0], cum[0], beta[0] = set(mem), set(mem), 0
        note = "cụm cạnh hai chiều dày (đồ thị dây cung): mọi chu trình bị lấp ở biến thể chính quy"
    elif name == "S6":
        for i in range(20):
            a, c = f"p{i}a", f"p{i}b"
            b.edge(a, c, 2, "fake")
            b.edge(c, a, 2, "fake")
        note = "các cặp hai người: cộng đồng < 3 bị bỏ qua"
    df = b.df()
    nodes = sorted({*df["source"], *df["target"]})
    beta = {k: v for k, v in beta.items() if v is not None}
    cum = {k: v for k, v in cum.items() if k in beta}
    sc = Scenario(ten=name, df=df, nhan_dung=_truth(nodes, chambers, fringe), buong_dung=chambers,
                  ky_vong_beta1=beta, ghi_chu=note or name, cum_bay=bay, cum=cum)
    return _check(sc)
