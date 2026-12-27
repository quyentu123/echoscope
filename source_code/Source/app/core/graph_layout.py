"""
graph_layout.py
=================
Tính sẵn toạ độ sơ đồ mạng ở server để trình duyệt chỉ việc vẽ (không chạy
mô phỏng vật lý), giúp sơ đồ hiện ra gần như tức thì.

  1. Chọn tập nút hiển thị: chia hạn mức theo từng cộng đồng (ưu tiên buồng
     âm vang và cộng đồng nguy cơ), trong mỗi cộng đồng lấy nút bậc cao nhất.
  2. Xếp các cộng đồng thành các vòng tròn không chồng nhau theo đường xoắn ốc
     (cộng đồng lớn ở giữa).
  3. Xếp nút bên trong mỗi cộng đồng: spring layout nhỏ nếu <= 250 nút,
     ngược lại dùng phân bố hoa hướng dương (golden angle) theo bậc.
"""

from __future__ import annotations

import math
import random

import networkx as nx

GOLDEN_ANGLE = math.pi * (3 - math.sqrt(5))
NODE_SPACING = 14.0
COMMUNITY_GAP = 46.0


def _community_radius(n: int) -> float:
    return max(26.0, NODE_SPACING * math.sqrt(max(n, 1)) * 0.62 + 10)


def _select_nodes(g: nx.DiGraph, partition: dict, classification: dict, max_nodes: int) -> dict:
    """Trả {cid hoặc None: [node,...]} — tập nút sẽ hiển thị."""
    members: dict = {}
    for n in g.nodes():
        cid = partition.get(n)
        if cid is not None and cid not in classification:
            cid = None
        members.setdefault(cid, []).append(n)

    deg = dict(g.degree())
    for lst in members.values():
        lst.sort(key=lambda x: deg.get(x, 0), reverse=True)

    total = g.number_of_nodes()
    if total <= max_nodes:
        return members

    def priority(cid):
        c = classification.get(cid) or {}
        if c.get("la_echo_chamber"):
            return 0
        if c.get("trang_thai_cong_dong") == "dau_hieu":
            return 1
        return 2 if cid is not None else 3

    budget = max_nodes
    chosen: dict = {}
    order = sorted(members.keys(), key=lambda c: (priority(c), -len(members[c])))
    for cid in order:
        if budget <= 0:
            break
        if priority(cid) <= 1:
            k = min(len(members[cid]), 12, budget)
            chosen[cid] = members[cid][:k]
            budget -= k
    remaining = {cid: members[cid][len(chosen.get(cid, [])):] for cid in order}
    rem_total = sum(len(v) for v in remaining.values()) or 1
    for cid in order:
        if budget <= 0:
            break
        quota = int(round(max_nodes * len(remaining[cid]) / rem_total))
        if quota <= 0:
            continue
        take = remaining[cid][:min(quota, budget)]
        if cid is not None and len(chosen.get(cid, [])) + len(take) < 3:
            continue
        chosen.setdefault(cid, []).extend(take)
        budget -= len(take)
    return {cid: lst for cid, lst in chosen.items() if lst}


def _pack_circles(radii: list[float]) -> list[tuple[float, float]]:
    """Đặt các vòng tròn (đã sắp lớn -> nhỏ) không chồng nhau theo xoắn ốc."""
    placed: list[tuple[float, float, float]] = []
    out = []
    for r in radii:
        if not placed:
            placed.append((0.0, 0.0, r))
            out.append((0.0, 0.0))
            continue
        t = 0.0
        step = 0.35
        while True:
            dist = 18.0 * t
            x, y = dist * math.cos(t), dist * math.sin(t)
            ok = True
            for (px, py, pr) in placed:
                if (x - px) ** 2 + (y - py) ** 2 < (r + pr + COMMUNITY_GAP) ** 2:
                    ok = False
                    break
            if ok:
                placed.append((x, y, r))
                out.append((x, y))
                break
            t += step / max(1.0, math.sqrt(t + 1) * 0.6)
    return out


def _inner_layout(g: nx.DiGraph, nodes: list, radius: float, seed: int) -> dict:
    n = len(nodes)
    if n == 1:
        return {nodes[0]: (0.0, 0.0)}
    if n <= 250:
        sub = g.subgraph(nodes).to_undirected()
        rnd = random.Random(seed)
        init = {}
        for i, nd in enumerate(nodes):
            rr = math.sqrt((i + 0.5) / n)
            a = i * GOLDEN_ANGLE
            init[nd] = (rr * math.cos(a) + rnd.uniform(-0.02, 0.02), rr * math.sin(a))
        try:
            pos = nx.spring_layout(sub, pos=init, iterations=35, seed=seed, k=1.6 / math.sqrt(n))
        except Exception:
            pos = init
        cx = sum(p[0] for p in pos.values()) / n
        cy = sum(p[1] for p in pos.values()) / n
        polar = sorted(nodes, key=lambda nd: math.hypot(pos[nd][0] - cx, pos[nd][1] - cy))
        out = {}
        for rank, nd in enumerate(polar):
            ang = math.atan2(pos[nd][1] - cy, pos[nd][0] - cx)
            rr = (radius - 7) * math.sqrt((rank + 0.6) / n)
            out[nd] = (rr * math.cos(ang), rr * math.sin(ang))
        return out
    out = {}
    for i, nd in enumerate(nodes):
        rr = (radius - 6) * math.sqrt((i + 0.5) / n)
        a = i * GOLDEN_ANGLE
        out[nd] = (rr * math.cos(a), rr * math.sin(a))
    return out


def compute_layout(g: nx.DiGraph, partition: dict, classification: dict,
                   max_nodes: int = 2000, max_edges: int = 9000) -> dict:
    """Trả {"positions": {node: (x,y)}, "groups": [...], "edges": [(u,v,w)], "shown": int}."""
    chosen = _select_nodes(g, partition or {}, classification or {}, max_nodes)
    keys = sorted(chosen.keys(), key=lambda c: (c is None, -len(chosen[c])))
    radii = [_community_radius(len(chosen[c])) for c in keys]
    centers = _pack_circles(radii)

    positions: dict = {}
    groups = []
    for i, (cid, (cx, cy), r) in enumerate(zip(keys, centers, radii)):
        inner = _inner_layout(g, chosen[cid], r, seed=17 + i)
        for nd, (x, y) in inner.items():
            positions[nd] = (round(cx + x, 2), round(cy + y, 2))
        c = (classification or {}).get(cid) or {}
        groups.append({
            "id": cid if cid is not None else -1,
            "x": round(cx, 2), "y": round(cy, 2), "r": round(r, 2),
            "so_nut_hien_thi": len(chosen[cid]),
            "so_thanh_vien": c.get("so_thanh_vien", len(chosen[cid])),
            "la_echo_chamber": bool(c.get("la_echo_chamber")),
            "muc_do": c.get("muc_do_nguy_co", "thap" if cid is not None else "khac"),
            "so_dieu_kien_dat": c.get("so_dieu_kien_dat"),
            "trang_thai": c.get("trang_thai_cong_dong") or ("qua_nho" if cid is not None else "khac"),
            "so_muc_thieu": c.get("so_muc_thieu"),
        })

    shown = set(positions)
    edges = [(u, v, d.get("weight", 1)) for u, v, d in g.edges(data=True) if u in shown and v in shown and u != v]
    if len(edges) > max_edges:
        edges.sort(key=lambda e: e[2], reverse=True)
        edges = edges[:max_edges]
    return {"positions": positions, "groups": groups, "edges": edges, "shown": len(shown)}
