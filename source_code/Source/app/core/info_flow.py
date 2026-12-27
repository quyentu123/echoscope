"""
info_flow.py
============
Luồng thông tin dẫn tới một người dùng: đường vào theo từng sự kiện (tác giả gốc → … → người dùng), cổng vào buồng,
vòng khép kín đi qua người dùng, mốc thời gian bị cô lập.

Dòng u → v là u tương tác với nội dung của v, thông tin chảy v → u. Đường đi được tìm theo chiều cạnh từ người dùng tới
tác giả gốc rồi đảo lại khi hiển thị.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque

import pandas as pd

from . import path_homology as ph
from .chamber_profile import real_time


def _code(code_map, v):
    return (code_map or {}).get(v, str(v))


def build_flow_index(df_annot: pd.DataFrame) -> dict:
    """{"su_kien": {event_id: {"rows": [idx], "nguon_goc": set}}, "theo_nguoi": {node: [idx dòng source == node]}}."""
    su_kien: dict = {}
    for ev, idx in df_annot.groupby("event_id", sort=False).indices.items():
        sub = df_annot.iloc[idx]
        srcs = set(sub["source"])
        roots = set(sub["target"]) - srcs
        su_kien[ev] = {"rows": list(idx), "nguon_goc": roots}
    theo_nguoi = {k: list(v) for k, v in df_annot.groupby("source", sort=False).indices.items()}
    return {"su_kien": su_kien, "theo_nguoi": theo_nguoi}


def _bfs_to_root(rows: pd.DataFrame, start, roots: set):
    adj = defaultdict(list)
    for s, t in zip(rows["source"], rows["target"]):
        if s != t:
            adj[s].append(t)
    prev = {start: None}
    q = deque([start])
    while q:
        v = q.popleft()
        if v in roots and v != start:
            path = []
            while v is not None:
                path.append(v)
                v = prev[v]
            return list(reversed(path))
        for w in sorted(set(adj.get(v, ())), key=str):
            if w not in prev:
                prev[w] = v
                q.append(w)
    return None


def cycles_through(u, h, max_len: int, max_found: int) -> list:
    """Chu trình đơn độ dài ≥ 3 trong h quay về u (DFS giới hạn độ sâu)."""
    found = []
    if u not in h:
        return found
    stack = [(u, [u], {u})]
    while stack and len(found) < max_found:
        v, path, seen = stack.pop()
        for w in sorted(h.successors(v), key=str, reverse=True):
            if w == u and len(path) >= 3:
                found.append(tuple(path))
                if len(found) >= max_found:
                    break
            elif w not in seen and len(path) < max_len:
                stack.append((w, path + [w], seen | {w}))
    return found


def explain_user_flow(u, df_annot, g, partition, classification, user_df, params, flow_index=None,
                      code_map=None) -> dict:
    """Trả phần `luong` của kết quả phân tích một người dùng."""
    fi = flow_index or build_flow_index(df_annot)
    labels = dict(zip(user_df["node"], user_df["nhan"])) if user_df is not None and len(user_df) else {}
    rec = user_df.loc[u].to_dict() if (user_df is not None and u in user_df.index) else {}
    cu = partition.get(u)
    la_buong_u = bool(classification.get(cu, {}).get("la_echo_chamber"))

    def node_info(v, vai_tro):
        c = partition.get(v)
        return {"node": v, "hien_thi": _code(code_map, v), "community_id": c,
                "la_buong": bool(classification.get(c, {}).get("la_echo_chamber")),
                "nhan": labels.get(v), "vai_tro": vai_tro}

    my_rows = fi["theo_nguoi"].get(u, [])
    sub_u = df_annot.iloc[my_rows] if my_rows else df_annot.iloc[0:0]
    ev_count = Counter(sub_u["event_id"]) if len(sub_u) else Counter()
    ev_topic = {}
    for ev in ev_count:
        rows = df_annot.iloc[fi["su_kien"][ev]["rows"]]
        tc = Counter(rows["chu_de_dong"].dropna()) if "chu_de_dong" in rows.columns else Counter()
        ev_topic[ev] = tc.most_common(1)[0][0] if tc else None
    main_topic = rec.get("chu_de_chinh")
    order = sorted(ev_count, key=lambda e: (ev_topic.get(e) != main_topic or main_topic is None,
                                            -ev_count[e], str(e)))
    duong_vao = []
    cong = None
    first_chain_done = False
    for ev in order[:int(params["so_su_kien_hien_thi"])]:
        info = fi["su_kien"][ev]
        rows = df_annot.iloc[info["rows"]]
        pc = Counter(rows["phe"].dropna()) if "phe" in rows.columns else Counter()
        item = {"event_id": str(ev), "chu_de": ev_topic.get(ev), "phe": pc.most_common(1)[0][0] if pc else None,
                "do_dai": None, "chuoi_thong_tin": None, "ly_do_khong_co": None}
        if not info["nguon_goc"]:
            item["ly_do_khong_co"] = "khong_co_tac_gia_goc_ro_rang"
        else:
            path = _bfs_to_root(rows, u, info["nguon_goc"])
            if path is None:
                item["ly_do_khong_co"] = "khong_toi_duoc_tac_gia_goc"
            else:
                chain = list(reversed(path))
                item["do_dai"] = len(chain) - 1
                item["chuoi_thong_tin"] = [node_info(v, "tac_gia_goc" if i == 0 else
                                                     ("nguoi_dung" if i == len(chain) - 1 else "trung_gian"))
                                           for i, v in enumerate(chain)]
                if not first_chain_done:
                    first_chain_done = True
                    if la_buong_u and partition.get(chain[0]) != cu:
                        for i, v in enumerate(chain):
                            if partition.get(v) == cu:
                                cong = {"nut_ngoai": _code(code_map, chain[i - 1]), "nut_trong": _code(code_map, v),
                                        "community_id_ngoai": partition.get(chain[i - 1])}
                                break
        duong_vao.append(item)

    vong = []
    if cu is not None:
        members = [v for v, c in partition.items() if c == cu]
        h = g.subgraph(members)
        max_found = max(1, int(params["gioi_han_chu_trinh"]) // 20)
        cyc = cycles_through(u, h, int(params["do_dai_chu_trinh_max"]), max_found)
        check = len(members) <= int(params["kich_thuoc_toi_da_P5c"])
        flags = ph.nontrivial_cycles(h, cyc, params["bien_the_homology"]) if (check and cyc) else [None] * len(cyc)
        items = []
        for c, f in zip(cyc, flags):
            if check and f is False:
                continue
            k = len(c)
            edges = [(c[i], c[(i + 1) % k]) for i in range(k)]
            lap = min(h[a][b].get("weight", 1) for a, b in edges)
            ev = Counter()
            for a, b in edges:
                for e in h[a][b].get("events") or []:
                    ev[e] += 1
            nut = list(c) + [c[0]]
            items.append({"nut": nut, "hien_thi": [_code(code_map, v) for v in nut],
                          "chuoi_thong_tin": [_code(code_map, v) for v in reversed(nut)],
                          "chuoi_thong_tin_node": list(reversed(nut)),
                          "so_lan_lap": int(lap), "su_kien": [str(e) for e, _ in ev.most_common(3)],
                          "chua_kiem_lap": (not check) or f is None})
        items.sort(key=lambda x: (-x["so_lan_lap"], len(x["nut"])))
        vong = items[:int(params["toi_da_vong_qua_u"])]

    moc, ly_do = None, None
    tsec, real = real_time(sub_u) if len(sub_u) else (None, False)
    if not real:
        ly_do = "khong_co_thoi_gian_that"
    elif len(sub_u) < int(params["toi_thieu_tuong_tac_moc_thoi_gian"]):
        ly_do = "it_tuong_tac"
    else:
        moc = _timeline(sub_u.assign(_t=tsec.values), u, cu, la_buong_u, partition, rec.get("phe_chu"), params)
    return {"duong_vao": duong_vao, "cong": cong, "vong_qua_u": vong,
            "moc_thoi_gian": moc, "ly_do_khong_co_moc": ly_do}


def _timeline(rows, u, cu, la_buong_u, partition, phe_chu, params):
    rows = rows[rows["_t"].notna()].sort_values("_t", kind="stable")
    w = int(params["cua_so_truot"])
    thr = float(params["nguong_co_lap_thoi_gian"])
    need = int(params["so_cua_so_lien_tiep"])
    t = rows["_t"].tolist()
    inner = [partition.get(x) == cu for x in rows["target"]]
    same = [(p == phe_chu) if phe_chu is not None else False
            for p in (rows["phe"] if "phe" in rows.columns else [None] * len(rows))]
    duong = []
    for i in range(0, max(0, len(t) - w + 1)):
        duong.append([float(t[i + w - 1]), round(sum(inner[i:i + w]) / w, 4), round(sum(same[i:i + w]) / w, 4)])
    moc = None
    run = 0
    for i, (_, a, b) in enumerate(duong):
        run = run + 1 if (a >= thr and b >= thr) else 0
        if run >= need:
            moc = duong[i - need + 1][0]
            break
    first = None
    if la_buong_u:
        for ti, x in zip(t, rows["target"]):
            if partition.get(x) == cu:
                first = float(ti)
                break
    return {"co_thoi_gian_that": True, "lan_dau_voi_thanh_vien_buong": first, "moc_co_lap": moc, "duong": duong}
