"""
sim_patcher.py
==============
Thang vá để dữ liệu mô phỏng phát sinh buồng âm vang.

Chỉ thêm dòng mới (đánh dấu ở `loai_dong`, `ma_thao_tac`), không sửa hay xoá dòng gốc, không nối hai nguồn khác nhau.

    B1 thêm dữ liệu thật phù hợp (muon)
    B2 khép vòng
    B3 tăng gắn kết nội bộ
    B4 đồng nhất nội dung (va)
    B5 cấy buồng tổng hợp (tong_hop)

Sau mỗi thao tác kiểm tra lại cộng đồng ứng viên, sau mỗi bậc chạy lại toàn bộ phân tích vì ngưỡng phân vị thay đổi.
Cùng seed cho cùng kết quả.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict

import pandas as pd

from . import echo_detector as ed
from . import path_homology as ph

BAC = ["B1", "B2", "B3", "B4", "B5"]
TEN_BAC = {"B0": "Không vá", "B1": "Thêm dữ liệu thật phù hợp", "B2": "Khép vòng", "B3": "Tăng gắn kết nội bộ",
           "B4": "Đồng nhất nội dung", "B5": "Cấy buồng tổng hợp"}
BAC_TOI_DA = {"khong_va": "B0", "chi_them_du_lieu_that": "B1", "va_canh": "B4", "cho_phep_tong_hop": "B5"}
NHAM = {"B1": ["mat_do", "ket_noi_ngoai", "scc", "beta_1", "tin_gia"], "B2": ["scc", "beta_1"],
        "B3": ["mat_do", "ket_noi_ngoai", "ca_nhan"], "B4": ["tin_gia"], "B5": ["mat_do", "ket_noi_ngoai", "scc", "beta_1", "tin_gia"]}
MAX_VONG = 5
MAX_THU_B2 = 150
PHU_VONG = 0.7


def allowed_tiers(che_do: str) -> list[str]:
    last = BAC_TOI_DA.get(che_do, "B4")
    return [] if last == "B0" else BAC[:BAC.index(last) + 1]


def count_chambers(out: dict) -> int:
    return sum(1 for c in out["classification"].values() if c.get("la_echo_chamber"))


def _node_source(df) -> dict:
    keys = defaultdict(Counter)
    for col in ("source", "target"):
        for nd, k in zip(df[col].tolist(), df["nguon_key"].tolist()):
            keys[nd][k] += 1
    return {nd: c.most_common(1)[0][0] for nd, c in keys.items()}


def track(out: dict, df, params: dict, focus: list) -> list:
    """Giữ ứng viên của bậc trước (nhận lại theo độ trùng thành viên vì Louvain có thể đổi id), thiếu thì bổ sung."""
    lo, hi = int(params.get("kich_thuoc_ung_vien_min", 8)), int(params.get("kich_thuoc_ung_vien_max", 200))
    by = defaultdict(list)
    for n, c in out["partition"].items():
        by[c].append(n)
    src = _node_source(df)
    chosen, seen = [], set()
    for old in focus:
        best, score = None, 0.0
        for cid, mem in by.items():
            inter = len(old & set(mem))
            if not inter:
                continue
            j = inter / len(old | set(mem))
            if j > score:
                best, score = cid, j
        comm = out["classification"].get(best)
        if best is None or score < 0.5 or comm is None or comm.get("la_echo_chamber") or best in seen:
            continue
        mem = sorted(by[best], key=str)
        if not (lo <= len(mem) <= hi):
            continue
        k = Counter(src.get(n) for n in mem).most_common(1)[0][0]
        chosen.append((best, k, mem))
        seen.add(best)
    for c in candidates(out, df, params):
        if len(chosen) >= int(params.get("so_ung_vien", 3)):
            break
        if c[0] not in seen:
            chosen.append(c)
            seen.add(c[0])
    return chosen


def candidates(out: dict, df, params: dict) -> list:
    """Cộng đồng ứng viên: kích thước trong khoảng, ≥ 90% thành viên cùng một nguồn, chưa là buồng.
    Thứ tự: đạt nhiều điều kiện nhất → β₁ cao → tỉ lệ tin giả cao → kích thước gần 30."""
    lo, hi = int(params.get("kich_thuoc_ung_vien_min", 8)), int(params.get("kich_thuoc_ung_vien_max", 200))
    src = _node_source(df)
    by = defaultdict(list)
    for n, c in out["partition"].items():
        by[c].append(n)
    rows = []
    for cid, comm in out["classification"].items():
        mem = by.get(cid, [])
        if comm.get("la_echo_chamber") or not (lo <= len(mem) <= hi):
            continue
        k, top = Counter(src.get(n) for n in mem).most_common(1)[0]
        if k is None or str(k) == "synthetic" or top / len(mem) < 0.9:
            continue
        rows.append((cid, k, comm))
    rows.sort(key=lambda r: (-r[2].get("so_dieu_kien_dat", 0), -r[2].get("betti_1", 0),
                             -r[2].get("fake_ratio", 0.0), abs(len(by[r[0]]) - 30), str(r[0])))
    return [(cid, k, sorted(by[cid], key=str)) for cid, k, _ in rows[:int(params.get("so_ung_vien", 3))]]


class _Ctx:
    """Trạng thái dùng chung khi vá một ứng viên: đồ thị (theo hướng đã chuẩn hoá), sự kiện của từng người."""

    def __init__(self, out: dict, df):
        self.out = out
        self.flip = bool((out.get("huong_canh") or {}).get("da_dao"))
        self.g = out["graph"].copy()
        self.events = defaultdict(set)
        self.ev_label = {}
        self.stance = {}
        for u, v, ev, lab in zip(df["source"], df["target"], df["event_id"].astype(str), df["label"]):
            self.events[u].add(ev)
            self.events[v].add(ev)
            self.ev_label.setdefault(ev, Counter())[lab] += 1
        for col in ("source_stance", "target_stance"):
            if col in df.columns:
                nodes = df["source"] if col == "source_stance" else df["target"]
                for nd, s in zip(nodes, df[col]):
                    if isinstance(s, str) and s:
                        self.stance.setdefault(nd, s)
        self.src = _node_source(df)

    def shared_events(self, a, b) -> set:
        return self.events.get(a, set()) & self.events.get(b, set())

    def majority_label(self, evs) -> str:
        c = Counter()
        for e in evs:
            c.update(self.ev_label.get(e, {}))
        return c.most_common(1)[0][0] if c else "real"


def _row(ctx: _Ctx, u, v, relation, label, ma, k, nguon_key, su_kien_muon=None, content=None) -> dict:
    """Dòng vá cho cạnh u→v của đồ thị (đã chuẩn hoá hướng) — đảo lại nếu dataset gốc bị đảo."""
    s, t = (v, u) if ctx.flip else (u, v)
    return {"source": s, "target": t, "relation": relation, "event_id": f"va:{ma}:{k}", "label": label,
            "content": content, "nguon_dataset": "Vá mô phỏng", "chu_de": None, "nguon_key": nguon_key,
            "nguon_file": None, "id_dong_goc": None, "loai_dong": "va", "ma_thao_tac": ma, "su_kien_muon": su_kien_muon}


def _metrics(ctx: _Ctx, mem: list) -> dict:
    ms = set(mem)
    internal = sum(1 for u, v in ctx.g.subgraph(mem).edges() if u != v)
    external = sum(1 for u in mem for v in ctx.g.successors(u) if v not in ms) + \
        sum(1 for u in mem for v in ctx.g.predecessors(u) if v not in ms)
    return ed._community_metrics(ctx.g, mem, internal_edges=internal, external_edges=external,
                                 bien_the=ctx.out["params_dung"].get("bien_the_homology"))


def _so_dat(m: dict, th: dict) -> tuple[int, dict]:
    c = ed.classify_echo_chambers({0: m}, th)[0]
    return c["so_dieu_kien_dat"], c["chi_tiet_dieu_kien"]


def _budget(ctx: _Ctx, mem: list, ratio: float, da_va: int) -> int:
    """Số cạnh vá còn được thêm để cạnh va ≤ ratio × tổng cạnh nội bộ (cạnh gốc + cạnh vá)."""
    goc = sum(1 for u, v, d in ctx.g.subgraph(mem).edges(data=True) if u != v and "va" not in (d.get("loai") or set()))
    return max(0, int(ratio / (1 - ratio) * goc + 1e-9) - da_va)


def _va_count(ctx: _Ctx, mem: list) -> int:
    return sum(1 for u, v, d in ctx.g.subgraph(mem).edges(data=True) if u != v and "va" in (d.get("loai") or set()))


def _add_edge(ctx: _Ctx, u, v, ma):
    ctx.g.add_edge(u, v, weight=1, events=[f"va:{ma}"], labels=[], loai={"va"}, ma_thao_tac={ma})


def patch_b2(ctx: _Ctx, mem: list, nguon_key, ma: str, cap: int, rnd: random.Random, th: dict) -> list:
    """Khép vòng: với đường a→b→c(→d) sẵn có, thêm d→a (c→a) nếu hai người đã cùng một sự kiện thật và
    chu trình mới không bị lấp (β₁ cộng đồng tăng)."""
    ms = set(mem)
    h = ctx.g.subgraph(mem)
    paths = []
    for a in mem:
        for b in h.successors(a):
            if b == a:
                continue
            for c in h.successors(b):
                if c in (a, b):
                    continue
                for d in h.successors(c):
                    if d not in (a, b, c):
                        paths.append((a, b, c, d))
                paths.append((a, b, c))
    rnd.shuffle(paths)
    on_cycle = _on_cycle(ctx, mem)
    paths.sort(key=lambda p: (-sum(1 for x in p if x not in on_cycle), -len(p)))
    rows, k, tried = [], 0, 0
    beta = _metrics(ctx, mem)["betti_1"]
    for p in paths:
        if len(rows) >= cap or tried >= MAX_THU_B2:
            break
        x, a = p[-1], p[0]
        if ctx.g.has_edge(x, a) or ctx.src.get(x) != nguon_key or ctx.src.get(a) != nguon_key or x not in ms:
            continue
        shared = ctx.shared_events(x, a)
        if not shared:
            continue
        tried += 1
        _add_edge(ctx, x, a, ma)
        new_beta = ph.compute_path_homology(ctx.g.subgraph(mem), max_two_paths=300_000,
                                            bien_the=ctx.out["params_dung"].get("bien_the_homology"))["betti_1"]
        if new_beta <= beta:
            ctx.g.remove_edge(x, a)
            continue
        beta = new_beta
        k += 1
        rows.append(_row(ctx, x, a, "reply", ctx.majority_label(shared), ma, k, nguon_key))
        on_cycle = _on_cycle(ctx, mem)
        if (beta > th.get("gamma", 0) and len(on_cycle) >= PHU_VONG * len(mem)
                and len(on_cycle) / len(mem) > th.get("gamma_scc", 0)):
            break
    return rows


def _on_cycle(ctx: _Ctx, mem: list) -> set:
    import networkx as nx
    h = ctx.g.subgraph(mem)
    return {x for c in nx.strongly_connected_components(h) if len(c) >= 3 for x in c}


def patch_b3(ctx: _Ctx, mem: list, nguon_key, ma: str, cap: int, rnd: random.Random, th: dict) -> list:
    """Tăng gắn kết: nối hai thành viên đã cùng một sự kiện thật (hoặc cùng lập trường).
    Ưu tiên thành viên còn ít tương tác trong nhóm (để đủ dữ liệu đánh giá cấp cá nhân — điều kiện 6),
    dừng khi mật độ > α × 1,05 và ≥ 80% thành viên có đủ tương tác nội nhóm."""
    target = float(th.get("alpha", 0)) * 1.05
    need = int(ctx.out["params_dung"].get("toi_thieu_tuong_tac", 2)) + 1
    ms = set(mem)
    n = len(mem)
    same_src = [x for x in mem if ctx.src.get(x) == nguon_key]

    def outdeg(u):
        return sum(1 for v in ctx.g.successors(u) if v in ms and v != u)

    def done():
        ok = sum(1 for x in same_src if outdeg(x) >= need)
        return _metrics_density(ctx, mem, n) > target and ok >= 0.8 * max(1, len(same_src))

    partners = {}
    for a in same_src:
        lst = []
        for b in same_src:
            if b == a:
                continue
            shared = ctx.shared_events(a, b)
            if shared or (ctx.stance.get(a) is not None and ctx.stance.get(a) == ctx.stance.get(b)):
                lst.append((b, shared))
        rnd.shuffle(lst)
        partners[a] = lst
    rows, k = [], 0
    order = sorted(same_src, key=lambda x: (outdeg(x), str(x)))
    for _round in range(need + 2):
        progressed = False
        for a in order:
            if len(rows) >= cap or done():
                return rows
            if outdeg(a) >= need and _round == 0:
                continue
            for b, shared in partners.get(a, []):
                if not ctx.g.has_edge(a, b):
                    _add_edge(ctx, a, b, ma)
                    k += 1
                    rows.append(_row(ctx, a, b, "reply", ctx.majority_label(shared) if shared else "real", ma, k, nguon_key))
                    progressed = True
                    break
        if not progressed:
            break
    return rows


def _metrics_density(ctx, mem, n):
    m = sum(1 for u, v in ctx.g.subgraph(mem).edges() if u != v)
    return m / (n * (n - 1)) if n > 1 else 0.0


def patch_b4(ctx: _Ctx, mem: list, nguon_key, ma: str, cap: int, rnd: random.Random, th: dict, df) -> list:
    """Đồng nhất nội dung: thêm lượt tái phát tán sự kiện thật mang nhãn fake của chính nguồn đó giữa thành viên."""
    if th.get("tieu_chi_5") == "dong_nhat_quan_diem":
        return []
    fake = df[(df["nguon_key"] == nguon_key) & (df["label"] == "fake") & (df["loai_dong"].fillna("goc") != "va")]
    if fake.empty:
        return []
    ev_list = sorted(fake["event_id"].astype(str).unique())
    content = dict(zip(fake["event_id"].astype(str), fake["content"])) if "content" in fake.columns else {}
    target = float(th.get("delta", 0))
    rows, k = [], 0
    order = [(a, b) for a in mem for b in mem if a != b and ctx.src.get(a) == nguon_key == ctx.src.get(b)]
    rnd.shuffle(order)
    for a, b in order:
        if len(rows) >= cap:
            break
        if k and _fake_mean(ctx, mem) > target:
            break
        ev = ev_list[k % len(ev_list)]
        k += 1
        if not ctx.g.has_edge(a, b):
            ctx.g.add_edge(a, b, weight=0, events=[], labels=[])
        d = ctx.g[a][b]
        d.setdefault("labels", []).append("fake")
        d.setdefault("events", []).append(f"va:{ma}:{k}")
        d.setdefault("loai", set()).add("va")
        d.setdefault("ma_thao_tac", set()).add(ma)
        _refresh_fake(ctx, (a, b))
        c = content.get(ev)
        rows.append(_row(ctx, a, b, "retweet", "fake", ma, k, nguon_key, su_kien_muon=ev,
                         content=c if isinstance(c, str) else None))
    return rows


def _fake_mean(ctx: _Ctx, mem: list) -> float:
    """Tỉ lệ tin giả của cộng đồng = trung bình fake_exposure_ratio thành viên (như echo_detector)."""
    vals = [ctx.g.nodes[n].get("fake_exposure_ratio", 0.0) for n in mem]
    return sum(vals) / len(vals) if vals else 0.0


def _refresh_fake(ctx: _Ctx, nodes):
    """Cập nhật fake_exposure_ratio của các nút vừa có cạnh mới (cùng công thức graph_builder)."""
    for nd in nodes:
        labs = [l for _, _, d in ctx.g.in_edges(nd, data=True) for l in d.get("labels") or []] + \
               [l for _, _, d in ctx.g.out_edges(nd, data=True) for l in d.get("labels") or []]
        if labs:
            ctx.g.nodes[nd]["fake_exposure_ratio"] = sum(1 for l in labs if l == "fake") / len(labs)


def run_patch_ladder(df, params: dict, seed: int, run_pipeline, on_detail=None, borrow_fn=None, synth_fn=None):
    """-> (df_cuoi, cac_buoc, canh_bao, bien_dong_nguong, nguon_tu_them, out_cuoi).

    run_pipeline(df) -> kết quả compute_pipeline; borrow_fn(df, out) -> (df_them, mo_ta) | None cho B1;
    synth_fn(so_buong, seed) -> DataFrame tong_hop cho B5."""
    target = int(params.get("muc_tieu_buong", 1))
    tiers = allowed_tiers(params.get("che_do_va", "va_canh"))
    ratio = float(params.get("ty_le_va_toi_da", 0.2))
    rnd = random.Random(seed)
    cac_buoc, canh_bao, bien_dong, them = [], [], [], []
    out = run_pipeline(df)
    vong = 1
    if target <= 0 or not tiers or count_chambers(out) >= target:
        return df, cac_buoc, canh_bao, bien_dong, them, out
    counter = Counter()
    va_by_cid = Counter()
    focus: list = []
    for bac in tiers:
        if count_chambers(out) >= target or vong >= MAX_VONG:
            break
        truoc_buong = {c for c, v in out["classification"].items() if v.get("la_echo_chamber")}
        new_rows = []
        if bac == "B1":
            if borrow_fn is None:
                continue
            got = borrow_fn(df, out)
            if not got:
                canh_bao.append("B1: không tìm được nguồn có sẵn trên máy có cộng đồng đạt ≥ 4/5 điều kiện.")
                continue
            df_add, mo_ta = got
            counter[bac] += 1
            ma = f"B1-{counter[bac]:03d}"
            new_rows = df_add.assign(loai_dong="muon")
            them.append(mo_ta)
            cac_buoc.append({"ma": ma, "bac": bac, "ten": TEN_BAC[bac], "cong_dong": None, "so_canh_them": 0,
                             "so_dong_them": int(len(df_add)), "dieu_kien_nham": NHAM[bac], "nguon": mo_ta})
            if on_detail:
                on_detail(f"B1 · thêm {len(df_add)} dòng từ {mo_ta.get('nguon_key')}")
        elif bac == "B5":
            missing = max(1, target - count_chambers(out))
            counter[bac] += 1
            ma = f"B5-{counter[bac]:03d}"
            best, best_n, tried = None, -1, 0
            k = 0
            while synth_fn is not None:
                rows_k = synth_fn(missing, seed, k)
                if rows_k is None:
                    break
                tried += 1
                if on_detail:
                    on_detail(f"B5 · cấy {missing} buồng tổng hợp (cấu hình {k + 1})")
                n_k = count_chambers(run_pipeline(pd.concat([df, rows_k], ignore_index=True)))
                if n_k > best_n:
                    best, best_n = rows_k, n_k
                if n_k >= target:
                    break
                k += 1
            new_rows = best if best is not None else pd.DataFrame()
            cac_buoc.append({"ma": ma, "bac": bac, "ten": TEN_BAC[bac], "cong_dong": None,
                             "so_canh_them": int(len(new_rows)), "dieu_kien_nham": NHAM[bac], "so_buong_cay": missing,
                             "so_cau_hinh_da_thu": tried})
        else:
            ctx = _Ctx(out, df)
            th = out["thresholds"]
            parts = []
            cands = track(out, df, params, focus)
            focus = [set(m) for _, _, m in cands]
            for cid, nguon_key, mem in cands:
                counter[bac] += 1
                ma = f"{bac}-{counter[bac]:03d}"
                m0 = _metrics(ctx, mem)
                truoc = {"beta_1": m0["betti_1"], "so_dieu_kien_dat": _so_dat(m0, th)[0],
                         "mat_do": m0["internal_density"], "tin_gia": m0["fake_ratio"]}
                cap = _budget(ctx, mem, ratio, _va_count(ctx, mem))
                if cap <= 0:
                    canh_bao.append(f"{ma}: cộng đồng #{cid} đã chạm giới hạn vá {round(ratio * 100)}%.")
                    continue
                if bac == "B2":
                    rows = patch_b2(ctx, mem, nguon_key, ma, cap, rnd, th)
                elif bac == "B3":
                    rows = patch_b3(ctx, mem, nguon_key, ma, cap, rnd, th)
                else:
                    rows = patch_b4(ctx, mem, nguon_key, ma, cap, rnd, th, df)
                if not rows:
                    continue
                m1 = _metrics(ctx, mem)
                sau = {"beta_1": m1["betti_1"], "so_dieu_kien_dat": _so_dat(m1, th)[0],
                       "mat_do": m1["internal_density"], "tin_gia": m1["fake_ratio"]}
                va_by_cid[cid] += len(rows)
                parts.extend(rows)
                cac_buoc.append({"ma": ma, "bac": bac, "ten": TEN_BAC[bac], "cong_dong": cid, "nguon_key": nguon_key,
                                 "so_canh_them": len(rows), "dieu_kien_nham": NHAM[bac], "truoc": truoc, "sau": sau})
                if on_detail:
                    on_detail(f"{bac} · cộng đồng #{cid} · +{len(rows)} cạnh")
            new_rows = pd.DataFrame(parts)
        if new_rows is None or len(new_rows) == 0:
            continue
        df = pd.concat([df, new_rows], ignore_index=True)
        out = run_pipeline(df)
        vong += 1
        sau_buong = {c for c, v in out["classification"].items() if v.get("la_echo_chamber")}
        mat = sorted(truoc_buong - sau_buong, key=str)
        if mat:
            bien_dong.append({"sau_bac": bac, "buong_mat": mat,
                              "ly_do": "Ngưỡng phân vị đổi sau khi chạy lại toàn bộ quy trình phân tích."})
    if count_chambers(out) < target:
        canh_bao.append(f"Chưa đạt mục tiêu {target} buồng (có {count_chambers(out)}); đã thử "
                        + ", ".join(["B0"] + sorted({b["bac"] for b in cac_buoc}, key=BAC.index)) + ".")
    return df, cac_buoc, canh_bao, bien_dong, them, out
