"""
partitioner.py
==============
Các cách chia cộng đồng tuỳ chọn cho dữ liệu lớn. Mặc định của hệ thống là Louvain gốc (baseline_methods.run_louvain).

- "nhanh"  : Louvain của igraph, nhanh hơn nhiều nhưng cách chia có thể khác nhẹ. Thiếu igraph thì dùng bản gốc.
- "chu_de" : chia nhanh cả mạng làm nền, quét từng chủ đề và cả mạng để tìm nhóm nghi ngờ, gộp nhóm trùng người rồi tách
             chúng khỏi nền. Điều kiện buồng được chấm một lần trên toàn bộ dữ liệu.
- chia_nho : tìm nhóm nghi ngờ trong các cộng đồng quá lớn, không cần chủ đề. Louvain có thể gộp mất nhóm nhỏ mà dày khi
             đồ thị lớn (giới hạn độ phân giải của modularity).

Lưu ý: chỉ tách nhóm nghi ngờ, không chia vụn cả mạng. Ngưỡng tính theo phân vị trên các cộng đồng, thêm nhiều mảnh vụn sẽ
đẩy ngưỡng lên và làm trượt buồng thật.

Đồ thị ở đây là vô hướng có trọng số.
"""

from __future__ import annotations

import random
import time

import networkx as nx
import numpy as np
import pandas as pd

try:
    import igraph as ig
except ImportError:
    ig = None

CO_TOI_DA = 200
CO_XET = 40
GIAY_DUNG_GOC = 40
PHAN_TOI_DA = 0.8
MOD_TOI_THIEU = 0.30
TRUNG_TOI_THIEU = 0.5
CO_UNG_VIEN_MIN = 8
VONG_TOI_THIEU = 0.5
KHEP_TOI_THIEU = 0.7
KHONG_RO = "Chưa rõ chủ đề"
CACH_CHIA = {"goc": "Louvain gốc", "nhanh": "Louvain nhanh (igraph)", "chu_de": "Theo chủ đề rồi gộp"}


def co_igraph() -> bool:
    return ig is not None


def chuan_hoa_tuy_chon(chia) -> dict:
    """Tuỳ chọn người dùng gửi lên → {'kieu', 'chia_nho'} hợp lệ; sai/thiếu → bản gốc."""
    chia = chia if isinstance(chia, dict) else {}
    kieu = chia.get("kieu") if chia.get("kieu") in CACH_CHIA else "goc"
    return {"kieu": kieu, "chia_nho": bool(chia.get("chia_nho")) or kieu == "chu_de"}


def _gop_canh(s: np.ndarray, t: np.ndarray, w: np.ndarray, n: int):
    """Cạnh có hướng → cạnh vô hướng không trùng, cộng trọng số."""
    k = s != t
    a, b = np.minimum(s[k], t[k]), np.maximum(s[k], t[k])
    e, inv = np.unique(a.astype(np.int64) * n + b, return_inverse=True)
    return e // n, e % n, np.bincount(inv, weights=w[k], minlength=len(e))


def giay_louvain_goc(so_lien_ket: int, so_nguoi_loi: int) -> float:
    """Thời gian Louvain gốc trên máy chuẩn (hệ số: xem pre_check.py)."""
    return 0.06 * so_lien_ket / 1000 + 150 * (so_nguoi_loi / 115_000) ** 1.5


def _nguoi_loi(a, b, n: int) -> int:
    """Số người còn ≥ 2 liên kết sau khi bỏ dần người chỉ có 1 liên kết."""
    while len(a):
        bac = np.bincount(np.r_[a, b], minlength=n)
        k = (bac[a] > 1) & (bac[b] > 1)
        if k.all():
            break
        a, b = a[k], b[k]
    return int(len(np.unique(np.r_[a, b])))


def _louvain(a, b, w, n: int, seed: int):
    """(nhãn cộng đồng cho 0..n-1, modularity) trên cạnh vô hướng không trùng."""
    if len(a) == 0:
        return np.arange(n), 0.0
    if ig is not None:
        rng = random.Random(seed)
        ig.set_random_number_generator(rng)
        g = ig.Graph(n=n, edges=np.column_stack([a, b]).tolist())
        g.es["w"] = w.tolist()
        c = g.community_multilevel(weights="w")
        return np.asarray(c.membership), float(g.modularity(c.membership, weights="w"))
    from . import baseline_methods as bm
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_weighted_edges_from(zip(a.tolist(), b.tolist(), w.tolist()))
    p = bm._louvain_once(g, 1.0, seed)
    nhom: dict = {}
    for v, c in p.items():
        nhom.setdefault(c, set()).add(v)
    lab = np.zeros(n, dtype=int)
    for v, c in p.items():
        lab[v] = c
    return lab, float(nx.community.modularity(g, list(nhom.values())))


def _chia_nho(lab: np.ndarray, a, b, w, seed: int, toi_da: int = CO_XET) -> np.ndarray:
    """Chia tiếp mọi cộng đồng > toi_da cho tới khi đủ nhỏ hoặc bên trong không còn nhóm rõ."""
    lab = np.unique(lab, return_inverse=True)[1]
    dung = np.zeros(lab.max() + 1, dtype=bool)
    vi_tri = np.empty(len(lab), dtype=np.int64)
    for _ in range(12):
        co = np.bincount(lab)
        can = np.flatnonzero((co > toi_da) & ~dung[:len(co)])
        if not len(can):
            break
        trong = lab[a] == lab[b]
        ea, eb, ew = a[trong], b[trong], w[trong]
        thu_tu_e = np.argsort(lab[ea], kind="stable")
        moc_e = np.concatenate([[0], np.cumsum(np.bincount(lab[ea], minlength=len(co)))])
        thu_tu_v = np.argsort(lab, kind="stable")
        moc_v = np.concatenate([[0], np.cumsum(co)])
        moi = lab.copy()
        ke = len(co)
        dung = np.concatenate([dung, np.zeros(max(0, len(lab)), dtype=bool)])
        for c in can:
            nut = thu_tu_v[moc_v[c]:moc_v[c + 1]]
            e = thu_tu_e[moc_e[c]:moc_e[c + 1]]
            vi_tri[nut] = np.arange(len(nut))
            sub, mod = _louvain(vi_tri[ea[e]], vi_tri[eb[e]], ew[e], len(nut), seed)
            sub = np.unique(sub, return_inverse=True)[1]
            k = sub.max() + 1
            if k < 2 or mod < MOD_TOI_THIEU:
                dung[c] = True
                continue
            moi[nut] = np.where(sub == 0, c, ke + sub - 1)
            ke += k - 1
        lab = moi
    return np.unique(lab, return_inverse=True)[1]


def _nhom_chu_de(chu_de) -> tuple[np.ndarray, list]:
    s = pd.Series(chu_de, dtype=object)
    s = s.where(s.notna(), KHONG_RO)
    code, ten = pd.factorize(s)
    thu_tu = np.argsort(-np.bincount(code), kind="stable")
    hang = np.empty(len(ten), dtype=int)
    hang[thu_tu] = np.arange(len(ten))
    return hang[code], [str(ten[i]) for i in thu_tu]


def _gop_trung(nguoi, cum, n: int, so_cum: int) -> np.ndarray:
    """Nhãn gộp cho từng cụm: cụm ở các chủ đề khác nhau mà chung phần lớn người thì thành một."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    m = coo_matrix((np.ones(len(nguoi)), (cum, nguoi)), shape=(so_cum, n)).tocsr()
    co = np.asarray(m.sum(axis=1)).ravel()
    chung = (m @ m.T).tocoo()
    i, j, x = chung.row, chung.col, chung.data
    k = (i < j) & (x >= TRUNG_TOI_THIEU * np.minimum(co[i], co[j]))
    return connected_components(coo_matrix((np.ones(k.sum()), (i[k], j[k])), shape=(so_cum, so_cum)), directed=False)[1]


def _loc_ung_vien(lab: np.ndarray, s, t, a, b, w) -> np.ndarray:
    """Giữ các nhóm có thể là buồng, còn lại trả -1: cỡ 8–200 người, phần lớn tương tác nằm trong nhóm, và đủ
    người nằm trên vòng khép kín (điều kiện bắt buộc của định nghĩa: thành viên lõi phải ở trên vòng ≥ 3 người)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(lab)
    co_lab = np.where(lab >= 0, lab, lab.max(initial=-1) + 1)
    k = int(co_lab.max()) + 1
    co = np.bincount(co_lab, minlength=k)
    trong = (lab[a] == lab[b]) & (lab[a] >= 0)
    w_trong = np.bincount(lab[a][trong], weights=w[trong], minlength=k)
    w_ngoai = np.bincount(co_lab[a][~trong], weights=w[~trong], minlength=k) + \
        np.bincount(co_lab[b][~trong], weights=w[~trong], minlength=k)
    e = (lab[s] == lab[t]) & (lab[s] >= 0) & (s != t)
    _, scc = connected_components(coo_matrix((np.ones(e.sum()), (s[e], t[e])), shape=(n, n)), connection="strong")
    tren_vong = np.bincount(scc)[scc] >= 3
    vong = np.bincount(co_lab, weights=tren_vong, minlength=k)
    ok = (co >= CO_UNG_VIEN_MIN) & (co <= CO_TOI_DA) & (vong >= VONG_TOI_THIEU * co) & \
        (w_trong >= KHEP_TOI_THIEU * (w_trong + w_ngoai))
    if lab.min(initial=0) < 0:
        ok[co_lab.max()] = False
    return np.where(ok[co_lab], lab, -1)


def chia(df_annot: pd.DataFrame, g: nx.DiGraph, tuy_chon: dict, seed: int = 42, on_detail=None) -> dict:
    """Trả dict cùng dạng run_louvain, thêm 'cach_chia', 'chia_nho', 'theo_chu_de' (bảng từng chủ đề)."""
    t0 = time.time()
    kieu, chia_nho = tuy_chon["kieu"], tuy_chon["chia_nho"]
    nut = list(g.nodes())
    ix = {v: i for i, v in enumerate(nut)}
    n = len(nut)
    s = df_annot["source"].map(ix).to_numpy()
    t = df_annot["target"].map(ix).to_numpy()
    mot = np.ones(len(s))
    a, b, w = _gop_canh(s, t, mot, n)
    if kieu == "goc" or (chia_nho and giay_louvain_goc(len(a), _nguoi_loi(a, b, n)) <= GIAY_DUNG_GOC):
        if on_detail:
            on_detail(0.0, "Chia cộng đồng chung")
        from . import baseline_methods as bm
        p = bm.run_louvain(g, seed=seed)["partition"]
        nen = np.unique(np.array([p[v] for v in nut]), return_inverse=True)[1]
    else:
        if on_detail:
            on_detail(0.0, "Chia cộng đồng chung")
        nen, _ = _louvain(a, b, w, n, seed)
    bang, uv = None, np.full(n, -1)
    if kieu == "chu_de":
        code, ten = _nhom_chu_de(df_annot["chu_de_dong"] if "chu_de_dong" in df_annot.columns else [None] * len(s))
        bang, nguoi, cum, luong, moc = [], [], [], [], 0
        for k, td in enumerate(ten):
            t1 = time.time()
            if on_detail:
                on_detail((k + 1) / (len(ten) + 2), f"Chủ đề {k + 1} / {len(ten)}: {td}")
            r = code == k
            u, inv = np.unique(np.concatenate([s[r], t[r]]), return_inverse=True)
            m = int(r.sum())
            ss, tt = inv[:m], inv[m:]
            ta, tb, tw = _gop_canh(ss, tt, np.ones(m), len(u))
            lb = _chia_nho(_louvain(ta, tb, tw, len(u), seed)[0], ta, tb, tw, seed)
            lb = _loc_ung_vien(lb, ss, tt, ta, tb, tw)
            co = lb >= 0
            so = 0
            if co.any():
                ma = np.unique(lb[co], return_inverse=True)[1]
                so = int(ma.max()) + 1
                nguoi.append(u[co])
                cum.append(ma + moc)
                luong.append(np.bincount(inv, minlength=len(u))[co])
                moc += so
            bang.append({"chu_de": td, "so_dong": m, "so_nguoi": int(len(u)), "so_nhom_nghi_ngo": so,
                         "thoi_gian_giay": round(time.time() - t1, 2)})
        if on_detail:
            on_detail(0.98, "Gộp các chủ đề thành một sơ đồ")
        if moc:
            nguoi, cum, luong = map(np.concatenate, (nguoi, cum, luong))
            d = pd.DataFrame({"n": nguoi, "c": _gop_trung(nguoi, cum, n, moc)[cum], "w": luong})
            d = d.groupby(["n", "c"])["w"].sum().reset_index()
            d = d.sort_values(["n", "w", "c"], ascending=[True, False, True], kind="stable").drop_duplicates("n")
            uv[d["n"].to_numpy()] = d["c"].to_numpy()
            uv = _loc_ung_vien(uv, s, t, a, b, w)
    if chia_nho:
        chung = _loc_ung_vien(_chia_nho(nen, a, b, w, seed), s, t, a, b, w)
        them = np.where(chung >= 0, -1, uv)
        uv = _loc_ung_vien(np.where(chung >= 0, chung, np.where(them >= 0, them + n, -1)), s, t, a, b, w) \
            if (them >= 0).any() else chung
        co = uv >= 0
        if co.any():
            uv[co] = np.unique(uv[co], return_inverse=True)[1]
    tach = uv >= 0
    if tach.any():
        co_nhom = np.bincount(uv[tach])
        cha = np.bincount(uv[tach], weights=np.bincount(nen)[nen[tach]]) / np.maximum(1, co_nhom)
        giu = co_nhom <= PHAN_TOI_DA * cha
        tach &= giu[np.where(tach, uv, 0)]
    lab = np.where(tach, nen.max(initial=0) + 1 + uv, nen)
    so_tach = len(np.unique(uv[tach]))
    lab = np.unique(lab, return_inverse=True)[1]
    tong = w.sum()
    bac = np.bincount(np.r_[a, b], weights=np.r_[w, w], minlength=n)
    mod = float(w[lab[a] == lab[b]].sum() / tong - ((np.bincount(lab, weights=bac) / (2 * tong)) ** 2).sum()) if tong else 0.0
    return {"ten": CACH_CHIA[kieu] + (" + chia nhỏ" if chia_nho and kieu != "chu_de" else ""),
            "partition": dict(zip(nut, lab.tolist())), "so_cong_dong": int(lab.max()) + 1 if n else 0,
            "modularity": round(mod, 4), "thoi_gian_giay": round(time.time() - t0, 4),
            "cach_chia": kieu, "chia_nho": chia_nho, "theo_chu_de": bang,
            "so_nhom_tach": so_tach, "co_igraph": co_igraph()}
