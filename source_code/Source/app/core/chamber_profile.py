"""
chamber_profile.py
==================
Hồ sơ của một buồng: chủ đề và phe chi phối, từ khoá, 3 loại cô lập, cổng vào, người khởi phát và khuếch đại,
vòng tiêu biểu, đường hình thành theo thời gian.

Hướng cạnh: dòng source → target là source tương tác với nội dung của target, thông tin chảy target → source.
Vì vậy "cổng vào" là dòng của thành viên có target ngoài buồng, và các chuỗi hiển thị (`chuoi_thong_tin`) được đảo
lại theo chiều thông tin.

R_in: dòng có cả source và target thuộc buồng. R_tv: dòng có source thuộc buồng.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from . import explain_text as et
from . import path_homology as ph

VI_STOP = ["và", "của", "là", "có", "cho", "một", "những", "các", "được", "này", "đó", "khi", "với", "không",
           "trong", "để", "đã", "sẽ", "rất", "cũng", "như", "từ", "ra", "vào", "lên", "nhưng", "thì", "mà", "bị",
           "ở", "nên", "vì", "nếu", "còn", "hơn", "đang", "rồi", "lại", "đi", "tôi", "bạn", "họ", "chúng", "http",
           "https", "rt", "co", "amp"]


def _stopwords():
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    return sorted(set(ENGLISH_STOP_WORDS) | set(VI_STOP))


def real_time(df: pd.DataFrame):
    """(chuỗi số giây hoặc None, có_thời_gian_thật). Số thứ tự → (giá trị, False)."""
    if df is None or "timestamp" not in df.columns or not len(df):
        return None, False
    raw = df["timestamp"]
    num = pd.to_numeric(raw, errors="coerce")
    if num.notna().mean() >= 0.5:
        v = num.dropna()
        if len(v) and ((v.between(1e9, 4e9)).mean() >= 0.9):
            return num.astype(float), True
        if len(v) and ((v.between(1e12, 4e12)).mean() >= 0.9):
            return num.astype(float) / 1000.0, True
        return num.astype(float), False
    try:
        dt = pd.to_datetime(raw, errors="coerce", utc=True, format="mixed")
    except (TypeError, ValueError):
        return None, False
    if dt.notna().mean() >= 0.5:
        secs = (dt - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
        return secs, True
    return None, False


def _code(code_map, v):
    return (code_map or {}).get(v, str(v))


def build_community_topics(df_annot: pd.DataFrame, partition: dict, params: dict) -> dict:
    """{cid: {chu_de_chinh, phe_chu, loai_phe, ty_le_phe_chu}} cho mọi cộng đồng (theo dòng của thành viên)."""
    if df_annot is None or not len(df_annot):
        return {}
    d = df_annot[["source", "chu_de_dong", "loai_phe", "phe"]].copy()
    d["cid_nguon"] = d["source"].map(partition)
    d = d[d["cid_nguon"].notna()]
    out: dict = {}
    tc = d[d["chu_de_dong"].notna()].groupby(["cid_nguon", "chu_de_dong"], sort=False).size()
    for (cid, t), n in tc.items():
        cur = out.setdefault(cid, {"chu_de_chinh": None, "_n": 0})
        if n > cur["_n"] or (n == cur["_n"] and str(t) < str(cur["chu_de_chinh"])):
            cur["chu_de_chinh"], cur["_n"] = t, int(n)
    pc = d[d["phe"].notna()].groupby(["cid_nguon", "loai_phe", "phe"], sort=False).size()
    by_cid: dict = defaultdict(lambda: defaultdict(dict))
    for (cid, lp, phe), n in pc.items():
        by_cid[cid][lp][phe] = int(n)
    for cid, loai in by_cid.items():
        tot = {lp: sum(v.values()) for lp, v in loai.items()}
        best_n = max(tot.values())
        lp = "label" if tot.get("label") == best_n else sorted(k for k, v in tot.items() if v == best_n)[0]
        phe, n = max(sorted(loai[lp].items(), key=lambda kv: str(kv[0])), key=lambda kv: kv[1])
        cur = out.setdefault(cid, {"chu_de_chinh": None, "_n": 0})
        cur.update(phe_chu=phe, loai_phe=lp, ty_le_phe_chu=round(n / tot[lp], 4))
    res = {}
    for cid, v in out.items():
        res[int(cid) if isinstance(cid, (float, np.floating)) and float(cid).is_integer() else cid] = {
            "chu_de_chinh": v.get("chu_de_chinh"), "phe_chu": v.get("phe_chu"),
            "loai_phe": v.get("loai_phe"), "ty_le_phe_chu": v.get("ty_le_phe_chu")}
    return res


def _keywords(r_in: pd.DataFrame, bg: pd.DataFrame, k: int, seed: int) -> list:
    if k <= 0 or "content" not in r_in.columns:
        return []
    inside = r_in["content"].dropna().astype(str)
    inside = inside[inside.str.strip() != ""]
    if len(inside) < 50:
        return []
    inside = inside.sample(n=min(2000, len(inside)), random_state=seed)
    out = bg["content"].dropna().astype(str) if "content" in bg.columns else pd.Series([], dtype=str)
    out = out[out.str.strip() != ""]
    if len(out):
        out = out.sample(n=min(5000, len(out)), random_state=seed)
    from sklearn.feature_extraction.text import TfidfVectorizer
    try:
        tv = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=20000, stop_words=_stopwords())
        X = tv.fit_transform(list(inside) + list(out))
    except ValueError:
        return []
    n_in = len(inside)
    m_in = np.asarray(X[:n_in].mean(axis=0)).ravel()
    m_out = np.asarray(X[n_in:].mean(axis=0)).ravel() if X.shape[0] > n_in else np.zeros_like(m_in)
    score = m_in - m_out
    vocab = tv.get_feature_names_out()
    res = []
    for i in np.argsort(-score):
        w = vocab[i]
        if score[i] <= 0:
            break
        toks = w.split()
        if all(t.isdigit() or len(t) <= 1 for t in toks):
            continue
        res.append(w)
        if len(res) >= k:
            break
    return res


SO_BUONG_TACH_VAN_DE = 20


def _gon(t: str, n: int = 240) -> str:
    t = " ".join(str(t).split())
    return t if len(t) <= n else t[:n - 1].rstrip() + "…"


def _cum_uu_tien(score: np.ndarray, vocab, top: int = 80, it_tu: int = 1) -> list:
    """Chỉ số các cụm từ điểm cao nhất, ưu tiên cụm dài: bỏ cụm ngắn khi có cụm dài chứa nó với điểm ≥ một nửa.
    it_tu: số từ tối thiểu của một cụm (tiếng Việt dùng 2 vì một âm tiết đứng riêng thường không thành nghĩa)."""
    cand = [i for i in np.argsort(-score) if score[i] > 0 and len(vocab[i].split()) >= it_tu
            and not all(t.isdigit() or len(t) <= 1 for t in vocab[i].split())][:top]
    giu = []
    for i in cand:
        toks = vocab[i].split()
        dai = [j for j in cand if len(vocab[j].split()) > len(toks) and f" {vocab[i]} " in f" {vocab[j]} "
               and score[j] >= 0.5 * score[i]]
        if not dai:
            giu.append(i)
    return giu


def _ten_van_de(score: np.ndarray, vocab, k: int = 2, dau: list | None = None, it_tu: int = 1,
                phu: np.ndarray | None = None) -> str:
    """Ghép tối đa k cụm từ điểm cao nhất (cụm `dau` đứng trước), bỏ cụm trùng từ với cụm đã chọn.
    phu: tỉ lệ bài của nhóm có chứa từng cụm; cụm thêm vào tên phải có mặt trong ≥ 30% bài (tránh cụm hiếm, lạc)."""
    chon = list(dau or [])
    for i in _cum_uu_tien(score, vocab, it_tu=it_tu):
        if len(chon) >= k:
            break
        if phu is not None and phu[i] < 0.3:
            continue
        w = vocab[i]
        if any(set(w.split()) & set(c.split()) for c in chon):
            continue
        chon.append(w)
    return " – ".join(chon)


def tach_van_de(r_in: pd.DataFrame, bg: pd.DataFrame, seed: int = 42, toi_da: int = 4) -> list:
    """Tách 1–4 vấn đề cụ thể mà buồng đang bàn, từ nội dung bài (chạy trên máy, không gọi AI ngoài).

    Bài giống hệt nhau (vd nhiều người cùng đăng lại một bài) gộp làm một, trọng số = số lần xuất hiện.
    Điểm cụm từ (1–3 từ) = TF-IDF trung bình trong buồng − ngoài buồng. Lần lượt lấy cụm điểm cao nhất làm gốc
    một vấn đề nếu nó có mặt trong ≥ 5% bài của buồng và phần lớn số bài đó chưa thuộc vấn đề trước; vấn đề gồm các
    bài chứa cụm gốc. Tên = cụm gốc + cụm đặc trưng nhất của nhóm so với ngoài buồng và các bài còn lại.
    Bài tiêu biểu: gần tâm nhóm nhất (cosine). Trả [] khi không đủ nội dung."""
    if "content" not in r_in.columns:
        return []
    s = r_in["content"].dropna().astype(str).str.strip()
    s = s[s != ""]
    if len(s) < 30:
        return []
    vc = s.value_counts()
    if len(vc) < 6:
        return []
    vc = vc.iloc[:3000]
    if float(vc.index.to_series().str.split().str.len().median()) < 3:
        return []
    texts, w = list(vc.index), vc.to_numpy(dtype=float)
    it_tu = 2 if vc.index.to_series().str.contains("[ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]",
                                                   case=False).mean() > 0.3 else 1
    out = bg["content"].dropna().astype(str).str.strip() if "content" in bg.columns else pd.Series([], dtype=str)
    out = out[out != ""].drop_duplicates()
    if len(out):
        out = out.sample(n=min(5000, len(out)), random_state=seed)
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize
    try:
        tu_dung = sorted(set(VI_STOP)) if it_tu == 2 else _stopwords()
        tv = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=30000, stop_words=tu_dung, sublinear_tf=True)
        X = tv.fit_transform(texts + list(out)).tocsr()
    except ValueError:
        return []
    n = len(texts)
    Xin, Xout = X[:n], X[n:]
    vocab = tv.get_feature_names_out()
    tong = float(w.sum())
    tb = lambda idx: np.asarray(Xin[idx].multiply(w[idx][:, None]).sum(axis=0)).ravel() / max(w[idx].sum(), 1e-9)
    m_out = np.asarray(Xout.mean(axis=0)).ravel() if Xout.shape[0] else np.zeros(X.shape[1])
    tat_ca = np.arange(n)
    score = tb(tat_ca) - m_out
    co = (Xin > 0).astype(float).tocsr()
    co_c = co.tocsc()
    da_gan = np.zeros(n, dtype=bool)
    nhom = []
    for i in _cum_uu_tien(score, vocab, top=120, it_tu=it_tu):
        if len(nhom) >= toi_da:
            break
        docs = co_c[:, i].nonzero()[0]
        if w[docs].sum() < 0.05 * tong:
            continue
        moi = docs[~da_gan[docs]]
        if w[moi].sum() < 0.5 * w[docs].sum():
            continue
        da_gan[moi] = True
        nhom.append((i, moi))
    if not nhom:
        return []
    Xn = normalize(Xin)
    res = []
    for i, idx in nhom:
        con_lai = np.setdiff1d(tat_ca, idx)
        m_c = tb(idx)
        phu = np.asarray(co[idx].multiply(w[idx][:, None]).sum(axis=0)).ravel() / w[idx].sum()
        ten = _ten_van_de(m_c - np.maximum(m_out, tb(con_lai) if len(con_lai) else 0), vocab, dau=[vocab[i]],
                          it_tu=it_tu, phu=phu)
        tam = normalize(m_c.reshape(1, -1))
        gan = np.asarray(Xn[idx] @ tam.T).ravel()
        bai, da = [], set()
        for j in idx[np.lexsort((-w[idx], -gan))]:
            g = _gon(texts[j])
            if g.lower() in da:
                continue
            da.add(g.lower())
            bai.append({"noi_dung": g, "so_lan": int(w[j])})
            if len(bai) >= 3:
                break
        res.append({"ten": ten, "ty_le": round(float(w[idx].sum()) / tong, 4), "so_dong": int(w[idx].sum()),
                    "bai_tieu_bieu": bai})
    res.sort(key=lambda x: -x["ty_le"])
    return res


def van_de_cua_cong_dong(d: pd.DataFrame, partition: dict, cid, seed: int = 42) -> list:
    """tach_van_de cho một cộng đồng (dùng khi hồ sơ đã dựng trước lúc có tính năng này hoặc buồng ngoài top)."""
    if d is None or "content" not in d.columns:
        return []
    src = d["source"].map(partition)
    tv_mask = (src == cid).values
    in_mask = tv_mask & (d["target"].map(partition) == cid).values
    return tach_van_de(d[in_mask], d[~tv_mask], seed)


def representative_cycles(h, params: dict, limit: int, code_map=None, rows_by_edge=None, topic_of=None):
    """Vòng tiêu biểu trong đồ thị con h (đã lọc không bị lấp nếu đủ nhỏ)."""
    cycles, _ = ph.enumerate_cycles(h, int(params["do_dai_chu_trinh_max"]), int(params["gioi_han_chu_trinh"]))
    if not cycles:
        return []
    check = h.number_of_nodes() <= int(params["kich_thuoc_toi_da_P5c"])
    flags = ph.nontrivial_cycles(h, cycles, params["bien_the_homology"]) if check else [None] * len(cycles)
    items = []
    for cyc, f in zip(cycles, flags):
        if check and f is False:
            continue
        k = len(cyc)
        edges = [(cyc[i], cyc[(i + 1) % k]) for i in range(k)]
        lap = min(h[u][v].get("weight", 1) for u, v in edges)
        items.append((cyc, edges, lap, not check or f is None))
    items.sort(key=lambda x: (-x[2], len(x[0]), [str(v) for v in x[0]]))
    out = []
    for cyc, edges, lap, unchecked in items[:limit]:
        ev = Counter()
        for u, v in edges:
            for e in (h[u][v].get("events") or []):
                ev[e] += 1
        su_kien = [e for e, _ in ev.most_common(3)]
        chu_de = None
        if topic_of is not None:
            tc = Counter()
            keep_ev = set(su_kien)
            for u, v in edges:
                for e, t in topic_of.get((u, v), []):
                    if t is not None and e in keep_ev:
                        tc[t] += 1
            chu_de = tc.most_common(1)[0][0] if tc else None
        nut = list(cyc) + [cyc[0]]
        chuoi = list(reversed(nut))
        out.append({"nut": nut, "hien_thi": [_code(code_map, v) for v in nut],
                    "chuoi_thong_tin": [_code(code_map, v) for v in chuoi], "chuoi_thong_tin_node": chuoi,
                    "so_lan_lap": int(lap), "su_kien": su_kien, "chu_de": chu_de,
                    "chua_kiem_lap": bool(unchecked)})
    return out


def _topic_by_edge(rows: pd.DataFrame) -> dict:
    out: dict = defaultdict(list)
    if "chu_de_dong" not in rows.columns:
        return out
    for s, t, e, c in zip(rows["source"], rows["target"], rows["event_id"], rows["chu_de_dong"]):
        out[(s, t)].append((e, c))
    return out


def build_chamber_profiles(df_annot, g, partition, classification, user_df, thresholds, params,
                           topic_meta=None, community_topics=None, on_progress=None, code_map=None,
                           only: list | None = None) -> dict:
    """Trả {cid: hồ sơ} cho các buồng (la_echo_chamber), lớn nhất trước, tối đa toi_da_buong_ho_so.

    `only`: danh sách cid cần dựng, bỏ qua giới hạn và điều kiện buồng.
    """
    topic_meta = topic_meta or {}
    community_topics = community_topics or {}
    seed = int(params.get("seed", 42))
    if only is not None:
        cids = [c for c in only if c in classification]
    else:
        cids = [c for c, v in classification.items() if v.get("la_echo_chamber")]
        cids.sort(key=lambda c: -classification[c].get("so_thanh_vien", 0))
        cids = cids[:int(params["toi_da_buong_ho_so"])]
    if not cids:
        return {}
    members_by_cid: dict = defaultdict(set)
    for v, c in partition.items():
        members_by_cid[c].add(v)
    d = df_annot
    src_cid = d["source"].map(partition)
    tgt_cid = d["target"].map(partition)
    tsec, real = real_time(d)
    phe_all = d[d["phe"].notna()] if "phe" in d.columns else d.iloc[0:0]
    T_all = topic_meta.get("danh_sach_chu_de")
    topic_counts_all = Counter(d["chu_de_dong"].dropna()) if "chu_de_dong" in d.columns else Counter()
    T = len(topic_counts_all)
    ext_all = {c: v.get("external_connectivity") for c, v in classification.items()}
    labels = dict(zip(user_df["node"], user_df["nhan"])) if user_df is not None and len(user_df) else {}
    src_pairs = set(zip(d["event_id"], d["source"]))
    adj_und: dict = defaultdict(set)
    for u, v in g.edges():
        if u != v:
            adj_und[u].add(v)
            adj_und[v].add(u)

    profiles = {}
    for j, cid in enumerate(cids):
        mem = members_by_cid.get(cid, set())
        cinfo = classification[cid]
        tv_mask = (src_cid == cid).values
        in_mask = tv_mask & (tgt_cid == cid).values
        R_tv = d[tv_mask]
        R_in = d[in_mask]
        la_buong = bool(cinfo.get("la_echo_chamber"))
        prof = {"community_id": cid, "hien_thi": f"Buồng #{cid}" if la_buong else f"Cộng đồng #{cid}",
                "trang_thai_cong_dong": cinfo.get("trang_thai_cong_dong") or ("buong" if la_buong else "binh_thuong"),
                "so_thanh_vien": len(mem),
                "so_loi": int(sum(1 for v in mem if labels.get(v) == "loi")),
                "so_ria": int(sum(1 for v in mem if labels.get(v) == "ria")),
                "so_theo_cach_cu": len(mem), "la_echo_chamber": bool(cinfo.get("la_echo_chamber"))}
        tc = Counter(R_in["chu_de_dong"].dropna()) if "chu_de_dong" in R_in.columns else Counter()
        tot_t = sum(tc.values())
        prof["chu_de_chinh"] = [{"ten": t, "n": int(n), "ty_le": round(n / tot_t, 4)}
                                for t, n in sorted(tc.items(), key=lambda kv: (-kv[1], str(kv[0])))[:3]]
        pin = R_in[R_in["phe"].notna()] if "phe" in R_in.columns else R_in.iloc[0:0]
        phe_cp = None
        if len(pin):
            lc = pin["loai_phe"].value_counts()
            best = lc.max()
            lp = "label" if lc.get("label", 0) == best else sorted(lc[lc == best].index)[0]
            sub = pin[pin["loai_phe"] == lp]
            pc = sub["phe"].value_counts()
            top_phe = sorted(pc[pc == pc.max()].index, key=str)[0]
            phe_cp = {"loai_phe": lp, "phe": top_phe, "ty_le": round(pc[top_phe] / len(sub), 4),
                      "n": int(pc[top_phe]), "n_tong": int(len(sub))}
        prof["phe_chi_phoi"] = phe_cp
        if phe_cp is None:
            loai = "buong_chua_xac_dinh"
        elif phe_cp["loai_phe"] == "label":
            loai = {"fake": "buong_tin_gia", "real": "buong_tin_that"}.get(str(phe_cp["phe"]), "buong_chua_xac_dinh")
        else:
            loai = "buong_quan_diem"
        prof["loai_buong"] = loai if cinfo.get("la_echo_chamber") else "khong_phai_buong"
        prof["tu_khoa"] = _keywords(R_in, d[~tv_mask], int(params["so_tu_khoa"]), seed)
        if only is not None or j < SO_BUONG_TACH_VAN_DE:
            try:
                prof["van_de"] = tach_van_de(R_in, d[~tv_mask], seed)
            except Exception:
                prof["van_de"] = []
        size = len(mem)
        peers = [e for c, e in ext_all.items() if e is not None and c != cid
                 and 0.5 * size <= classification[c].get("so_thanh_vien", 0) <= 2 * size]
        if len(peers) < 5:
            peers = [e for c, e in ext_all.items() if e is not None]
        near = set()
        for v in mem:
            for x in adj_und.get(v, ()):
                near.add(x)
                near |= adj_und.get(x, set())
        near_cids = {partition.get(x) for x in near} - {cid, None}
        out_cids = {partition.get(t) for t in R_tv["target"]} - {cid}
        ignored = sorted(near_cids - out_cids, key=lambda c: (-len(members_by_cid.get(c, ())), str(c)))[:5]
        co_lap = {"cong_dong_khac": {
            "ket_noi_ngoai": cinfo.get("external_connectivity"),
            "nen_trung_vi": round(float(np.median(peers)), 4) if peers else None,
            "lan_can_bi_bo_qua": [{"community_id": c, "kich_thuoc": len(members_by_cid.get(c, ())),
                                   "chu_de_chinh": (community_topics.get(c) or {}).get("chu_de_chinh")}
                                  for c in ignored]}}
        tt = {"trai_buong": None, "trai_nen": None, "chi_so": None, "tin_mau": [], "an": False, "ly_do_an": None}
        if phe_cp is None:
            tt.update(an=True, ly_do_an="khong_xac_dinh_phe")
        else:
            lp, pc_ = phe_cp["loai_phe"], phe_cp["phe"]
            tv_l = R_tv[(R_tv["loai_phe"] == lp) & R_tv["phe"].notna()]
            all_l = phe_all[phe_all["loai_phe"] == lp]
            trai_b = float((tv_l["phe"] != pc_).mean()) if len(tv_l) else 0.0
            trai_n = float((all_l["phe"] != pc_).mean()) if len(all_l) else 0.0
            tt.update(trai_buong=round(trai_b, 4), trai_nen=round(trai_n, 4))
            if trai_n < 0.05:
                tt.update(an=True, ly_do_an="dataset_it_tin_trai_chieu")
            else:
                tt["chi_so"] = round(float(np.clip(1 - trai_b / trai_n, 0, 1)), 4)
            opp = tv_l[tv_l["phe"] != pc_]
            if len(opp):
                ev_members = opp.groupby("event_id")["source"].nunique().sort_values(ascending=False, kind="stable")
                for ev in list(ev_members.index)[:3]:
                    rows = opp[opp["event_id"] == ev]
                    if tsec is not None:
                        rows = rows.assign(_t=tsec[rows.index]).sort_values("_t", kind="stable")
                    authors = [t for t in rows["target"] if (ev, t) not in src_pairs]
                    noi_dung = None
                    if "content" in rows.columns:
                        c0 = rows["content"].dropna().astype(str)
                        noi_dung = c0.iloc[0][:120] if len(c0) else None
                    tt["tin_mau"].append({"event_id": str(ev), "noi_dung": noi_dung,
                                          "tac_gia": _code(code_map, authors[0]) if authors else None,
                                          "thanh_vien_dau": _code(code_map, rows["source"].iloc[0])})
        co_lap["tin_trai_chieu"] = tt
        cd = {"do_phu": None, "chi_so": None, "vang_mat": [], "an": False, "ly_do_an": None}
        if T < 2 or topic_meta.get("nguon_chu_de") == "khong_xac_dinh":
            cd.update(an=True, ly_do_an="dataset_mot_chu_de" if T < 2 else "khong_xac_dinh_chu_de")
        else:
            tvc = Counter(R_tv["chu_de_dong"].dropna())
            covered = {t for t, n in tvc.items() if n >= 3}
            cd["do_phu"] = round(len(covered) / T, 4)
            cd["chi_so"] = round(1 - len(covered) / T, 4)
            missing = sorted((t for t in topic_counts_all if t not in covered),
                             key=lambda t: (-topic_counts_all[t], str(t)))[:5]
            cd["vang_mat"] = [{"ten": t, "n_nen": int(topic_counts_all[t])} for t in missing]
        co_lap["chu_de_khac"] = cd
        prof["co_lap"] = co_lap
        gate = R_tv[~R_tv["target"].isin(mem)]
        cong = []
        phe_ref = phe_cp["phe"] if phe_cp else None
        if len(gate):
            for src, rows in sorted(gate.groupby("source"), key=lambda kv: (-len(kv[1]), str(kv[0]))):
                ext = rows["target"].value_counts()
                prow = rows[rows["phe"].notna()] if "phe" in rows.columns else rows.iloc[0:0]
                cong.append({"nut_trong": _code(code_map, src), "nut_trong_node": src,
                             "nguon_ngoai": [_code(code_map, x) for x in list(ext.index)[:5]],
                             "so_tuong_tac": int(len(rows)),
                             "ty_le_trai": round(float((prow["phe"] != phe_ref).mean()), 4)
                             if (len(prow) and phe_ref is not None) else None,
                             "phe_chu_dao": prow["phe"].value_counts().index[0] if len(prow) else None})
            gp = gate[gate["phe"].notna()] if "phe" in gate.columns else gate.iloc[0:0]
            prof["tong_cong"] = {"so_cong": int(gate["source"].nunique()),
                                 "ty_le_tin_trai_qua_cong": round(float((gp["phe"] != phe_ref).mean()), 4)
                                 if (len(gp) and phe_ref is not None) else None}
        else:
            prof["tong_cong"] = {"so_cong": 0, "ty_le_tin_trai_qua_cong": None}
        prof["cong_vao"] = cong[:5]
        auth = Counter()
        auth_members = defaultdict(set)
        for ev, s, t in zip(R_tv["event_id"], R_tv["source"], R_tv["target"]):
            if (ev, t) not in src_pairs:
                auth_members[t].add(s)
        for t, ms in auth_members.items():
            auth[t] = len(ms)
        prof["khoi_phat"] = [{"node": t, "hien_thi": _code(code_map, t), "trong_buong": t in mem,
                              "so_thanh_vien_tuong_tac": n}
                             for t, n in sorted(auth.items(), key=lambda kv: (-kv[1], str(kv[0])))[:5]]
        amp = []
        for v in mem:
            if v not in g:
                continue
            ins = [(u, w) for u, w in ((u, g[u][v].get("weight", 1)) for u in g.predecessors(v)) if u in mem and u != v]
            if ins:
                amp.append((v, len(ins), sum(w for _, w in ins)))
        amp.sort(key=lambda x: (-x[1], -x[2], str(x[0])))
        prof["khuech_dai"] = [{"node": v, "hien_thi": _code(code_map, v), "so_khan_gia_noi_bo": n,
                               "nhan": labels.get(v)} for v, n, _ in amp[:5]]
        h = g.subgraph(mem)
        prof["vong_tieu_bieu"] = representative_cycles(h, params, int(params["toi_da_vong_tieu_bieu"]), code_map,
                                                       topic_of=_topic_by_edge(R_in))
        if tsec is None:
            prof["thoi_gian"] = None
        else:
            tv_t = tsec[R_tv.index]
            internal = R_tv["target"].isin(mem).astype(float)
            k = int(params["so_khoang_thoi_gian"])
            ok = tv_t.notna()
            duong = []
            if ok.sum() >= 2:
                try:
                    bins = pd.qcut(tv_t[ok].rank(method="first"), q=min(k, int(ok.sum())), labels=False)
                    grp = internal[ok].groupby(bins.values)
                    tmax = tv_t[ok].groupby(bins.values).max()
                    duong = [[float(tmax[b]), round(float(grp.mean()[b]), 4)] for b in sorted(grp.groups)]
                except ValueError:
                    duong = []
            prof["thoi_gian"] = {"co_thoi_gian_that": bool(real),
                                 "diem_dau": float(tv_t.min()) if ok.any() else None, "duong_noi_bo": duong}
        prof["tom_tat"] = et.compose_chamber_summary(prof)
        profiles[cid] = prof
        if on_progress:
            on_progress((j + 1) / len(cids), f"Hồ sơ buồng {j + 1} / {len(cids)}")
    return profiles
