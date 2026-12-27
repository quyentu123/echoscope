"""
echo_detector.py
================
Gán nhãn buồng âm vang cho từng cộng đồng.

Năm điều kiện nhóm, phải đạt đồng thời:
    1. Mật độ nội bộ       > alpha
    2. Tỉ lệ cạnh ra ngoài < beta (cộng đồng khép kín hoàn toàn được coi là đạt khi beta = 0)
    3. Tỉ lệ SCC lớn nhất  > gamma_scc
    4. Betti_1             > gamma (số chu trình có hướng độc lập)
    5. Tỉ lệ tin giả       > delta, hoặc độ đồng nhất quan điểm >= delta_stance khi dữ liệu có cột
       source_stance/target_stance

Điều kiện 6 (`apply_user_condition`): đa số thành viên đủ dữ liệu phải tự đạt ở mức cá nhân (user_echo.py).
Kết quả 5 điều kiện nhóm lưu ở `la_echo_chamber_cu`, kết luận cuối ở `la_echo_chamber`.

Ngưỡng mặc định tính theo phân vị của các cộng đồng trong dữ liệu đang xét, có thể chỉnh trên giao diện.
Cờ "betti_1_xap_xi" cho biết Betti_1 chỉ là cận trên vì cộng đồng quá lớn.
"""

from __future__ import annotations
import networkx as nx
import numpy as np

try:
    from . import path_homology as ph
except ImportError:
    import path_homology as ph


def _count_edges_per_community(g: nx.DiGraph, partition: dict) -> tuple[dict, dict]:
    """
    Duyệt toàn bộ cạnh một lần, trả về (internal, external):
      internal[cid] = số cạnh có cả 2 đầu thuộc cộng đồng cid
      external[cid] = số cạnh có đúng 1 đầu thuộc cộng đồng cid
    """
    internal: dict = {}
    external: dict = {}
    for u, v in g.edges():
        cu = partition.get(u)
        cv = partition.get(v)
        if cu == cv:
            internal[cu] = internal.get(cu, 0) + 1
        else:
            external[cu] = external.get(cu, 0) + 1
            external[cv] = external.get(cv, 0) + 1
    return internal, external


def _community_metrics(g: nx.DiGraph, nodes: list,
                       internal_edges: int | None = None,
                       external_edges: int | None = None,
                       bien_the: str | None = None) -> dict:
    subg = g.subgraph(nodes)
    n = subg.number_of_nodes()

    internal_density = nx.density(subg) if n > 1 else 0.0

    if internal_edges is None or external_edges is None:
        node_set = set(nodes)
        external_edges = 0
        internal_edges = subg.number_of_edges()
        for u, v in g.edges():
            touches = (u in node_set) or (v in node_set)
            both_in = (u in node_set) and (v in node_set)
            if touches and not both_in:
                external_edges += 1
    total_touching = internal_edges + external_edges
    external_connectivity = (external_edges / total_touching) if total_touching > 0 else 0.0

    largest_scc = max((len(c) for c in nx.strongly_connected_components(subg)), default=0)
    scc_ratio = (largest_scc / n) if n > 0 else 0.0

    homology = ph.compute_path_homology(subg, max_two_paths=300_000, bien_the=bien_the)
    betti_1 = homology["betti_1"]

    fake_ratios = [subg.nodes[nd].get("fake_exposure_ratio", 0.0) for nd in nodes]
    fake_ratio = float(np.mean(fake_ratios)) if fake_ratios else 0.0

    stances = [s for s in (subg.nodes[nd].get("stance") for nd in nodes) if s]
    if stances:
        values, counts = np.unique(stances, return_counts=True)
        top = int(counts.argmax())
        stance_homogeneity = float(counts[top] / len(stances))
        dominant_stance = str(values[top])
    else:
        stance_homogeneity, dominant_stance = 0.0, None

    return {
        "so_thanh_vien": n,
        "internal_density": round(internal_density, 4),
        "external_connectivity": round(external_connectivity, 4),
        "scc_ratio": round(scc_ratio, 4),
        "betti_1": betti_1,
        "betti_1_xap_xi": bool(homology.get("xap_xi", False)),
        "fake_ratio": round(fake_ratio, 4),
        "stance_homogeneity": round(stance_homogeneity, 4),
        "nhom_quan_diem_chu_dao": dominant_stance,
        "bi_cat_bot_2paths": homology["bi_cat_bot"],
    }


def compute_all_community_metrics(g: nx.DiGraph, partition: dict, params: dict | None = None) -> dict:
    """Tính 5 chỉ số cho mọi cộng đồng trong partition. Trả về {cid: metrics}.

    `params` (echo_params): `kich_thuoc_toi_thieu_cong_dong`, `bien_the_homology`.
    """
    if params is None:
        from .echo_params import get_params
        params = get_params()
    min_size = int(params.get("kich_thuoc_toi_thieu_cong_dong", 3))
    communities: dict = {}
    for node, cid in partition.items():
        communities.setdefault(cid, []).append(node)

    internal, external = _count_edges_per_community(g, partition)

    metrics = {}
    for cid, nodes in communities.items():
        if len(nodes) < min_size:
            continue
        metrics[cid] = _community_metrics(
            g, nodes,
            internal_edges=internal.get(cid, 0),
            external_edges=external.get(cid, 0),
            bien_the=params.get("bien_the_homology"),
        )
    return metrics


def nguong_beta1(thresholds: dict, c: dict):
    """Ngưỡng β₁ của một cộng đồng. Mặc định dùng chung một ngưỡng cho mọi cộng đồng.
    Khi có `gamma_moi_nguoi` (chế độ chia nhỏ), ngưỡng bằng số vòng trên đầu người nhân cỡ cộng đồng, để nhóm nhỏ không
    bị so với số vòng của cộng đồng hàng nghìn người. Kết quả không bao giờ cao hơn ngưỡng chung.
    """
    g = thresholds.get("gamma_moi_nguoi")
    goc = thresholds.get("gamma")
    return goc if g is None else min(goc, round(g * (c.get("so_thanh_vien") or 0), 4))


SAN_DONG_NHAT_CHU_DE = 0.8


def them_dong_nhat_chu_de(metrics: dict, df_annot, partition: dict) -> dict:
    """Bộ không có nhãn thật/giả: đo độ đồng nhất nội dung của mỗi cộng đồng bằng chủ đề thay cho tỉ lệ tin giả.

    topic_homogeneity = tỉ lệ tương tác nội bộ (có chủ đề) thuộc chủ đề nhiều nhất. Bộ có < 2 chủ đề thì không
    đo được → tieu_chi_5 = "khong_co_du_lieu", điều kiện 5 không đạt nên cao nhất chỉ là "dấu hiệu buồng"."""
    out = {c: {**m, "khong_nhan": True, "topic_homogeneity": None, "chu_de_chu_dao": None} for c, m in metrics.items()}
    if "chu_de_dong" not in df_annot.columns:
        return out
    d = df_annot[["source", "target", "chu_de_dong"]].dropna(subset=["chu_de_dong"])
    if d["chu_de_dong"].nunique() < 2:
        return out
    cs, ct = d["source"].map(partition), d["target"].map(partition)
    d = d.assign(_c=cs)[(cs == ct) & cs.notna()]
    dem = d.groupby(["_c", "chu_de_dong"], sort=True).size()
    for cid, x in dem.groupby(level=0):
        if cid in out:
            out[cid]["topic_homogeneity"] = round(float(x.max() / x.sum()), 4)
            out[cid]["chu_de_chu_dao"] = str(x.idxmax()[1])
    return out


def compute_percentile_thresholds(metrics: dict, percentile: int = 70, min_size: int = 3,
                                  beta1_theo_nguoi: bool = False) -> dict:
    """
    Tính ngưỡng alpha/beta/gamma_scc/gamma/delta theo phân vị của chính
    dữ liệu đang xét — percentile=70 nghĩa là "cao hơn 70% cộng đồng khác".
    Riêng External Connectivity lấy ngưỡng thấp (100-percentile) vì tiêu chí
    này cần "thấp" chứ không phải "cao".
    Phân vị chỉ tính trên cộng đồng có ≥ `min_size` thành viên (rỗng → dùng toàn bộ).
    """
    if not metrics:
        return {"alpha": 0.5, "beta": 0.3, "gamma_scc": 0.5, "gamma": 1, "delta": 0.3}
    big = {c: m for c, m in metrics.items() if m.get("so_thanh_vien", 0) >= min_size}
    metrics = big or metrics

    density_vals = [m["internal_density"] for m in metrics.values()]
    ext_vals = [m["external_connectivity"] for m in metrics.values()]
    scc_vals = [m["scc_ratio"] for m in metrics.values()]
    betti_vals = [m["betti_1"] for m in metrics.values()]
    fake_vals = [m["fake_ratio"] for m in metrics.values()]

    thresholds = {
        "alpha": float(np.percentile(density_vals, percentile)),
        "beta": float(np.percentile(ext_vals, 100 - percentile)),
        "gamma_scc": float(np.percentile(scc_vals, percentile)),
        "gamma": float(np.percentile(betti_vals, percentile)),
        "delta": float(np.percentile(fake_vals, percentile)),
        "tieu_chi_5": "fake_ratio",
    }
    if beta1_theo_nguoi:
        thresholds["gamma_moi_nguoi"] = float(np.percentile(
            [m["betti_1"] / max(1, m.get("so_thanh_vien", 1)) for m in metrics.values()], percentile))
    if any(m.get("nhom_quan_diem_chu_dao") for m in metrics.values()):
        stance_vals = [m.get("stance_homogeneity", 0.0) for m in metrics.values() if m.get("nhom_quan_diem_chu_dao")]
        thresholds["delta_stance"] = float(np.percentile(stance_vals, percentile))
        thresholds["tieu_chi_5"] = "dong_nhat_quan_diem"
    elif any(m.get("khong_nhan") for m in metrics.values()):
        tv = [m["topic_homogeneity"] for m in metrics.values() if m.get("topic_homogeneity") is not None]
        thresholds["tieu_chi_5"] = "dong_nhat_chu_de" if tv else "khong_co_du_lieu"
        thresholds["delta_topic"] = min(SAN_DONG_NHAT_CHU_DE, float(np.percentile(tv, percentile))) if tv else None
    return thresholds


def classify_echo_chambers(metrics: dict, thresholds: dict) -> dict:
    """
    Áp 5 điều kiện lên từng cộng đồng. Trả về:
        {cid: {..metrics.., "la_echo_chamber": bool, "so_dieu_kien_dat": int,
               "chi_tiet_dieu_kien": {...}}}
    """
    stance_mode = thresholds.get("tieu_chi_5") == "dong_nhat_quan_diem"
    result = {}
    for cid, m in metrics.items():
        if stance_mode and m.get("nhom_quan_diem_chu_dao"):
            tieu_chi_5 = "dong_nhat_quan_diem"
            cond_5 = m.get("stance_homogeneity", 0.0) >= thresholds["delta_stance"]
        elif m.get("khong_nhan"):
            tieu_chi_5 = thresholds.get("tieu_chi_5")
            if tieu_chi_5 == "dong_nhat_quan_diem":
                tieu_chi_5 = "khong_co_du_lieu"
            cond_5 = (tieu_chi_5 == "dong_nhat_chu_de" and m.get("topic_homogeneity") is not None
                      and m["topic_homogeneity"] >= thresholds["delta_topic"])
        else:
            tieu_chi_5 = "fake_ratio"
            cond_5 = m["fake_ratio"] > thresholds["delta"]
        conditions = {
            "dieu_kien_1_density": m["internal_density"] > thresholds["alpha"],
            "dieu_kien_2_external_thap": (m["external_connectivity"] < thresholds["beta"]
                                          or (thresholds["beta"] <= 0 and m["external_connectivity"] <= 0)),
            "dieu_kien_3_scc": m["scc_ratio"] > thresholds["gamma_scc"],
            "dieu_kien_4_betti1": m["betti_1"] > nguong_beta1(thresholds, m),
            "dieu_kien_5": cond_5,
        }
        n_pass = sum(conditions.values())
        result[cid] = {
            **m,
            "tieu_chi_5": tieu_chi_5,
            "chi_tiet_dieu_kien": conditions,
            "so_dieu_kien_dat": n_pass,
            "la_echo_chamber": n_pass == 5,
            "muc_do_nguy_co": _so_dk_level(n_pass),
        }
    return result


def _so_dk_level(n_pass: int) -> str:
    if n_pass == 5:
        return "cao"
    if n_pass >= 3:
        return "trung_binh"
    return "thap"


def apply_user_condition(classification: dict, user_df, params: dict) -> dict:
    """Áp điều kiện 6: đa số thành viên đủ dữ liệu tự đạt ở mức cá nhân. Trả bản mới, không sửa đầu vào.

    Mỗi mục có thêm la_echo_chamber_cu (kết quả 5 điều kiện nhóm), dat_dieu_kien_6, ty_le_thanh_vien_dat,
    so_thanh_vien_dat, so_thanh_vien_du_dl. la_echo_chamber đúng khi đạt cả 5 điều kiện nhóm và điều kiện 6.
    `chi_tiet_dieu_kien` gồm 5 khoá của điều kiện nhóm.
    """
    mode = params.get("che_do_phat_hien", "M2")
    out = {}
    if mode == "M1":
        for cid, c in classification.items():
            out[cid] = {**c, "la_echo_chamber_cu": bool(c["la_echo_chamber"]), "dat_dieu_kien_6": None,
                        "ty_le_thanh_vien_dat": None, "so_thanh_vien_dat": None, "so_thanh_vien_du_dl": None}
        return out
    stats: dict = {}
    if user_df is not None and len(user_df):
        for cid, dat in zip(user_df["community_id"].tolist(), user_df["dat_ca_nhan"].tolist()):
            if dat is None or dat != dat:
                continue
            s = stats.setdefault(cid, [0, 0])
            s[0] += 1
            s[1] += int(bool(dat))
    rho = float(params.get("rho", 0.5))
    min_dat = int(params.get("so_thanh_vien_dat_toi_thieu", 3))
    for cid, c in classification.items():
        conds = c.get("chi_tiet_dieu_kien", {})
        if mode == "M2_bo_P5":
            cu = all(v for k, v in conds.items() if k != "dieu_kien_4_betti1")
        else:
            cu = c.get("so_dieu_kien_dat", 0) == 5
        du_dl, so_dat = stats.get(cid, [0, 0])
        ty_le = so_dat / max(1, du_dl)
        c6 = ty_le >= rho and so_dat >= min_dat
        out[cid] = {**c, "la_echo_chamber_cu": bool(cu), "dat_dieu_kien_6": bool(c6),
                    "ty_le_thanh_vien_dat": round(ty_le, 4), "so_thanh_vien_dat": int(so_dat),
                    "so_thanh_vien_du_dl": int(du_dl), "la_echo_chamber": bool(cu and c6)}
    return out


def find_echo_chamber_of_user(classification: dict, partition: dict, user_node) -> dict | None:
    """Tra cứu 1 người dùng cụ thể đang thuộc cộng đồng/buồng nào."""
    cid = partition.get(user_node)
    if cid is None or cid not in classification:
        return None
    info = dict(classification[cid])
    info["community_id"] = cid
    return info


TRANG_THAI_TEN = {"buong": "Buồng âm vang", "dau_hieu": "Cộng đồng có dấu hiệu buồng âm vang",
                  "binh_thuong": "Cộng đồng bình thường", "qua_nho": "Cộng đồng quá nhỏ (không đánh giá)"}
TRANG_THAI_TAG = {"buong": "Buồng âm vang", "dau_hieu": "Dấu hiệu buồng", "binh_thuong": "Bình thường", "qua_nho": "Quá nhỏ"}
GHI_CHU_DAU_HIEU = ("Chưa phải buồng âm vang theo định nghĩa. Hệ thống đánh dấu để theo dõi vì cộng đồng chỉ "
                    "còn thiếu {n} điều kiện.")
GHI_CHU_BO_P5 = "(chế độ bỏ P5 — không kiểm tra vòng thông tin)"


def _vn(x, nd: int = 1) -> str:
    """Số kiểu Việt Nam: dấu phẩy thập phân."""
    if x is None:
        return "—"
    if isinstance(x, (int, np.integer)) or float(x).is_integer() and nd == 0:
        return str(int(x))
    return f"{float(x):.{nd}f}".replace(".", ",")


def _pct(x) -> str:
    return "—" if x is None else _vn(float(x) * 100, 1) + "%"


def condition_gaps(c: dict, thresholds: dict, params: dict) -> list[dict]:
    """Mỗi điều kiện (5 nhóm + điều kiện 6 nếu chế độ có): giá trị, ngưỡng, đạt, khoảng cách tới ngưỡng, câu giải thích."""
    import math
    mode = params.get("che_do_phat_hien", "M2")
    cond = c.get("chi_tiet_dieu_kien") or {}
    pv = params.get("phan_vi", 70)
    tuong_doi = f" (ngưỡng tương đối, phân vị {pv} của các cộng đồng trong bộ dữ liệu này)"
    stance = c.get("tieu_chi_5") == "dong_nhat_quan_diem"
    out = []

    def add(ma, ten, val, th, chieu, dat, kc, cau, ap_dung=True):
        kc = 0 if dat else kc
        out.append({"ma": ma, "ten": ten, "gia_tri": val, "nguong": th, "chieu": chieu, "dat": dat,
                    "khoang_cach": (round(kc, 4) if isinstance(kc, float) else kc),
                    "khoang_cach_tuong_doi": (round(kc / abs(th), 4) if th not in (None, 0) and kc is not None else None),
                    "cau_giai_thich": cau, "ap_dung": ap_dung})

    d = c.get("internal_density")
    a = thresholds.get("alpha")
    ok = bool(cond.get("dieu_kien_1_density"))
    add("dk1_mat_do", "Mật độ nội bộ", d, a, ">", ok, (a - d) if None not in (a, d) else None,
        f"Mật độ nội bộ {_vn(d, 3)}, cần > {_vn(a, 3)}" + (" — đạt" if ok else "") + tuong_doi)
    e = c.get("external_connectivity")
    b = thresholds.get("beta")
    ok = bool(cond.get("dieu_kien_2_external_thap"))
    add("dk2_ket_noi_ngoai", "Liên kết ra ngoài thấp", e, b, "<", ok, (e - b) if None not in (e, b) else None,
        f"Liên kết ra ngoài {_pct(e)}, cần < {_pct(b)}" + (" — đạt" if ok else "") + tuong_doi)
    sc = c.get("scc_ratio")
    g = thresholds.get("gamma_scc")
    ok = bool(cond.get("dieu_kien_3_scc"))
    add("dk3_scc", "Liên thông mạnh (SCC)", sc, g, ">", ok, (g - sc) if None not in (g, sc) else None,
        f"SCC lớn nhất {_pct(sc)} thành viên, cần > {_pct(g)}" + (" — đạt" if ok else "") + tuong_doi)
    be = c.get("betti_1")
    ga = nguong_beta1(thresholds, c)
    ok = bool(cond.get("dieu_kien_4_betti1"))
    thieu = (math.floor(ga) + 1 - int(be)) if None not in (be, ga) else None
    bo_p5 = mode == "M2_bo_P5"
    add("dk4_beta1", "β₁ – vòng thông tin không bị lấp", be, ga, ">", ok, thieu,
        f"β₁ = {be}, cần > {_vn(ga, 1)}" + ("" if ok else f" (thiếu {thieu} vòng)") + (" — đạt" if ok else "")
        + tuong_doi + (" — không áp dụng ở chế độ bỏ P5" if bo_p5 else ""), ap_dung=not bo_p5)
    ok = bool(cond.get("dieu_kien_5", cond.get("dieu_kien_5_fake_ratio")))
    if stance:
        v, t = c.get("stance_homogeneity"), thresholds.get("delta_stance")
        add("dk5_lap_truong", "Đồng nhất lập trường", v, t, ">=", ok, (t - v) if None not in (v, t) else None,
            f"Đồng nhất lập trường {_pct(v)}, cần ≥ {_pct(t)}" + (" — đạt" if ok else "") + tuong_doi)
    elif c.get("tieu_chi_5") == "dong_nhat_chu_de":
        v, t = c.get("topic_homogeneity"), thresholds.get("delta_topic")
        add("dk5_chu_de", "Đồng nhất chủ đề", v, t, ">=", ok, (t - v) if None not in (v, t) else None,
            f"Đồng nhất chủ đề {_pct(v)}, cần ≥ {_pct(t)}" + (" — đạt" if ok else "") + tuong_doi)
    elif c.get("tieu_chi_5") == "khong_co_du_lieu":
        add("dk5_khong_do_duoc", "Đồng nhất nội dung", None, None, ">=", False, None,
            "Bộ dữ liệu không có nhãn thật/giả và không có chủ đề nên không đo được độ đồng nhất nội dung")
    else:
        v, t = c.get("fake_ratio"), thresholds.get("delta")
        add("dk5_noi_dung", "Tỉ lệ tin giả", v, t, ">", ok, (t - v) if None not in (v, t) else None,
            f"Tỉ lệ tin giả {_pct(v)}, cần > {_pct(t)}" + (" — đạt" if ok else "") + tuong_doi)
    if mode != "M1":
        rho = float(params.get("rho", 0.5))
        min_dat = int(params.get("so_thanh_vien_dat_toi_thieu", 3))
        so_dat = int(c.get("so_thanh_vien_dat") or 0)
        du = int(c.get("so_thanh_vien_du_dl") or 0)
        ok = bool(c.get("dat_dieu_kien_6"))
        thieu = max(0, math.ceil(rho * du) - so_dat, min_dat - so_dat)
        add("dk6_ca_nhan", "Đa số thành viên tự đạt (điều kiện 6)", c.get("ty_le_thanh_vien_dat"), rho, ">=", ok, thieu,
            f"{so_dat}/{du} thành viên tự đạt (cần ≥ {_vn(rho * 100, 0)}% và ≥ {min_dat} người) — "
            + ("đạt" if ok else f"còn thiếu {thieu} người"))
    return out


def assign_community_status(classification: dict, user_df, thresholds: dict, params: dict) -> dict:
    """Thêm trạng thái cộng đồng (gọi sau apply_user_condition). la_echo_chamber, nhãn người dùng không đổi.

    dau_hieu: chưa là buồng, đủ kích thước, thiếu 1..dau_hieu_so_muc_thieu_toi_da mục (5 nhóm + C6) và qua cổng
    G1 (β₁ ≥ dau_hieu_beta1_toi_thieu, β₁ không phải cận trên) + G2 (≥ dau_hieu_p5_toi_thieu người có P5 = 1)."""
    mode = params.get("che_do_phat_hien", "M2")
    min_size = int(params.get("kich_thuoc_toi_thieu_cong_dong", 3))
    max_thieu = int(params.get("dau_hieu_so_muc_thieu_toi_da", 1))
    b1_min = int(params.get("dau_hieu_beta1_toi_thieu", 1))
    p5_min = int(params.get("dau_hieu_p5_toi_thieu", 3))
    p5 = {}
    if user_df is not None and len(user_df) and "P5" in user_df.columns:
        for cid, v in zip(user_df["community_id"].tolist(), user_df["P5"].tolist()):
            if v is not None and v == v and int(v) == 1:
                p5[cid] = p5.get(cid, 0) + 1
    co_p5 = mode not in ("M1",) and user_df is not None and "P5" in getattr(user_df, "columns", [])
    out = {}
    for cid, c in classification.items():
        gaps = condition_gaps(c, thresholds, params)
        thieu = [g["ma"] for g in gaps if g["ap_dung"] and g["dat"] is False]
        n_p5 = int(p5.get(cid, 0))
        be = c.get("betti_1") or 0
        xap_xi = bool(c.get("betti_1_xap_xi"))
        gates = []
        if mode != "M2_bo_P5":
            gates.append({"ma": "G1", "ten": "Có vòng thông tin không bị lấp (β₁ tuyệt đối)", "gia_tri": be,
                          "nguong": b1_min, "chieu": ">=", "dat": None if xap_xi else be >= b1_min})
            if co_p5:
                gates.append({"ma": "G2", "ten": "Số người nằm trên vòng (P5 = 1)", "gia_tri": n_p5,
                              "nguong": p5_min, "chieu": ">=", "dat": n_p5 >= p5_min})
        ly_do = None
        if (c.get("so_thanh_vien") or 0) < min_size:
            st = "qua_nho"
            ly_do = f"Cộng đồng chỉ có {c.get('so_thanh_vien')} thành viên (< {min_size})."
        elif c.get("la_echo_chamber"):
            st = "buong"
        else:
            st = "binh_thuong"
            g1 = next((g for g in gates if g["ma"] == "G1"), None)
            g2 = next((g for g in gates if g["ma"] == "G2"), None)
            if not thieu:
                ly_do = "Không thiếu mục nào nhưng chưa là buồng."
            elif len(thieu) > max_thieu:
                ly_do = f"thiếu {len(thieu)} mục (đánh dấu khi thiếu ≤ {max_thieu})."
            elif g1 is not None and g1["dat"] is None:
                ly_do = "β₁ chỉ là cận trên, không đủ chắc để đánh dấu."
            elif g1 is not None and not g1["dat"]:
                ly_do = (f"β₁ = {be}: không có vòng thông tin" if be == 0
                         else f"β₁ = {be} < {b1_min}: quá ít vòng thông tin") + " (cổng bắt buộc G1)."
            elif g2 is not None and not g2["dat"]:
                ly_do = f"chỉ {n_p5} người nằm trên vòng (cần ≥ {p5_min}, cổng bắt buộc G2)."
            else:
                st = "dau_hieu"
        ghi_chu = None
        if st == "dau_hieu":
            ghi_chu = GHI_CHU_DAU_HIEU.format(n=len(thieu)) + (" " + GHI_CHU_BO_P5 if mode == "M2_bo_P5" else "")
        out[cid] = {**c, "trang_thai_cong_dong": st, "so_muc_thieu": len(thieu), "muc_thieu": thieu,
                    "kiem_tra_dieu_kien": gaps, "cong_bat_buoc": gates, "ly_do_khong_danh_dau": ly_do,
                    "so_thanh_vien_P5": n_p5, "ghi_chu_trang_thai": ghi_chu,
                    "muc_do_nguy_co": {"buong": "cao", "dau_hieu": "trung_binh"}.get(st, "thap")}
    return out


def count_status(classification: dict) -> dict:
    c = {k: 0 for k in TRANG_THAI_TEN}
    for v in classification.values():
        k = v.get("trang_thai_cong_dong")
        if k in c:
            c[k] += 1
    return c


def condition_rows(comm: dict | None, thresholds: dict | None) -> list[dict]:
    """5 điều kiện của 1 cộng đồng dạng {ten, gia_tri, nguong, so_sanh, dat} để hiển thị."""
    if not comm:
        return []
    th = thresholds or {}
    cond = comm.get("chi_tiet_dieu_kien") or {}
    stance = comm.get("tieu_chi_5") == "dong_nhat_quan_diem"
    c5 = cond.get("dieu_kien_5", cond.get("dieu_kien_5_fake_ratio"))
    if stance:
        row5 = {"ten": "Quan điểm đồng nhất", "gia_tri": comm.get("stance_homogeneity"),
                "nguong": th.get("delta_stance"), "so_sanh": "≥", "dat": bool(c5)}
    elif comm.get("tieu_chi_5") in ("dong_nhat_chu_de", "khong_co_du_lieu"):
        row5 = {"ten": "Đồng nhất chủ đề", "gia_tri": comm.get("topic_homogeneity"),
                "nguong": th.get("delta_topic"), "so_sanh": "≥", "dat": bool(c5)}
    else:
        row5 = {"ten": "Tỷ lệ tin giả", "gia_tri": comm.get("fake_ratio"),
                "nguong": th.get("delta"), "so_sanh": ">", "dat": bool(c5)}
    return [
        {"ten": "Mật độ nội bộ", "gia_tri": comm.get("internal_density"), "nguong": th.get("alpha"),
         "so_sanh": ">", "dat": bool(cond.get("dieu_kien_1_density"))},
        {"ten": "Liên kết ra ngoài", "gia_tri": comm.get("external_connectivity"), "nguong": th.get("beta"),
         "so_sanh": "<", "dat": bool(cond.get("dieu_kien_2_external_thap"))},
        {"ten": "SCC lớn nhất", "gia_tri": comm.get("scc_ratio"), "nguong": th.get("gamma_scc"),
         "so_sanh": ">", "dat": bool(cond.get("dieu_kien_3_scc"))},
        {"ten": "Betti₁", "gia_tri": comm.get("betti_1"), "nguong": nguong_beta1(th, comm),
         "so_sanh": ">", "dat": bool(cond.get("dieu_kien_4_betti1"))},
        row5,
    ]
