"""
pipeline_core.py
================
Các bước phân tích phát hiện buồng, không phụ thuộc Flask.

`compute_pipeline` chỉ tính và trả một dict kết quả, app.py ghi vào phiên ở bước cuối.
`run_headless(df, params, seed)` dùng cho bộ kiểm chứng (core/validation).

Cạnh u → v là u tương tác với nội dung của v.
"""

from __future__ import annotations

import time

from . import baseline_methods as bm
from . import data_loader as dl
from . import echo_detector as ed
from . import echo_params as ep
from . import edge_direction as edir
from . import graph_builder as gb
from . import partitioner as pt
from . import path_homology as ph
from . import topic_profile as tp
from . import user_codec as ucodec
from . import user_echo as ue

STEPS = [
    "Chuẩn hoá hướng cạnh & gắn phe/chủ đề",
    "Dựng đồ thị có hướng",
    "Phân cụm cộng đồng (Louvain)",
    "Tính đồng điều đường toàn đồ thị",
    "Tính chỉ số & phân loại từng cộng đồng",
    "Chấm điểm từng người dùng",
    "Xác định buồng theo người dùng",
    "Lập hồ sơ buồng & người dùng",
    "Tính bố cục sơ đồ mạng",
    "Lưu kết quả",
]
STEP_SAVE = len(STEPS) - 1


def compute_pipeline(df, params: dict, on_step=None, on_detail=None, layout_max_nodes: int | None = 2000,
                     topic_fn=None, topic_cache: dict | None = None, use_ai_topics: bool = True,
                     partition_override: dict | None = None, profiles: bool = True, chia: dict | None = None) -> dict:
    """Chạy bước 0 đến 8, trả dict gồm mọi kết quả cần lưu. `params` là tham số hiệu lực (echo_params).
    `chia`: cách chia cộng đồng tuỳ chọn (core/partitioner.py), None là Louvain gốc.
    """
    def step(i):
        if on_step:
            on_step(i)

    def detail(frac, text):
        if on_detail:
            on_detail(text, frac)

    seed = int(params.get("seed", 42))
    chia = pt.chuan_hoa_tuy_chon(chia)
    mode = params.get("che_do_phat_hien", "M2")
    times = {}
    t0 = time.time()

    step(0)
    phat_hien = edir.detect_direction(df, seed=seed)
    df_chuan, huong = edir.normalize_direction(df, params["huong_canh"], phat_hien)
    huong["ghi_chu"] = edir.direction_note(huong)
    if use_ai_topics:
        df_annot, topic_meta = tp.assign_topics_and_phe(df_chuan, params, topic_fn=topic_fn,
                                                        on_progress=detail, cache=topic_cache)
    else:
        df_annot, topic_meta = tp.annotate_basic(df_chuan)
    times["chuan_hoa"] = time.time() - t0

    step(1)
    t = time.time()
    g = gb.build_directed_graph(df_chuan)
    times["do_thi"] = time.time() - t

    step(2)
    t = time.time()
    if partition_override is not None:
        partition = {n: partition_override.get(n, -1) for n in g.nodes()}
        louvain_result = {"ten": "Phân hoạch cho trước", "partition": partition,
                          "so_cong_dong": len(set(partition.values())), "modularity": None, "thoi_gian_giay": 0.0}
    elif chia["kieu"] == "goc" and not chia["chia_nho"]:
        louvain_result = bm.run_louvain(g, seed=seed)
        partition = louvain_result["partition"]
    else:
        louvain_result = pt.chia(df_annot, g, chia, seed=seed, on_detail=detail)
        partition = louvain_result["partition"]
    times["louvain"] = time.time() - t

    step(3)
    t = time.time()
    homology_global = ph.compute_path_homology(g, bien_the=params["bien_the_homology"])
    times["homology"] = time.time() - t

    step(4)
    t = time.time()
    community_metrics = ed.compute_all_community_metrics(g, partition, params)
    khong_nhan = dl.khong_co_nhan(df)
    if khong_nhan:
        community_metrics = ed.them_dong_nhat_chu_de(community_metrics, df_annot, partition)
    thresholds = ed.compute_percentile_thresholds(community_metrics, percentile=params["phan_vi"],
                                                  min_size=params["kich_thuoc_toi_thieu_tinh_nguong"],
                                                  beta1_theo_nguoi=chia["chia_nho"])
    classification_cu = ed.classify_echo_chambers(community_metrics, thresholds)
    times["cong_dong"] = time.time() - t

    step(5)
    t = time.time()
    if mode == "M1":
        user_df = ue.minimal_user_table(g, partition)
        user_thresholds = {}
    else:
        user_df = ue.compute_user_indicators(df_annot, g, partition, params, on_progress=detail)
    times["nguoi_dung"] = time.time() - t

    step(6)
    t = time.time()
    if mode != "M1":
        user_df, user_thresholds = ue.apply_thresholds(user_df, params)
    classification = ed.apply_user_condition(classification_cu, user_df, params)
    classification = ed.assign_community_status(classification, user_df, thresholds, params)
    user_df = ue.assign_labels(user_df, g, partition, classification, params)
    _add_label_counts(classification, user_df)
    times["buong"] = time.time() - t

    step(7)
    t = time.time()
    community_topics, chamber_profiles, signal_profiles = {}, {}, {}
    if profiles:
        from . import chamber_profile as cp
        community_topics = cp.build_community_topics(df_annot, partition, params)
        chamber_profiles = cp.build_chamber_profiles(df_annot, g, partition, classification, user_df,
                                                     thresholds, params, topic_meta=topic_meta,
                                                     community_topics=community_topics, on_progress=detail,
                                                     code_map=ucodec.build_code_map(df, "social"))
        sig = sorted((c for c, v in classification.items() if v.get("trang_thai_cong_dong") == "dau_hieu"),
                     key=lambda c: -classification[c].get("so_thanh_vien", 0))[:int(params.get("toi_da_dau_hieu_ho_so", 10))]
        if sig:
            signal_profiles = cp.build_chamber_profiles(df_annot, g, partition, classification, user_df, thresholds,
                                                        params, topic_meta=topic_meta, community_topics=community_topics,
                                                        code_map=ucodec.build_code_map(df, "social"), only=sig)
    times["ho_so"] = time.time() - t

    step(8)
    t = time.time()
    layout = None
    if layout_max_nodes:
        from . import graph_layout as glayout
        layout = glayout.compute_layout(g, partition, classification, max_nodes=layout_max_nodes)
    times["bo_cuc"] = time.time() - t

    counts = ue.count_labels(user_df)
    n_echo = sum(1 for c in classification.values() if c["la_echo_chamber"])
    n_cu = sum(1 for c in classification.values() if c.get("la_echo_chamber_cu"))
    clean_params = dict(params)
    louvain_summary = {k: v for k, v in louvain_result.items() if k != "partition"}
    summary = {
        "ok": True,
        "graph_stats": gb.graph_basic_stats(g),
        "homology_global": homology_global,
        "so_cong_dong": len(community_metrics),
        "so_echo_chamber": n_echo,
        "so_buong_cu": n_cu,
        "so_dau_hieu": ed.count_status(classification)["dau_hieu"],
        "thresholds": thresholds,
        "louvain": louvain_summary,
        "cach_chia": chia,
        "khong_nhan": khong_nhan,
        "tieu_chi_5": thresholds.get("tieu_chi_5"),
        **counts,
        "huong_canh": huong,
        "params_dung": clean_params,
        "params_hash": ep.params_hash(clean_params),
        "bien_the_homology": params["bien_the_homology"],
        "che_do_phat_hien": mode,
        "so_chu_de": topic_meta.get("so_chu_de", 0),
        "ty_le_xac_dinh_chu_de": topic_meta.get("ty_le_xac_dinh",
                                                1.0 if topic_meta.get("so_chu_de") else 0.0),
        "nguon_chu_de": topic_meta.get("nguon_chu_de"),
        "thoi_gian_giay": {k: round(v, 2) for k, v in times.items()},
    }
    return {
        "graph": g, "partition": partition, "louvain_result": louvain_summary,
        "homology_global": homology_global, "community_metrics": community_metrics,
        "thresholds": thresholds, "classification": classification,
        "df_chuan": df_chuan if huong["da_dao"] else None, "df_annot": df_annot,
        "huong_canh": huong, "user_echo": user_df, "user_thresholds": user_thresholds,
        "params_dung": clean_params, "topic_meta": topic_meta,
        "community_topics": community_topics, "chamber_profiles": chamber_profiles, "signal_profiles": signal_profiles,
        "layout": layout, "summary": summary,
    }


def _add_label_counts(classification: dict, user_df) -> None:
    """Thêm so_loi, so_ria vào từng cộng đồng (dùng cho /api/echo_communities, graph_json)."""
    counts: dict = {}
    if len(user_df):
        for cid, nhan in zip(user_df["community_id"].tolist(), user_df["nhan"].tolist()):
            c = counts.setdefault(cid, {"loi": 0, "ria": 0})
            if nhan in c:
                c[nhan] += 1
    for cid, c in classification.items():
        c["so_loi"] = counts.get(cid, {}).get("loi", 0)
        c["so_ria"] = counts.get(cid, {}).get("ria", 0)


def run_headless(df, params: dict | None = None, seed: int = 42, partition_override: dict | None = None,
                 profiles: bool = False, chia: dict | None = None) -> dict:
    """Pipeline không cần phiên Flask (bộ kiểm chứng). Không bố cục, không phân loại chủ đề bằng AI."""
    p = ep.get_params({**(params or {}), "seed": seed})
    return compute_pipeline(df, p, layout_max_nodes=None, use_ai_topics=False,
                            partition_override=partition_override, profiles=profiles, chia=chia)


def detect_on_partition(df_annot, g, partition: dict, params: dict, on_detail=None) -> dict:
    """Bước 5–7 của pipeline (5 điều kiện nhóm → chỉ số người dùng → điều kiện 6 & nhãn) trên một cách
    chia cộng đồng cho trước, dùng lại df_annot/đồ thị/tham số của phiên. Dùng cho trang So sánh thuật toán
    để thay riêng bước "Phân cụm cộng đồng" mà giữ nguyên mọi bước còn lại."""
    def detail(frac, text):
        if on_detail:
            on_detail(text, frac)

    mode = params.get("che_do_phat_hien", "M2")
    partition = {n: partition.get(n, -1) for n in g.nodes()}
    metrics = ed.compute_all_community_metrics(g, partition, params)
    if dl.khong_co_nhan(df_annot):
        metrics = ed.them_dong_nhat_chu_de(metrics, df_annot, partition)
    thresholds = ed.compute_percentile_thresholds(metrics, percentile=params["phan_vi"],
                                                  min_size=params["kich_thuoc_toi_thieu_tinh_nguong"])
    cls_cu = ed.classify_echo_chambers(metrics, thresholds)
    if mode == "M1":
        user_df = ue.minimal_user_table(g, partition)
    else:
        user_df = ue.compute_user_indicators(df_annot, g, partition, params, on_progress=detail)
        user_df, _ = ue.apply_thresholds(user_df, params)
    cls = ed.apply_user_condition(cls_cu, user_df, params)
    cls = ed.assign_community_status(cls, user_df, thresholds, params)
    user_df = ue.assign_labels(user_df, g, partition, cls, params)
    _add_label_counts(cls, user_df)
    return {"classification": cls, "thresholds": thresholds, "user_df": user_df, "partition": partition}
