"""
user_profile.py
===============
Hồ sơ hành vi của một người dùng: chủ đề, phe thường tương tác, độ nhất quán theo chủ đề, nguồn thường xuyên, vai trò,
độ cởi mở. Mọi giá trị suy từ tương tác quan sát được, không phải khảo sát.

Cạnh u → v là u tương tác với nội dung của v. "Nguồn của u" là hàng xóm ra, "khán giả của u" là hàng xóm vào.
"""

from __future__ import annotations

from collections import Counter

import numpy as np


def _code(code_map, v):
    return (code_map or {}).get(v, str(v))


def _num(v):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if f != f else round(f, 4)


def build_user_profile(u, df_annot, g, partition, user_df, params, classification=None, code_map=None,
                       flow_index=None) -> dict:
    classification = classification or {}
    rec = user_df.loc[u].to_dict() if u in user_df.index else {}
    rec = {k: (None if isinstance(v, float) and v != v else v) for k, v in rec.items()}
    if flow_index is not None:
        idx = flow_index["theo_nguoi"].get(u, [])
        rows = df_annot.iloc[idx]
    else:
        rows = df_annot[df_annot["source"] == u]
    rows = rows[rows["source"] != rows["target"]]
    n = int(rec.get("n_tuong_tac", len(rows)) or 0)
    cu = partition.get(u)
    tc = Counter(rows["chu_de_dong"].dropna()) if "chu_de_dong" in rows.columns else Counter()
    tot = sum(tc.values())
    chu_de = [{"ten": t, "n": int(c), "ty_le": round(c / tot, 4)}
              for t, c in sorted(tc.items(), key=lambda kv: (-kv[1], str(kv[0])))]
    lp, phe = rec.get("loai_phe"), rec.get("phe_chu")
    phe_chu = ({"loai_phe": lp, "phe": phe, "n": int(rec.get("n_phe_chu") or 0),
                "n_tong": int(rec.get("n_phe_tong") or 0)} if phe is not None else None)
    nhat_quan = []
    if phe is not None and "chu_de_dong" in rows.columns:
        sub = rows[(rows["loai_phe"] == lp) & rows["phe"].notna() & rows["chu_de_dong"].notna()]
        for t, grp in sub.groupby("chu_de_dong", sort=False):
            k = len(grp)
            cung = int((grp["phe"] == phe).sum())
            nhat_quan.append({"chu_de": t, "ty_le_cung_phe": round((cung + 1) / (k + 2), 4), "n": k,
                              "do_tin_cay": round(1 - 1 / (1 + k / 5), 4)})
        nhat_quan.sort(key=lambda x: (-x["n"], str(x["chu_de"])))
    nguon = []
    if u in g:
        outs = sorted(((v, d.get("weight", 1)) for v, d in g[u].items() if v != u), key=lambda kv: (-kv[1], str(kv[0])))
        la_buong_u = bool(classification.get(cu, {}).get("la_echo_chamber"))
        for v, w in outs[:5]:
            nguon.append({"node": v, "hien_thi": _code(code_map, v), "so_lan": int(w),
                          "cung_buong": bool(la_buong_u and partition.get(v) == cu)})
    n_nguon = int(rec.get("n_nguon") or 0)
    n_khan_gia = int(rec.get("n_khan_gia") or 0)
    ds = []
    is_author = False
    if u in g and g.in_degree(u):
        src_pairs = None
        for _, _, d in g.in_edges(u, data=True):
            for ev in d.get("events") or []:
                if src_pairs is None:
                    src_pairs = set(zip(df_annot["event_id"], df_annot["source"]))
                if (ev, u) not in src_pairs:
                    is_author = True
                    break
            if is_author:
                break
    if is_author and len(user_df):
        p90 = float(np.percentile(user_df["n_khan_gia"].astype(float), 90))
        if n_khan_gia >= p90 and n_khan_gia > 0:
            ds.append("khoi_phat")
    if n_khan_gia / max(1, n_nguon) > 1.5:
        ds.append("khuech_dai")
    if u in g:
        other = {partition.get(v) for v in g.successors(u) if v != u} - {cu}
        if len(other) >= 3:
            ds.append("cau_noi")
    if not ds:
        ds = ["tiep_nhan"]
    n_trai = int(rec.get("n_trai") or 0)
    n_phe_tong = int(rec.get("n_phe_tong") or 0)
    hoat_dong = float((user_df["n_tuong_tac"] <= n).mean()) if len(user_df) else 0.0
    return {
        "node": u, "hien_thi": _code(code_map, u), "nhan": rec.get("nhan"), "community_id": cu,
        "n_tuong_tac": n, "chu_de": chu_de, "phe_chu": phe_chu, "nhat_quan_theo_chu_de": nhat_quan,
        "nguon_thuong_xuyen": nguon, "vai_tro": ds[0], "vai_tro_ds": ds,
        "do_coi_mo": round((n_trai + 1) / (n_phe_tong + 2), 4) if phe is not None else None,
        "muc_hoat_dong": round(hoat_dong, 4),
        "co_lap": {"cong_dong_khac": _num(rec.get("P2")), "tin_trai_chieu": _num(rec.get("P3")),
                   "chu_de_khac": _num(rec.get("P4"))},
        "dem_cho_cau": {"n_bo_qua": int(rec.get("P2_n_kha_di") or 0) - int(rec.get("P2_n_thuc_te") or 0),
                        "n_thuc_te": int(rec.get("P2_n_thuc_te") or 0), "n_kha_di": int(rec.get("P2_n_kha_di") or 0),
                        "n_trai": n_trai, "n_phe_tong": n_phe_tong, "n_chu_de": int(rec.get("n_chu_de") or 0)},
    }


def summary_context(u, rec: dict, profile: dict, flow: dict, g, labels: dict, params: dict,
                    hien_thi: str) -> dict:
    """ctx cho explain_text.compose_user_summary từ bảng chỉ số + hồ sơ + luồng."""
    rec = {k: (None if isinstance(v, float) and v != v else v) for k, v in rec.items()}
    chuoi = None
    for item in (flow or {}).get("duong_vao", []):
        if item.get("chuoi_thong_tin"):
            chuoi = " → ".join(x["hien_thi"] for x in item["chuoi_thong_tin"])
            break
    vong = (flow or {}).get("vong_qua_u") or []
    nb = ((set(g.successors(u)) | set(g.predecessors(u))) - {u}) if u in g else set()
    dem = profile.get("dem_cho_cau", {})
    n_pt = dem.get("n_phe_tong") or 0
    return {
        "hien_thi": hien_thi, "nhan": rec.get("nhan"), "community_id": rec.get("community_id"),
        "n_tuong_tac": int(rec.get("n_tuong_tac") or 0),
        "chu_de_chinh": rec.get("chu_de_chinh"), "n_chu_de_chinh": int(rec.get("n_chu_de_chinh") or 0),
        "phe_chu": rec.get("phe_chu"), "loai_phe": rec.get("loai_phe"), "n_phe_chu": int(rec.get("n_phe_chu") or 0),
        "P2": _num(rec.get("P2")), "P2_n_bo_qua": dem.get("n_bo_qua", 0),
        "P2_co_lap_cau_truc": bool(rec.get("co_lap_cau_truc")),
        "P3": _num(rec.get("P3")), "n_trai": dem.get("n_trai", 0), "n_phe_tong": n_pt,
        "P4": _num(rec.get("P4")), "n_chu_de": dem.get("n_chu_de", 0), "ban_kinh": int(params.get("ban_kinh_P2", 2)),
        "chuoi": chuoi, "n_vong": len(vong), "min_lap": min((v["so_lan_lap"] for v in vong), default=None),
        "n_hang_xom": len(nb), "n_hang_xom_loi": sum(1 for v in nb if labels.get(v) == "loi"),
        "n_cd_thuc_te": dem.get("n_thuc_te"), "ty_le_trai": (dem.get("n_trai", 0) / n_pt) if n_pt else None,
    }
