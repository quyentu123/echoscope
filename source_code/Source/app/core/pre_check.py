"""
pre_check.py
============
Xem nhanh bộ dữ liệu trước khi phân tích, chỉ mất vài giây.

1. Có vòng tương tác khép kín hay không. Buồng ở chế độ M2 cần ít nhất một thành viên có P5 = 1, tức nằm trong thành phần
   liên thông mạnh từ 3 người. Cả mạng không có thành phần nào như vậy thì chắc chắn không có buồng.
2. Ước tính thời gian. Bước chia cộng đồng chiếm phần lớn thời gian và phụ thuộc số người trong "lõi" (còn từ 2 liên kết sau
   khi bỏ dần người chỉ có 1 liên kết), không phụ thuộc số dòng.

Hệ số thời gian đo trên một máy 2 nhân nên chỉ là ước tính. `he_so_may` tự điều chỉnh theo các lần chạy thật
(data/pipeline_timing.json).
"""

from __future__ import annotations

import json
import os
import statistics

import numpy as np
import pandas as pd

from . import partitioner as pt

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")
TIMING_PATH = os.path.join(DATA_DIR, "pipeline_timing.json")
NGUONG_DE_XUAT_GIAY = 60
NHO_NHAT_CHU_DE = 0.02


def dac_trung(df: pd.DataFrame) -> dict:
    """Số dòng, người, liên kết, người trong lõi, người trên vòng khép kín."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    m = len(df)
    ma, ds = pd.factorize(pd.concat([df["source"], df["target"]], ignore_index=True))
    n = len(ds)
    s, t = ma[:m], ma[m:]
    k = (s != t) & (s >= 0) & (t >= 0)
    s, t = s[k], t[k]
    if not len(s):
        return {"so_dong": m, "so_nguoi": n, "so_lien_ket": 0, "so_nguoi_loi": 0, "so_nguoi_tren_vong": 0}
    _, scc = connected_components(coo_matrix((np.ones(len(s), dtype=np.int8), (s, t)), shape=(n, n)),
                                  directed=True, connection="strong")
    co = np.bincount(scc)
    a, b = np.minimum(s, t).astype(np.int64), np.maximum(s, t)
    e = np.unique(a * n + b)
    a, b = e // n, e % n
    so_lk = len(e)
    return {"so_dong": m, "so_nguoi": n, "so_lien_ket": so_lk, "so_nguoi_loi": pt._nguoi_loi(a, b, n),
            "so_nguoi_tren_vong": int(co[co >= 3].sum())}


def _nen(d: dict) -> float:
    """Giây cho mọi bước trừ chia cộng đồng (máy chuẩn)."""
    k = d["so_dong"] / 1000
    day = d["so_lien_ket"] / max(1, d["so_nguoi"]) > 10
    return 1 + 0.12 * k + (1.0 * k if day else 0.0)


def giay_chuan(d: dict, kieu: str = "goc", co_igraph: bool = True) -> float:
    cham = pt.giay_louvain_goc(d["so_lien_ket"], d["so_nguoi_loi"])
    if kieu == "goc" or not co_igraph:
        return _nen(d) + cham
    chia = cham if cham <= pt.GIAY_DUNG_GOC else cham * 0.09
    return _nen(d) + chia + (0.02 * d["so_dong"] / 1000 if kieu == "chu_de" else 0)


def _doc() -> list:
    try:
        with open(TIMING_PATH, encoding="utf-8") as f:
            x = json.load(f)
        return [float(v) for v in x if 0 < float(v) < 1000] if isinstance(x, list) else []
    except (OSError, ValueError, TypeError):
        return []


def ghi_lan_chay(giay_that: float, giay_du_tinh: float) -> None:
    """Nhớ tỉ lệ thật / dự tính của các lần chạy đủ dài (dưới 5 giây thì sai số quá lớn)."""
    if giay_that < 5 or giay_du_tinh <= 0:
        return
    x = (_doc() + [round(giay_that / giay_du_tinh, 3)])[-8:]
    try:
        os.makedirs(os.path.dirname(TIMING_PATH), exist_ok=True)
        with open(TIMING_PATH, "w", encoding="utf-8") as f:
            json.dump(x, f)
    except OSError:
        pass


def uoc_tinh(d: dict, kieu: str = "goc", co_igraph: bool = True) -> dict:
    """{'tu', 'den' (giây), 'da_hoc'} — khoảng thời gian; máy chưa chạy lần nào thì để khoảng rộng."""
    lan = _doc()
    g = giay_chuan(d, kieu, co_igraph)
    if lan:
        h = statistics.median(lan)
        return {"tu": round(g * h * 0.7), "den": max(1, round(g * h * 1.5)), "da_hoc": True}
    return {"tu": round(g * 0.8), "den": max(1, round(g * 3)), "da_hoc": False}


def chu_de_co_san(df: pd.DataFrame, so_toi_da: int = 12) -> list | None:
    """[{ten, so_dong}] nếu dữ liệu đã có cột chủ đề, None nếu phải để AI gán khi chạy."""
    from .topic_profile import _existing_topic
    s = _existing_topic(df)
    if s is None or s.notna().mean() < 0.5:
        return None
    return [{"ten": str(k), "so_dong": int(v)} for k, v in s.dropna().value_counts().head(so_toi_da).items()]


def ke_hoach(df: pd.DataFrame, params: dict, d: dict | None = None) -> dict:
    """Những gì giao diện cần hỏi trước khi chạy."""
    d = d or dac_trung(df)
    che_do = params.get("che_do_phat_hien", "M2")
    ig = pt.co_igraph()
    cd = chu_de_co_san(df)
    co_noi_dung = "content" in df.columns and "event_id" in df.columns and bool(df["content"].notna().any())
    lon = [x for x in (cd or []) if x["so_dong"] >= NHO_NHAT_CHU_DE * d["so_dong"]]
    chia_duoc = len(lon) >= 2 if cd is not None else co_noi_dung
    thuong = uoc_tinh(d)
    return {
        "dac_trung": d,
        "chac_chan_khong_buong": che_do == "M2" and d["so_nguoi_tren_vong"] == 0,
        "lau": (thuong["tu"] + thuong["den"]) / 2 >= NGUONG_DE_XUAT_GIAY,
        "nhanh_hon": uoc_tinh(d, "chu_de" if chia_duoc else "nhanh", ig)["den"] < 0.7 * thuong["den"],
        "de_xuat": "chu_de" if chia_duoc else "nhanh",
        "chu_de": cd, "chu_de_do_ai": cd is None and co_noi_dung,
        "uoc_tinh": {"goc": thuong, "nhanh": uoc_tinh(d, "nhanh", ig), "chu_de": uoc_tinh(d, "chu_de", ig)},
        "co_igraph": ig,
    }
