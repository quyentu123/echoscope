"""
user_codec.py
================
Mã hoá ID người dùng thật thành mã số dễ nhớ, dễ kiểm tra (vd: U0001, U0002...)
dùng thống nhất ở cả 2 nơi: bảng xem dữ liệu (Data Explorer) và sơ đồ mạng
(đồ thị vis-network) — để người xem có thể đối chiếu qua lại giữa 2 nơi mà
mã số trỏ đúng về cùng 1 người.

Quy tắc gán mã: theo đúng THỨ tự xuất hiện ĐẦU tiên khi duyệt dữ liệu, dùng
Chính xác cùng thứ tự duyệt mà graph_builder.build_directed_graph() dùng khi
thêm node vào đồ thị (duyệt từng dòng, thêm source rồi target) — để mã số ở
bảng dữ liệu và ở sơ đồ đồ thị luôn khớp nhau.
"""

from __future__ import annotations
import pandas as pd


_CACHE: dict = {"df": None, "n": None, "map": None}


def build_code_map(df: pd.DataFrame, dataset_type: str) -> dict:
    """Trả về {id_that: ma_hoa}, thứ tự gán mã theo thứ tự xuất hiện đầu tiên.
    Nhớ kết quả cho đúng DataFrame vừa tính (dataset 1 triệu dòng mất ~1 giây mỗi lần;
    nhiều API gọi hàm này liên tục). Không được sửa dict trả về."""
    if _CACHE["df"] is df and _CACHE["n"] == len(df):
        return _CACHE["map"]
    m = _build_code_map(df)
    _CACHE.update(df=df, n=len(df), map=m)
    return m


def _build_code_map(df: pd.DataFrame) -> dict:
    order = []
    seen = set()

    for src, tgt in zip(df["source"], df["target"]):
        if src not in seen:
            seen.add(src)
            order.append(src)
        if tgt not in seen:
            seen.add(tgt)
            order.append(tgt)

    return {orig: f"U{idx + 1:04d}" for idx, orig in enumerate(order)}


def apply_code_map_to_dataframe(df: pd.DataFrame, dataset_type: str, code_map: dict) -> pd.DataFrame:
    """Trả về bản sao DataFrame với cột định danh người dùng đã thay bằng mã số."""
    out = df.copy()
    out["source"] = out["source"].map(lambda x: code_map.get(x, x))
    out["target"] = out["target"].map(lambda x: code_map.get(x, x))
    return out


def code_map_table(code_map: dict) -> list:
    """Chuyển {id_that: ma} thành list [{"ma":.., "id_that":..}] đã sắp theo mã, tiện trả JSON."""
    rows = [{"ma": v, "id_that": k} for k, v in code_map.items()]
    rows.sort(key=lambda r: r["ma"])
    return rows
