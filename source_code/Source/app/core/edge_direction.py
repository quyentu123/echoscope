"""
edge_direction.py
=================
Phát hiện và chuẩn hoá hướng cạnh.

Quy ước: cạnh u → v là u tương tác (retweet, reply, mention) với nội dung của v, thông tin chảy từ v sang u.

Theo quy ước này, trong một cây lan truyền người retweet thường có bậc vào 0 (nhiều người), còn tác giả gốc có bậc ra 0
(ít người). Dữ liệu ghi ngược thì tỉ lệ đảo lại, `normalize_direction(..., "auto")` sẽ đảo cột khi phát hiện.
"""

from __future__ import annotations

import pandas as pd

MIN_NODES = 4
MIN_ROWS = 3
MIN_VOTES = 20
MIN_AGREE = 0.70


def detect_direction(df: pd.DataFrame, toi_da_su_kien: int = 2000, seed: int = 42) -> dict:
    """Bỏ phiếu theo từng sự kiện: nhiều nút bậc vào 0 ⇒ actor_to_author."""
    votes = {"actor_to_author": 0, "author_to_actor": 0}
    out = {"huong": "khong_ro", "so_su_kien_xet": 0, "so_phieu": votes, "ty_le_dong_y": 0.0}
    if df is None or df.empty or "event_id" not in df.columns:
        return out
    sub = df[["source", "target", "event_id"]].copy()
    sub = sub[sub["source"] != sub["target"]]
    sizes = sub.groupby("event_id", sort=False).size()
    events = sizes[sizes >= MIN_ROWS].index
    if len(events) > toi_da_su_kien:
        events = pd.Series(events).sample(n=toi_da_su_kien, random_state=seed).values
    sub = sub[sub["event_id"].isin(set(events))].drop_duplicates(["event_id", "source", "target"])
    so_xet = 0
    for _, grp in sub.groupby("event_id", sort=False):
        srcs = set(grp["source"])
        tgts = set(grp["target"])
        nodes = srcs | tgts
        if len(nodes) < MIN_NODES:
            continue
        so_xet += 1
        n_vao0 = len(nodes - tgts)
        n_ra0 = len(nodes - srcs)
        if n_vao0 >= 2 * n_ra0 and n_vao0 > 0:
            votes["actor_to_author"] += 1
        elif n_ra0 >= 2 * n_vao0 and n_ra0 > 0:
            votes["author_to_actor"] += 1
    total = votes["actor_to_author"] + votes["author_to_actor"]
    out["so_su_kien_xet"] = so_xet
    if total:
        best = max(votes, key=votes.get)
        agree = votes[best] / total
        out["ty_le_dong_y"] = round(agree, 4)
        if total >= MIN_VOTES and agree >= MIN_AGREE:
            out["huong"] = best
    return out


def _swap(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["source"], d["target"] = df["target"].values, df["source"].values
    if "source_stance" in d.columns and "target_stance" in d.columns:
        d["source_stance"], d["target_stance"] = df["target_stance"].values, df["source_stance"].values
    elif "source_stance" in d.columns:
        d = d.rename(columns={"source_stance": "target_stance"})
    elif "target_stance" in d.columns:
        d = d.rename(columns={"target_stance": "source_stance"})
    return d


def normalize_direction(df: pd.DataFrame, che_do: str = "auto",
                        ket_qua_phat_hien: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Trả (df_chuan, info). Không sửa df đầu vào; trả chính df khi không đảo."""
    if che_do not in ("auto", "giu", "dao"):
        raise ValueError(f"che_do hướng cạnh không hợp lệ: {che_do!r}")
    if ket_qua_phat_hien is None and che_do == "auto":
        ket_qua_phat_hien = detect_direction(df)
    huong_goc = (ket_qua_phat_hien or {}).get("huong", "khong_ro")
    dao = che_do == "dao" or (che_do == "auto" and huong_goc == "author_to_actor")
    info = {"huong_goc": huong_goc, "da_dao": dao, "che_do": che_do,
            "ket_qua_phat_hien": ket_qua_phat_hien or {}}
    return (_swap(df) if dao else df), info


def direction_note(info: dict) -> str | None:
    """Một câu cảnh báo cho giao diện (None nếu không cần)."""
    if not info:
        return None
    kq = info.get("ket_qua_phat_hien") or {}
    phieu = kq.get("so_phieu") or {}
    n = phieu.get("actor_to_author", 0) + phieu.get("author_to_actor", 0)
    if info.get("da_dao"):
        if info.get("che_do") == "dao":
            return "Đã đảo hướng cạnh theo tham số (nguồn ↔ đích)."
        return (f"Đã đảo hướng cạnh: {phieu.get('author_to_actor', 0)}/{n} sự kiện cho thấy dữ liệu ghi "
                f"tác giả → người tương tác.")
    if info.get("che_do") == "auto" and info.get("huong_goc") == "khong_ro":
        return (f"Không xác định được hướng cạnh ({kq.get('so_su_kien_xet', 0)} sự kiện đủ cỡ, {n} phiếu); "
                f"giả định nguồn tương tác với nội dung của đích.")
    return None
