"""
Rút gọn dữ liệu lớn nhưng giữ cấu trúc vòng lan truyền.

Không bỏ dòng ngẫu nhiên vì sẽ làm đứt vòng thông tin (β₁ giảm, buồng thật có thể biến mất). Ba cách rút gọn:
- thoi_gian : giữ các dòng mới nhất theo cột timestamp.
- su_kien   : giữ trọn các sự kiện (event_id) lớn nhất cho tới khi đủ số dòng.
- snowball  : bắt đầu từ người hoạt động nhiều nhất rồi lan sang hàng xóm, giữ mọi dòng có cả hai đầu thuộc tập
              đã chọn.

Ước tính thời gian dựa trên số đo thử: 200.000 dòng khoảng 43 giây và 650 MB, 1.000.000 dòng khoảng 228 giây và
2.040 MB.
"""
from __future__ import annotations

import heapq

import numpy as np
import pandas as pd

NGUONG_CANH_BAO = 500_000
MAC_DINH_SO_DONG = 300_000
SO_DONG_TOI_THIEU = 10_000

PHUONG_PHAP = {
    "thoi_gian": ("Theo thời gian",
                  "Giữ các dòng mới nhất theo cột thời gian (timestamp)."),
    "su_kien": ("Theo sự kiện",
                "Giữ trọn các sự kiện/tin lan truyền lớn nhất, mỗi sự kiện lấy đủ mọi dòng."),
    "snowball": ("Theo vùng mạng (snowball)",
                 "Bắt đầu từ người hoạt động nhiều nhất rồi lan sang hàng xóm, giữ nguyên các cụm và vòng lan truyền."),
}


def _so(x) -> str:
    return f"{int(x):,}".replace(",", ".")


HE_SO_GIAY, HE_SO_RAM_MB, RAM_NEN_MB = 0.2, 3.0, 400


def uoc_tinh(so_dong: int) -> dict:
    """Ước tính thời gian chạy phân tích (giây) và RAM cao nhất (MB) — tuyến tính theo số dòng."""
    k = max(0, int(so_dong)) / 1000.0
    return {"giay": int(round(5 + HE_SO_GIAY * k)), "ram_mb": int(round(RAM_NEN_MB + HE_SO_RAM_MB * k))}


def ram_trong_mb() -> int | None:
    """RAM còn trống của máy (MB); None nếu không đo được (thiếu psutil)."""
    try:
        import psutil
        return int(psutil.virtual_memory().available // 2**20)
    except Exception:
        return None


def _timestamp_kind(df: pd.DataFrame) -> str | None:
    """'so_thu_tu' khi cột timestamp chỉ là số thứ tự (vd MC-Fake: 0, 1, 2… trong từng sự kiện) —
    to_datetime() đọc nó thành mili-giây sau 1970 nên "mới nhất" trở thành vô nghĩa."""
    if "timestamp" not in df.columns:
        return None
    num = pd.to_numeric(df["timestamp"], errors="coerce")
    if num.notna().mean() >= 0.5:
        mx = num.max()
        return "so_thu_tu" if mx < 1e8 else ("ms" if mx > 1e11 else "s")
    return "ngay_gio"


def _timestamp(df: pd.DataFrame):
    kind = _timestamp_kind(df)
    if kind in (None, "so_thu_tu"):
        return None
    if kind in ("s", "ms"):
        ts = pd.to_datetime(pd.to_numeric(df["timestamp"], errors="coerce"), unit=kind, errors="coerce", utc=True)
    else:
        ts = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    if ts.notna().mean() < 0.5:
        return None
    return ts


def phuong_phap_kha_dung(df: pd.DataFrame) -> list[dict]:
    out = []
    for ma, (ten, mo_ta) in PHUONG_PHAP.items():
        ok, ly_do = True, None
        if ma == "thoi_gian" and _timestamp(df) is None:
            ok, ly_do = False, ("Cột thời gian chỉ là số thứ tự (0, 1, 2…), không phải ngày giờ."
                                if _timestamp_kind(df) == "so_thu_tu" else "Bộ dữ liệu không có cột thời gian đọc được.")
        if ma == "su_kien":
            if "event_id" not in df.columns:
                ok, ly_do = False, "Bộ dữ liệu không có cột sự kiện (event_id)."
            elif df["event_id"].nunique() > 0.9 * len(df):
                ok, ly_do = False, "Gần như mỗi dòng là một sự kiện riêng (event_id tự sinh) — cắt theo sự kiện không có ý nghĩa."
        out.append({"ma": ma, "ten": ten, "mo_ta": mo_ta, "kha_dung": ok, "ly_do": ly_do})
    return out


def _theo_thoi_gian(df: pd.DataFrame, n: int):
    ts = _timestamp(df)
    order = np.argsort(-ts.fillna(pd.Timestamp.min.tz_localize("UTC")).astype("int64").to_numpy(), kind="stable")
    keep = np.sort(order[:n])
    kept_ts = ts.iloc[keep].dropna()
    mo_ta = (f"Giữ {_so(len(keep))} dòng mới nhất, từ {kept_ts.min():%d/%m/%Y} đến {kept_ts.max():%d/%m/%Y}."
             if len(kept_ts) else f"Giữ {_so(len(keep))} dòng mới nhất.")
    return keep, mo_ta


def _theo_su_kien(df: pd.DataFrame, n: int):
    ev = df["event_id"].astype(str).to_numpy()
    codes, uniq = pd.factorize(ev)
    sizes = np.bincount(codes)
    order = np.argsort(-sizes, kind="stable")
    chosen, total = [], 0
    for c in order:
        s = int(sizes[c])
        if total + s <= n:
            chosen.append(c)
            total += s
        if total >= n * 0.98:
            break
    if not chosen:
        c = int(order[0])
        keep = np.flatnonzero(codes == c)[:n]
        return keep, f"Sự kiện lớn nhất đã vượt {_so(n)} dòng — chỉ giữ {_so(len(keep))} dòng đầu của sự kiện này."
    mask = np.isin(codes, np.array(chosen))
    keep = np.flatnonzero(mask)
    return keep, f"Giữ trọn {_so(len(chosen))}/{_so(len(uniq))} sự kiện lớn nhất ({_so(len(keep))} dòng)."


def _snowball(df: pd.DataFrame, n: int):
    src = df["source"].astype(str).to_numpy()
    tgt = df["target"].astype(str).to_numpy()
    codes, uniq = pd.factorize(np.concatenate([src, tgt]))
    m = len(src)
    s, t = codes[:m], codes[m:]
    nu = len(uniq)
    hoat_dong = np.bincount(s, minlength=nu) + np.bincount(t, minlength=nu)
    ends = np.concatenate([s, t])
    rows = np.concatenate([np.arange(m), np.arange(m)])
    order = np.argsort(ends, kind="stable")
    ends, rows = ends[order], rows[order]
    start = np.searchsorted(ends, np.arange(nu + 1))

    tu_lap = np.bincount(s[s == t], minlength=nu)
    kept = np.zeros(nu, dtype=bool)
    da_xep = np.zeros(nu, dtype=bool)
    so_dong = 0
    heap: list = []
    seeds = iter(np.argsort(-hoat_dong, kind="stable"))
    so_hat_giong = 0
    while so_dong < n:
        if not heap:
            u = next((x for x in seeds if not kept[x]), None)
            if u is None:
                break
            so_hat_giong += 1
            heapq.heappush(heap, (-int(hoat_dong[u]), int(u)))
            da_xep[u] = True
        _, u = heapq.heappop(heap)
        if kept[u]:
            continue
        kept[u] = True
        so_dong += int(tu_lap[u])
        for r in rows[start[u]:start[u + 1]]:
            a, b = s[r], t[r]
            if a == b:
                continue
            v = b if a == u else a
            if kept[v]:
                so_dong += 1
            elif not da_xep[v]:
                da_xep[v] = True
                heapq.heappush(heap, (-int(hoat_dong[v]), int(v)))
    keep = np.flatnonzero(kept[s] & kept[t])
    return keep, (f"Giữ {_so(int(kept.sum()))}/{_so(nu)} người dùng quanh {so_hat_giong} điểm xuất phát "
                  f"hoạt động mạnh nhất ({_so(len(keep))} dòng).")


def rut_gon(df: pd.DataFrame, phuong_phap: str, so_dong: int) -> tuple[pd.DataFrame, dict]:
    """Trả (dataset đã rút gọn, thông tin). Ném ValueError khi tham số không hợp lệ."""
    n0 = len(df)
    if phuong_phap not in PHUONG_PHAP:
        raise ValueError("Cách rút gọn không hợp lệ.")
    so_dong = int(so_dong)
    if so_dong < SO_DONG_TOI_THIEU:
        raise ValueError(f"Số dòng sau rút gọn phải từ {_so(SO_DONG_TOI_THIEU)} trở lên.")
    if so_dong >= n0:
        raise ValueError(f"Số dòng sau rút gọn phải nhỏ hơn số dòng hiện có ({_so(n0)}).")
    kd = {p["ma"]: p for p in phuong_phap_kha_dung(df)}[phuong_phap]
    if not kd["kha_dung"]:
        raise ValueError(kd["ly_do"])
    d = df.reset_index(drop=True)
    fn = {"thoi_gian": _theo_thoi_gian, "su_kien": _theo_su_kien, "snowball": _snowball}[phuong_phap]
    keep, mo_ta = fn(d, so_dong)
    out = d.iloc[keep].reset_index(drop=True)
    def users(x):
        return int(len(set(x["source"].astype(str)) | set(x["target"].astype(str))))
    info = {"phuong_phap": phuong_phap, "ten_phuong_phap": PHUONG_PHAP[phuong_phap][0], "mo_ta": mo_ta,
            "so_dong_truoc": n0, "so_dong_sau": int(len(out)),
            "so_nguoi_dung_truoc": users(d), "so_nguoi_dung_sau": users(out),
            "uoc_tinh_sau": uoc_tinh(len(out))}
    return out, info
