"""
column_mapper.py
================
Xử lý file thiếu cột bắt buộc (bước "Điều chỉnh cột dữ liệu").

1. Đọc file thô, liệt kê cột đang có và vài dòng mẫu.
2. Mỗi cột thiếu được ánh xạ từ một cột có sẵn, hoặc để hệ thống tự sinh.
3. Cột tự sinh được đánh dấu is_auto_generated=True để không nhầm với dữ liệu thật.

source và target phải ánh xạ từ cột có sẵn, vì tự sinh sẽ làm sai cấu trúc đồ thị.

Các cột có thể tự sinh (cách đầu tiên là mặc định):
  relation  -> "constant"    một giá trị cố định (mặc định "interact")
  event_id  -> "row_index"   đánh số AUTO_E00001, AUTO_E00002...
  label     -> "khong_nhan"  ghi là không có nhãn thật/giả
               "constant"    cố định "fake" hoặc "real", khi cả file cùng một loại tin
  timestamp -> "row_index"   số thứ tự 0, 1, 2...

Seed cố định bằng 99 để kết quả lặp lại được.
"""

from __future__ import annotations
import os
import json
import numpy as np
import pandas as pd

from . import data_loader as dl

NOT_AUTOFILLABLE = {
    "social": {"source", "target"},
}

DEFAULT_STRATEGY = {
    "social": {
        "relation": "constant",
        "event_id": "row_index",
        "label": "khong_nhan",
        "timestamp": "row_index",
    },
}

STRATEGY_CHOICES = {
    "social": {
        "relation": ["constant"],
        "event_id": ["row_index"],
        "label": ["khong_nhan", "constant"],
        "timestamp": ["row_index"],
    },
}

DEFAULT_PARAMS = {
    "social": {
        "relation": {"value": "interact"},
        "event_id": {},
        "label": {},
        "timestamp": {},
    },
}

MAPPING_QUALITY_RULES = {
    "source":   {"canh_bao_neu_ty_le_duy_nhat_tren": 0.9,  "muc_do": "nghiem_trong"},
    "target":   {"canh_bao_neu_ty_le_duy_nhat_tren": 0.9,  "muc_do": "nghiem_trong"},
    "label":    {"canh_bao_neu_ty_le_duy_nhat_tren": 0.5,  "canh_bao_neu_so_luong_tren": 10, "muc_do": "nghiem_trong"},
    "relation": {"canh_bao_neu_ty_le_duy_nhat_tren": 0.5,  "canh_bao_neu_so_luong_tren": 50, "muc_do": "vua"},
    "event_id": {"canh_bao_neu_ty_le_duy_nhat_tren": 0.98, "muc_do": "nhe"},
}

MAX_ROWS_FOR_MAPPING_QUALITY = 200_000


def read_raw(path: str, nrows: int | None = None) -> pd.DataFrame:
    """Đọc file thô không validate cột bắt buộc — chỉ để xem trước / ánh xạ.
    nrows: chỉ đọc vài dòng đầu (csv/tsv) khi chỉ cần biết tên cột."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".csv", ".tsv"):
        df = pd.read_csv(path, nrows=nrows, **dl.nhan_dau_phan_cach(path))
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    elif ext == ".json":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict) and "records" in raw:
            raw = raw["records"]
        df = pd.DataFrame(raw)
    else:
        raise ValueError(
            f"Đuôi tệp '{ext}' chưa hỗ trợ xem trước/ánh xạ cột. "
            f"Hỗ trợ: {dl.supported_extensions()}."
        )
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def missing_required_columns(df: pd.DataFrame, dataset_type: str) -> list:
    required = dl.REQUIRED_COLUMNS.get(dataset_type, set())
    return sorted(required - set(df.columns))


COLUMN_DESCRIPTIONS = {
    "social": {
        "source": "tài khoản gửi tương tác (người share/reply/quote)",
        "target": "tài khoản nhận tương tác (thường là tác giả gốc)",
        "relation": "loại tương tác: chia sẻ, trả lời, trích dẫn...",
        "event_id": "mã tin/sự kiện đang lan truyền",
        "label": "nhãn thật/giả của tin (fake/real)",
        "timestamp": "thời điểm tương tác",
        "content": "nội dung/tiêu đề bài viết",
    },
}

_SOURCE_HINTS = {
    "source": ["source", "from", "sender", "author", "user", "actor", "poster", "retweeter", "nguoi_gui", "nguoi_dung"],
    "target": ["target", "retweeted_from", "retweet_of", "in_reply_to", "reply_to", "quoted_from",
               "to", "receiver", "dest", "original_author", "parent", "nguoi_nhan"],
    "event_id": ["event_id", "eventid", "event", "news_id", "article_id", "post_id", "story_id", "id"],
    "relation": ["relation", "interaction", "type", "action"],
    "label": ["label", "nhan_goc", "class", "verdict", "fake", "truth"],
    "timestamp": ["timestamp", "time", "date", "created_at", "thoi_gian"],
    "content": ["content", "text", "title", "noi_dung", "tieu_de"],
}


def suggest_column_sources(df: pd.DataFrame, missing_cols: list) -> dict:
    """Gợi ý (không ép buộc) 1 cột có sẵn trong file khớp nhất với mỗi cột
    bắt buộc còn thiếu — để prefill dropdown ánh xạ, người dùng vẫn đổi được.

    Trả về, cho mỗi cột thiếu: {"de_xuat": cot_khop_nhat_hoac_None,
    "khop_phu": {cot_khac: tu_khoa_da_khop}} — khop_phu liệt kê các cột khác
    (không phải đề xuất chính) cũng khớp 1 từ khoá gợi ý, để dropdown ánh xạ
    chú thích lý do thay vì để trống hoàn toàn."""
    cols = list(df.columns)
    lower_map = {str(c).lower(): c for c in cols}
    out = {}
    for col in missing_cols:
        hints = _SOURCE_HINTS.get(col, [])
        best = None
        for h in hints:
            if h in lower_map:
                best = lower_map[h]
                break
        if best is None:
            for h in hints:
                for low, orig in lower_map.items():
                    if h in low:
                        best = orig
                        break
                if best:
                    break

        khop_phu = {}
        for low, orig in lower_map.items():
            if orig == best:
                continue
            for h in hints:
                if h == low or h in low:
                    khop_phu[orig] = h
                    break

        out[col] = {"de_xuat": best, "khop_phu": khop_phu}
    nguon = (out.get("source") or {}).get("de_xuat") or lower_map.get("source")
    if nguon is not None and "target" in out and out["target"]["de_xuat"] == nguon:
        out["target"]["de_xuat"] = None
    return out


def loi_trung_cot(df_cols, mapping: dict) -> str | None:
    """Câu báo lỗi nếu source và target cùng lấy từ một cột (mọi người thành tự tương tác với chính mình)."""
    chon = {c: (mapping or {}).get(c) or (c if c in df_cols else None) for c in ("source", "target")}
    if chon["source"] and chon["source"] == chon["target"]:
        return (f"Cột '{chon['source']}' đang được chọn cho cả người gửi (source) và người nhận (target). "
                "Cách sửa: chọn hai cột khác nhau.")
    return None


def evaluate_mapping_quality(raw_df: pd.DataFrame, mapping: dict) -> dict:
    """
    Kiểm tra độ hợp lý của lựa chọn ánh xạ cột nguồn có sẵn (không áp dụng
    cho cột chọn "__autofill__" — cột đó là dữ liệu giả lập, không cần kiểm
    tra). Tính trên toàn bộ raw_df (không phải mẫu 6 dòng hiển thị trên UI)
    để phản ánh đúng thực tế — chỉ hạ xuống MAX_ROWS_FOR_MAPPING_QUALITY khi
    file thực sự quá lớn (route này bị gọi lại mỗi lần đổi 1 lựa chọn).

    mapping: {ten_cot_bat_buoc: ten_cot_nguon_da_chon} (bỏ qua nếu giá trị là
             None/"__autofill__" hoặc cột không nằm trong MAPPING_QUALITY_RULES).

    Trả về: {ten_cot_bat_buoc: {
        "cot_nguon": str, "so_dong": int, "so_gia_tri_duy_nhat": int,
        "ty_le_duy_nhat": float, "canh_bao": str | None, "muc_do": str | None,
    }}
    Chỉ có khoá cho các cột thực sự được kiểm tra (bỏ qua autofill/không có
    quy tắc). "canh_bao" = None nghĩa là không có vấn đề gì đáng nói.
    """
    df = raw_df
    if len(df) > MAX_ROWS_FOR_MAPPING_QUALITY:
        df = df.sample(n=MAX_ROWS_FOR_MAPPING_QUALITY, random_state=42)

    out = {}
    n = len(df)
    for col, src_col in (mapping or {}).items():
        rule = MAPPING_QUALITY_RULES.get(col)
        if not rule or not src_col or src_col == "__autofill__" or src_col not in df.columns:
            continue
        series = df[src_col]
        n_unique = int(series.nunique(dropna=True))
        ty_le = (n_unique / n) if n else 0.0
        canh_bao = None
        if "canh_bao_neu_ty_le_duy_nhat_tren" in rule and ty_le > rule["canh_bao_neu_ty_le_duy_nhat_tren"]:
            if col in ("source", "target"):
                canh_bao = (
                    f"Cột '{src_col}' có {n_unique}/{n} giá trị khác nhau ({ty_le*100:.1f}%) — "
                    f"giống một mã định danh RIÊNG CHO TỪNG DÒNG (vd mã bài viết/dòng) hơn là "
                    f"1 tài khoản có thể xuất hiện lặp lại nhiều lần. Trong dữ liệu mạng xã hội "
                    f"thật, 1 người dùng thường tương tác nhiều lần nên sẽ lặp lại ở nhiều dòng. "
                    f"Kiểm tra lại xem đây có đúng là cột tài khoản người dùng không."
                )
            elif col == "event_id":
                canh_bao = (
                    f"Cột '{src_col}' có tới {ty_le*100:.1f}% giá trị khác nhau — gần như mỗi "
                    f"dòng là 1 sự kiện riêng (không có tin nào lan truyền qua nhiều hơn 1 dòng). "
                    f"Có thể vẫn đúng nếu dữ liệu của bạn vốn thưa, nhưng cũng có thể bạn đã chọn "
                    f"nhầm 1 cột định danh dòng thay vì mã tin/sự kiện thật."
                )
            else:
                canh_bao = (
                    f"Cột '{src_col}' có {n_unique} giá trị khác nhau trên {n} dòng "
                    f"({ty_le*100:.1f}% không trùng) — hơi nhiều so với 1 cột '{col}' thường chỉ "
                    f"có vài giá trị lặp lại. Kiểm tra lại lựa chọn này."
                )
        elif "canh_bao_neu_so_luong_tren" in rule and n_unique > rule["canh_bao_neu_so_luong_tren"]:
            canh_bao = (
                f"Cột '{src_col}' có {n_unique} giá trị khác nhau — nhiều hơn mức thường thấy ở "
                f"1 cột '{col}'. Kiểm tra lại lựa chọn này."
            )
        out[col] = {
            "cot_nguon": src_col, "so_dong": n, "so_gia_tri_duy_nhat": n_unique,
            "ty_le_duy_nhat": round(ty_le, 4),
            "canh_bao": canh_bao, "muc_do": rule["muc_do"] if canh_bao else None,
        }
    return out


def suggest_autofill(dataset_type: str, missing_cols: list) -> dict:
    """Trả về gợi ý chiến lược + tham số mặc định cho từng cột thiếu — dùng để dựng UI."""
    out = {}
    for col in missing_cols:
        if col in NOT_AUTOFILLABLE.get(dataset_type, set()):
            out[col] = {"tu_sinh_duoc": False}
        else:
            out[col] = {
                "tu_sinh_duoc": True,
                "chien_luoc_mac_dinh": DEFAULT_STRATEGY[dataset_type].get(col, "constant"),
                "cac_chien_luoc": STRATEGY_CHOICES[dataset_type].get(col, ["constant"]),
                "tham_so_mac_dinh": DEFAULT_PARAMS[dataset_type].get(col, {}),
            }
    return out


def _generate_column(n_rows: int, dataset_type: str, col: str, strategy: str, params: dict, seed: int = 99) -> pd.Series:
    rng = np.random.default_rng(seed)
    params = params or {}

    if strategy == "row_index":
        if col == "event_id":
            return pd.Series([f"AUTO_E{i:06d}" for i in range(n_rows)])
        if col == "timestamp":
            return pd.Series(list(range(n_rows)))
        return pd.Series(list(range(n_rows)))

    if strategy == "constant":
        default_val = DEFAULT_PARAMS.get(dataset_type, {}).get(col, {}).get("value", "khong_xac_dinh")
        val = params.get("value", default_val)
        return pd.Series([val] * n_rows)

    if col == "label":
        return pd.Series([dl.KHONG_NHAN] * n_rows)

    if strategy == "random_choice":
        options = params.get("options") or DEFAULT_PARAMS.get(dataset_type, {}).get(col, {}).get("options", ["khac"])
        return pd.Series(rng.choice(options, size=n_rows))

    return pd.Series(["auto"] * n_rows)


def build_mapped_dataframe(raw_df: pd.DataFrame, dataset_type: str,
                            mapping: dict, autofill_config: dict) -> tuple:
    """
    mapping: {cot_bat_buoc: ten_cot_co_san_trong_file_hoac_None}
    autofill_config: {cot_bat_buoc: {"strategy":..., "params": {...}}} — chỉ áp dụng
        cho các cột không được ánh xạ (mapping trả về None hoặc không có trong file).

    Trả về (df_final_chua_validate, danh_sach_cot_tu_sinh, log_chi_tiet).
    """
    required = dl.REQUIRED_COLUMNS.get(dataset_type, set())
    n_rows = len(raw_df)
    out = pd.DataFrame(index=raw_df.index)
    auto_generated = []
    log = []

    for col in sorted(required):
        src_col = (mapping or {}).get(col)
        if src_col and src_col in raw_df.columns:
            out[col] = raw_df[src_col]
            log.append({"cot": col, "nguon": f"ánh xạ từ cột '{src_col}'", "tu_sinh": False})
        elif col in raw_df.columns:
            out[col] = raw_df[col]
            log.append({"cot": col, "nguon": "trùng tên sẵn có trong tệp", "tu_sinh": False})
        else:
            if col in NOT_AUTOFILLABLE.get(dataset_type, set()):
                raise dl.DataValidationError(
                    f"Cột '{col}' là khoá cấu trúc bắt buộc, không thể tự sinh — "
                    f"vui lòng ánh xạ nó tới 1 cột có sẵn trong tệp."
                )
            cfg = (autofill_config or {}).get(col, {})
            strategy = cfg.get("strategy") or DEFAULT_STRATEGY[dataset_type].get(col, "constant")
            params = cfg.get("params") or DEFAULT_PARAMS[dataset_type].get(col, {})
            out[col] = _generate_column(n_rows, dataset_type, col, strategy, params)
            auto_generated.append(col)
            log.append({"cot": col, "nguon": f"TỰ SINH (chiến lược: {strategy})", "tu_sinh": True})

    optional = dl.OPTIONAL_COLUMNS.get(dataset_type, set())
    for col in optional:
        if col in out.columns:
            continue
        src_col = (mapping or {}).get(col)
        if src_col and src_col in raw_df.columns:
            out[col] = raw_df[src_col]
            log.append({"cot": col, "nguon": f"ánh xạ từ cột '{src_col}' (tuỳ chọn)", "tu_sinh": False})

    used_as_source = set((mapping or {}).values())
    for col in raw_df.columns:
        if col not in out.columns and col not in used_as_source:
            out[col] = raw_df[col]

    return out, auto_generated, log
