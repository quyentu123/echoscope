"""
data_loader.py
==============
Đọc file dữ liệu và chuẩn hoá thành DataFrame cho các module khác.

Mỗi đuôi file có một hàm đọc đăng ký trong LOADER_REGISTRY. Muốn thêm định dạng:
    1. Viết hàm có dạng _load_csv(path, dataset_type) -> pd.DataFrame
    2. Gọi register_loader(".duoi_file", ham_doc)

dataset_type hiện có "social": dữ liệu lan truyền tin trên mạng xã hội (đồ thị có hướng).
"""

from __future__ import annotations
import csv
import os
import re
import pandas as pd
from typing import Callable, Dict

REQUIRED_COLUMNS = {
    "social": {"source", "target", "relation", "event_id", "label"},
}

OPTIONAL_COLUMNS = {
    "social": {"timestamp", "content"},
}


class DataValidationError(Exception):
    """Raised khi file thiếu cột bắt buộc hoặc sai định dạng."""
    pass


_TEN_COT_BIET = {"source", "target", "relation", "event_id", "label", "timestamp", "content"}


def nhan_dau_phan_cach(path: str) -> dict:
    """Đoán dấu ngăn cột của file .csv/.tsv từ dòng tiêu đề, trả tham số cho pd.read_csv.
    Excel dùng dấu phẩy thập phân thường xuất CSV bằng ';'. Chọn dấu tách ra nhiều cột quen thuộc nhất, rồi tới nhiều
    cột nhất, ngang nhau thì theo đuôi file.
    """
    mac_dinh = "\t" if path.lower().endswith(".tsv") else ","
    try:
        with open(path, encoding="utf-8-sig") as f:
            dong, so = "", 0
            while so < 50 and not dong.strip():
                dong, so = f.readline(1 << 20), so + 1
    except (OSError, UnicodeError):
        return {"sep": mac_dinh}
    khai_bao = re.fullmatch(r'"?sep=(.)"?', dong.strip("\r\n"), re.I)
    if khai_bao:
        return {"sep": khai_bao.group(1), "skiprows": so}

    def diem(dau):
        try:
            cot = next(csv.reader([dong], delimiter=dau), [])
        except csv.Error:
            cot = []
        return len({c.strip().lower() for c in cot} & _TEN_COT_BIET), len(cot), dau == mac_dinh

    return {"sep": max((",", ";", "\t"), key=diem)}


def _load_csv(path: str, dataset_type: str) -> pd.DataFrame:
    df = pd.read_csv(path, **nhan_dau_phan_cach(path))
    df.columns = [c.strip().lower() for c in df.columns]
    _validate_columns(df, dataset_type, source_name=os.path.basename(path))
    return _post_process(df, dataset_type)


def _load_json(path: str, dataset_type: str) -> pd.DataFrame:
    """Loader cho JSON (mảng object hoặc {"records": [...]})."""
    import json
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict) and "records" in raw:
        raw = raw["records"]
    df = pd.DataFrame(raw)
    df.columns = [c.strip().lower() for c in df.columns]
    _validate_columns(df, dataset_type, source_name=os.path.basename(path))
    return _post_process(df, dataset_type)


def _load_excel(path: str, dataset_type: str) -> pd.DataFrame:
    """Loader cho Excel (.xlsx/.xls) — dùng sheet đầu tiên. Cần cài `openpyxl`."""
    df = pd.read_excel(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    _validate_columns(df, dataset_type, source_name=os.path.basename(path))
    return _post_process(df, dataset_type)


def _load_tsv(path: str, dataset_type: str) -> pd.DataFrame:
    """Loader cho TSV (giá trị phân tách bằng tab)."""
    df = pd.read_csv(path, **nhan_dau_phan_cach(path))
    df.columns = [c.strip().lower() for c in df.columns]
    _validate_columns(df, dataset_type, source_name=os.path.basename(path))
    return _post_process(df, dataset_type)



LOADER_REGISTRY: Dict[str, Callable[[str, str], pd.DataFrame]] = {
    ".csv": _load_csv,
    ".json": _load_json,
    ".xlsx": _load_excel,
    ".xls": _load_excel,
    ".tsv": _load_tsv,
}


def register_loader(extension: str, loader_fn: Callable[[str, str], pd.DataFrame]) -> None:
    """Đăng ký thêm một loader mới cho một đuôi file mới (dùng khi mở rộng)."""
    extension = extension.lower()
    if not extension.startswith("."):
        extension = "." + extension
    LOADER_REGISTRY[extension] = loader_fn


def supported_extensions() -> list:
    return sorted(LOADER_REGISTRY.keys())


def _validate_columns(df: pd.DataFrame, dataset_type: str, source_name: str = "") -> None:
    if dataset_type not in REQUIRED_COLUMNS:
        raise DataValidationError(
            f"Loại bộ dữ liệu '{dataset_type}' không được hỗ trợ. "
            f"Các loại hợp lệ: {list(REQUIRED_COLUMNS.keys())}"
        )
    required = REQUIRED_COLUMNS[dataset_type]
    missing = required - set(df.columns)
    if missing:
        raise DataValidationError(
            f"Tệp '{source_name}' thiếu cột bắt buộc: {sorted(missing)}. "
            f"Cột bắt buộc cho bộ dữ liệu loại '{dataset_type}': {sorted(required)}"
        )


KHONG_NHAN = "khong_nhan"


def khong_co_nhan(df: pd.DataFrame) -> bool:
    """Bộ dữ liệu không có nhãn thật/giả (cả cột label là KHONG_NHAN)."""
    return "label" in df.columns and len(df) > 0 and bool((df["label"] == KHONG_NHAN).all())


def normalize_fake_real(series: pd.Series) -> pd.Series:
    """
    Chuẩn hoá 1 cột nhãn về đúng 2 giá trị "fake"/"real" — dùng chung cho
    _post_process() và topic_analyzer.py (khi người dùng chỉ định cột nhãn
    gốc của chính dataset họ tải lên). Chấp nhận các biến thể phổ biến:
    fake/real, f/r, true/false, 0/1, thật/giả (không dấu: that/gia).
    """
    s = series.fillna("").astype(str).str.strip().str.lower()

    def _map(x: str) -> str:
        if x in ("1", "true", "gia", "giả"):
            return "fake"
        if x in ("0", "false", "that", "thật", "thuc", "thực"):
            return "real"
        if x.startswith("f"):
            return "fake"
        if x.startswith("r") or x.startswith("t"):
            return "real"
        return x

    return s.map(_map)


_NHAN_1 = {"1", "1.0", "true", "t"}
_NHAN_0 = {"0", "0.0", "false", "f"}


def nhan_can_hoi(series: pd.Series) -> dict | None:
    """Cột nhãn chỉ ghi 0/1 hoặc true/false → {"mot": cách ghi số 1, "khong": cách ghi số 0} để hỏi người dùng.
    None nếu cột có chữ rõ nghĩa (fake/real, giả/thật...) hoặc không có giá trị nào thuộc loại này."""
    gt = {str(x).strip().lower() for x in series.dropna().unique()} - {""}
    mo_ho = gt & (_NHAN_1 | _NHAN_0)
    ro = [x for x in gt - mo_ho if normalize_fake_real(pd.Series([x])).iloc[0] in ("fake", "real")]
    if not mo_ho or ro or mo_ho == {"f"}:
        return None
    chu = bool(mo_ho & {"true", "false", "t", "f"})
    return {"mot": "true" if chu else "1", "khong": "false" if chu else "0"}


def doi_nhan(series: pd.Series, mot_la: str) -> pd.Series:
    """Ghi lại nhãn 0/1, true/false thành fake/real theo câu trả lời của người dùng; giá trị khác giữ nguyên."""
    khong_la = "real" if mot_la == "fake" else "fake"
    doi = {x: (mot_la if str(x).strip().lower() in _NHAN_1 else khong_la) for x in series.dropna().unique()
           if str(x).strip().lower() in (_NHAN_1 | _NHAN_0)}
    return series.astype(object).map(lambda x: doi.get(x, x) if pd.notna(x) else x)


def _post_process(df: pd.DataFrame, dataset_type: str) -> pd.DataFrame:
    """Chuẩn hoá kiểu dữ liệu, loại bỏ dòng lỗi cơ bản. Số dòng bị bỏ và lý do ghi ở df.attrs["dong_bo"]."""
    nhan_duoc = len(df)
    if dataset_type == "social" and len(df):
        nhan = normalize_fake_real(df["label"])
        if not nhan.isin(["fake", "real"]).any():
            df["label"] = KHONG_NHAN
    thieu = df[list(REQUIRED_COLUMNS[dataset_type])].isna().any(axis=1)
    if dataset_type == "social":
        for c in ("source", "target", "event_id"):
            if not pd.api.types.is_numeric_dtype(df[c]):
                thieu |= df[c].astype(str).str.strip() == ""
    df = df[~thieu].copy()
    dong_bo = {"nhan_duoc": nhan_duoc, "thieu_o": int(thieu.sum()), "nhan_la": 0}
    if dataset_type == "social":
        df["source"] = df["source"].astype(str)
        df["target"] = df["target"].astype(str)
        df["relation"] = df["relation"].astype(str).str.lower()
        if not khong_co_nhan(df):
            df["label"] = normalize_fake_real(df["label"])
            ro = df["label"].isin(["fake", "real"])
            dong_bo["nhan_la"] = int((~ro).sum())
            df = df[ro]
        if "event_id" in df.columns:
            df["event_id"] = df["event_id"].astype(str)
    truoc = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    dong_bo["trung"] = truoc - len(df)
    df.attrs["dong_bo"] = dong_bo if len(df) < nhan_duoc else None
    return df


def load_data(path: str, dataset_type: str = "social") -> pd.DataFrame:
    """
    Điểm vào chính. Tự nhận diện đuôi file rồi gọi loader phù hợp.

    Args:
        path: đường dẫn tới file dữ liệu.
        dataset_type: "social".

    Returns:
        DataFrame đã được chuẩn hoá, sẵn sàng cho graph_builder / các module khác.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext not in LOADER_REGISTRY:
        raise DataValidationError(
            f"Chưa hỗ trợ đọc tệp đuôi '{ext}'. "
            f"Các đuôi hiện hỗ trợ: {list(LOADER_REGISTRY.keys())}. "
            f"Hãy lưu dữ liệu thành một trong các dạng này rồi nạp lại."
        )
    loader_fn = LOADER_REGISTRY[ext]
    return loader_fn(path, dataset_type)


def load_dataframe(df: pd.DataFrame, dataset_type: str = "social") -> pd.DataFrame:
    """Chuẩn hoá một DataFrame đã có sẵn trong bộ nhớ (vd: dataset mô phỏng đa nguồn)."""
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    _validate_columns(df, dataset_type)
    return _post_process(df, dataset_type)


def dataframe_summary(df: pd.DataFrame, dataset_type: str = "social") -> dict:
    """Trả về thống kê mô tả nhanh, dùng hiển thị lên giao diện sau khi tải file."""
    if dataset_type == "social":
        return {
            "so_dong": int(len(df)),
            "so_nguoi_dung": int(len(set(df["source"]) | set(df["target"]))),
            "so_quan_he": {k: int(v) for k, v in df["relation"].value_counts().items()},
            "so_su_kien": int(df["event_id"].nunique()) if "event_id" in df.columns else 0,
            "ty_le_fake": (None if not len(df) or khong_co_nhan(df)
                           else round(float((df["label"] == "fake").mean()) * 100, 2)),
            "co_nhan": not khong_co_nhan(df),
            "dong_bo": df.attrs.get("dong_bo"),
        }
    return {}
