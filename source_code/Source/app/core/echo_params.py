"""
echo_params.py
==============
Nơi khai báo mọi tham số của phần phát hiện buồng.

Thứ tự ưu tiên tăng dần: DEFAULTS, data/echo_params.json, tham số gửi kèm yêu cầu.
Giá trị ngoài khoảng cho phép gây ValueError. Trường lạ bị bỏ và liệt kê trong "bo_qua".
"""

from __future__ import annotations

import hashlib
import json
import os
import threading

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PARAMS_PATH = os.path.join(BASE_DIR, "data", "echo_params.json")
_LOCK = threading.Lock()

DEFAULTS: dict = {
    "bien_the_homology": "chinh_quy",
    "huong_canh": "auto",
    "phan_vi": 70,
    "kich_thuoc_toi_thieu_cong_dong": 3,
    "kich_thuoc_toi_thieu_tinh_nguong": 3,
    "dung_phan_vi": True,
    "san_P1": 0.5,
    "san_P2": 0.6,
    "san_P3": 0.7,
    "san_P4": 0.5,
    "san_P6": 0.5,
    "k_dat": 3,
    "so_chi_so_toi_thieu": 3,
    "rho": 0.5,
    "so_thanh_vien_dat_toi_thieu": 3,
    "toi_thieu_tuong_tac": 2,
    "toi_thieu_tuong_tac_P3_P4": 3,
    "ban_kinh_P2": 2,
    "gioi_han_hang_xom_P2": 200,
    "do_dai_chu_trinh_min": 3,
    "do_dai_chu_trinh_max": 6,
    "gioi_han_chu_trinh": 2000,
    "kich_thuoc_toi_da_P5b": 2000,
    "kich_thuoc_toi_da_P5c": 300,
    "tinh_P5c": True,
    "tinh_dong_gop_betti1": False,
    "trong_so_P5": 1.5,
    "che_do_phat_hien": "M2",
    "seed": 42,
    "so_chu_de_toi_da": 12,
    "toi_da_su_kien_phan_loai": 3000,
    "so_dong_mau_noi_dung_su_kien": 5,
    "do_tin_cay_toi_thieu_chu_de": 0.30,
    "so_tu_khoa": 5,
    "toi_da_buong_ho_so": 200,
    "toi_da_vong_tieu_bieu": 5,
    "toi_da_vong_qua_u": 5,
    "so_su_kien_hien_thi": 5,
    "cua_so_truot": 5,
    "so_khoang_thoi_gian": 20,
    "nguong_co_lap_thoi_gian": 0.7,
    "so_cua_so_lien_tiep": 3,
    "toi_thieu_tuong_tac_moc_thoi_gian": 15,
    "muc_tieu_buong": 1,
    "che_do_va": "va_canh",
    "ty_le_va_toi_da": 0.20,
    "so_ung_vien": 3,
    "kich_thuoc_ung_vien_min": 8,
    "kich_thuoc_ung_vien_max": 200,
    "dau_hieu_so_muc_thieu_toi_da": 1,
    "dau_hieu_beta1_toi_thieu": 1,
    "dau_hieu_p5_toi_thieu": 3,
    "toi_da_dau_hieu_ho_so": 10,
}

RANGES: dict = {
    "bien_the_homology": ["chinh_quy", "khong_chinh_quy"],
    "huong_canh": ["auto", "giu", "dao"],
    "phan_vi": (50, 95),
    "kich_thuoc_toi_thieu_cong_dong": (3, 50),
    "kich_thuoc_toi_thieu_tinh_nguong": (3, 100),
    "dung_phan_vi": bool,
    "san_P1": (0.0, 1.0),
    "san_P2": (0.0, 1.0),
    "san_P3": (0.0, 1.0),
    "san_P4": (0.0, 1.0),
    "san_P6": (0.0, 1.0),
    "k_dat": (1, 5),
    "so_chi_so_toi_thieu": (1, 5),
    "rho": (0.1, 1.0),
    "so_thanh_vien_dat_toi_thieu": (1, 50),
    "toi_thieu_tuong_tac": (1, 10),
    "toi_thieu_tuong_tac_P3_P4": (1, 20),
    "ban_kinh_P2": (1, 3),
    "gioi_han_hang_xom_P2": (20, 2000),
    "do_dai_chu_trinh_min": (3, 3),
    "do_dai_chu_trinh_max": (4, 8),
    "gioi_han_chu_trinh": (100, 20000),
    "kich_thuoc_toi_da_P5b": (50, 20000),
    "kich_thuoc_toi_da_P5c": (20, 2000),
    "tinh_P5c": bool,
    "tinh_dong_gop_betti1": bool,
    "trong_so_P5": (1.0, 3.0),
    "che_do_phat_hien": ["M2", "M2_bo_P5", "M1"],
    "seed": int,
    "so_chu_de_toi_da": (3, 50),
    "toi_da_su_kien_phan_loai": (100, 50000),
    "so_dong_mau_noi_dung_su_kien": (1, 20),
    "do_tin_cay_toi_thieu_chu_de": (0.0, 1.0),
    "so_tu_khoa": (0, 20),
    "toi_da_buong_ho_so": (10, 2000),
    "toi_da_vong_tieu_bieu": (1, 20),
    "toi_da_vong_qua_u": (1, 20),
    "so_su_kien_hien_thi": (1, 20),
    "cua_so_truot": (3, 50),
    "so_khoang_thoi_gian": (5, 100),
    "nguong_co_lap_thoi_gian": (0.5, 1.0),
    "so_cua_so_lien_tiep": (1, 20),
    "toi_thieu_tuong_tac_moc_thoi_gian": (5, 200),
    "muc_tieu_buong": (-1, 5),
    "che_do_va": ["khong_va", "chi_them_du_lieu_that", "va_canh", "cho_phep_tong_hop"],
    "ty_le_va_toi_da": (0.05, 0.40),
    "so_ung_vien": (1, 10),
    "kich_thuoc_ung_vien_min": (3, 100),
    "kich_thuoc_ung_vien_max": (10, 2000),
    "dau_hieu_so_muc_thieu_toi_da": (1, 2),
    "dau_hieu_beta1_toi_thieu": (1, 10),
    "dau_hieu_p5_toi_thieu": (1, 20),
    "toi_da_dau_hieu_ho_so": (1, 50),
}

MO_TA_KHOANG = {k: (f"{{{', '.join(v)}}}" if isinstance(v, list) else
                    "true/false" if v is bool else "số nguyên" if v is int else f"{v[0]}–{v[1]}")
                for k, v in RANGES.items()}


TEN_HIEN = {
    "phan_vi": "Ngưỡng phân vị", "k_dat": "Số chỉ số phải đạt (k)", "rho": "Tỉ lệ thành viên tự đạt (ρ)",
    "san_P1": "Sàn P1", "san_P2": "Sàn P2", "san_P3": "Sàn P3", "san_P4": "Sàn P4", "san_P6": "Sàn P6",
    "kich_thuoc_toi_thieu_tinh_nguong": "Cỡ tối thiểu tính ngưỡng nhóm", "bien_the_homology": "Biến thể đồng điều",
    "che_do_phat_hien": "Chế độ phát hiện", "dau_hieu_so_muc_thieu_toi_da": "Dấu hiệu: thiếu tối đa (mục)",
    "dau_hieu_beta1_toi_thieu": "Dấu hiệu: β₁ tối thiểu", "dau_hieu_p5_toi_thieu": "Dấu hiệu: số người trên vòng tối thiểu",
    "toi_da_dau_hieu_ho_so": "Dấu hiệu: số hồ sơ tối đa",
}


def _coerce(name: str, value):
    rng = RANGES[name]
    default = DEFAULTS[name]
    dang_nhap = "để trống" if value is None or value == "" else repr(value)
    err = ValueError(f"Tham số '{TEN_HIEN.get(name, name)}' không hợp lệ ({dang_nhap}); khoảng hợp lệ: {MO_TA_KHOANG[name]}.")
    if isinstance(rng, list):
        if value not in rng:
            raise err
        return value
    if rng is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.lower() in ("true", "false", "1", "0"):
            return value.lower() in ("true", "1")
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value)
        raise err
    try:
        num = float(value)
    except (TypeError, ValueError):
        raise err from None
    if num != num:
        raise err
    if rng is int:
        if num != int(num):
            raise err
        return int(num)
    lo, hi = rng
    if not (lo <= num <= hi):
        raise err
    if isinstance(default, int) and not isinstance(default, bool):
        if num != int(num):
            raise err
        return int(num)
    return float(num)


def _read_file() -> dict:
    try:
        with open(PARAMS_PATH, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _merge(base: dict, updates: dict | None, bo_qua: list) -> dict:
    out = dict(base)
    for k, v in (updates or {}).items():
        if k not in DEFAULTS:
            bo_qua.append(k)
            continue
        out[k] = _coerce(k, v)
    return out


def load_params(overrides: dict | None = None) -> dict:
    """Trả {"params": dict hiệu lực, "bo_qua": [trường lạ]}. Raise ValueError nếu sai khoảng."""
    bo_qua: list = []
    file_vals = _read_file()
    params = _merge(DEFAULTS, {k: v for k, v in file_vals.items() if k in DEFAULTS}, [])
    params = _merge(params, overrides, bo_qua)
    return {"params": params, "bo_qua": bo_qua}


def get_params(overrides: dict | None = None) -> dict:
    """Tiện ích: chỉ trả dict tham số hiệu lực."""
    return load_params(overrides)["params"]


def save_params(updates: dict) -> dict:
    """Gộp `updates` vào data/echo_params.json (kiểm khoảng trước khi ghi); trả tham số hiệu lực."""
    with _LOCK:
        current = {k: v for k, v in _read_file().items() if k in DEFAULTS}
        bo_qua: list = []
        checked = _merge({}, updates, bo_qua)
        current.update(checked)
        os.makedirs(os.path.dirname(PARAMS_PATH), exist_ok=True)
        tmp = PARAMS_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(current, f, ensure_ascii=False, indent=2, sort_keys=True)
        os.replace(tmp, PARAMS_PATH)
    return load_params()["params"]


def params_hash(params: dict) -> str:
    """SHA1 8 ký tự của JSON đã sắp khoá."""
    raw = json.dumps(params, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
