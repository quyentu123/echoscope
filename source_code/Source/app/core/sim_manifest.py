"""
sim_manifest.py
===============
Hồ sơ của dữ liệu mô phỏng.

  data/sim_manifests/<stored_filename>.json   hồ sơ đầy đủ (nguồn, chẩn đoán, các bước vá, buồng và minh chứng)
  data/sim_manifests/<stored_filename>_va.csv các dòng muon / va / tong_hop
  data/sim_manifests/_tiem_nang_nguon.json    mức tiềm năng tạo buồng của từng nguồn, dùng ở bậc B1

`hash_du_lieu` là SHA-256 của file kết quả, hồ sơ chỉ được dùng khi hash khớp với dữ liệu đang nạp.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading

_CORE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(_CORE_DIR)), "data")
MANIFEST_DIR = os.path.join(DATA_DIR, "sim_manifests")
POTENTIAL_NAME = "_tiem_nang_nguon.json"

_lock = threading.Lock()


def _dir() -> str:
    return MANIFEST_DIR


def file_hash(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def dataframe_hash(df) -> str:
    """Hash nội dung DataFrame theo đúng cách file kết quả được ghi (CSV, không chỉ số)."""
    return "sha256:" + hashlib.sha256(df.to_csv(index=False).encode("utf-8")).hexdigest()


def manifest_path(stored_filename: str) -> str:
    return os.path.join(_dir(), os.path.basename(stored_filename) + ".json")


def rows_path(stored_filename: str) -> str:
    base = os.path.splitext(os.path.basename(stored_filename))[0]
    return os.path.join(_dir(), base + "_va.csv")


def _write_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, path)


def save(stored_filename: str, manifest: dict, df_extra=None) -> dict:
    with _lock:
        if df_extra is not None:
            os.makedirs(_dir(), exist_ok=True)
            df_extra.to_csv(rows_path(stored_filename), index=False)
            manifest["tep_dong_va"] = os.path.basename(rows_path(stored_filename))
        _write_json(manifest_path(stored_filename), manifest)
    return manifest


def load(stored_filename: str) -> dict | None:
    try:
        with open(manifest_path(stored_filename), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def delete(stored_filename: str) -> None:
    for p in (manifest_path(stored_filename), rows_path(stored_filename)):
        try:
            os.remove(p)
        except OSError:
            pass


def chamber_counts(manifest: dict | None) -> dict | None:
    if not manifest:
        return None
    c = {"tu_nhien": 0, "nho_va": 0, "tong_hop": 0}
    for b in (manifest.get("ket_qua") or {}).get("buong", []):
        c[b.get("phan_loai")] = c.get(b.get("phan_loai"), 0) + 1
    return c


def summary(manifest: dict) -> dict:
    """Tóm tắt (kết quả job, danh sách file) — bỏ phần minh chứng nặng."""
    kq = manifest.get("ket_qua") or {}
    return {
        "stored_filename": manifest.get("stored_filename"), "tao_luc": manifest.get("tao_luc"),
        "tham_so": manifest.get("tham_so"), "so_buong": kq.get("so_buong", 0), "dat_muc_tieu": kq.get("dat_muc_tieu"),
        "theo_loai": chamber_counts(manifest), "so_canh_va": manifest.get("so_canh_va", 0),
        "ty_le_canh_va_dataset": manifest.get("ty_le_canh_va_dataset", 0.0),
        "so_dong_them": manifest.get("so_dong_them", {}), "canh_bao": manifest.get("canh_bao", []),
        "hash_du_lieu": manifest.get("hash_du_lieu"),
    }


def load_potential() -> dict:
    try:
        with open(os.path.join(_dir(), POTENTIAL_NAME), encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_potential(data: dict) -> None:
    with _lock:
        _write_json(os.path.join(_dir(), POTENTIAL_NAME), data)
