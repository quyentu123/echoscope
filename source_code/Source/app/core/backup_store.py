"""
backup_store.py
===============
Sao lưu nội dung file dữ liệu vào SQLite trước khi xoá khỏi đĩa, để có thể khôi phục.

Được gọi từ /api/delete_dataset_file. Chỉ lưu file bị xoá, không lưu trạng thái phiên.
"""
from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from typing import Optional

_CORE_DIR = os.path.dirname(os.path.abspath(__file__))
_APP_DIR = os.path.dirname(_CORE_DIR)
_PROJECT_DIR = os.path.dirname(_APP_DIR)
DATA_DIR = os.path.join(_PROJECT_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "echoscope_backup.db")


def _connect() -> sqlite3.Connection:
    os.makedirs(DATA_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS deleted_dataset_backups (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            stored_filename TEXT NOT NULL,
            ten_goc         TEXT,
            dataset_type    TEXT,
            nguon           TEXT,
            local_source_path TEXT,
            noi_dung        BLOB NOT NULL,
            kich_thuoc      INTEGER NOT NULL,
            xoa_luc         TEXT NOT NULL,
            ly_do           TEXT,
            da_khoi_phuc    INTEGER NOT NULL DEFAULT 0
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_xoa_luc ON deleted_dataset_backups(xoa_luc)")
    return conn


def backup_before_delete(
    stored_filename: str, ten_goc: str, dataset_type: str, nguon: str,
    local_source_path: Optional[str], file_bytes: bytes, ly_do: str = "",
) -> int:
    """Lưu một bản sao của file và trả id bản sao lưu. Phải gọi trước khi xoá file."""
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO deleted_dataset_backups "
            "(stored_filename, ten_goc, dataset_type, nguon, local_source_path, "
            " noi_dung, kich_thuoc, xoa_luc, ly_do) VALUES (?,?,?,?,?,?,?,?,?)",
            (stored_filename, ten_goc, dataset_type, nguon, local_source_path,
             file_bytes, len(file_bytes),
             datetime.now(timezone.utc).isoformat(timespec="seconds"), ly_do),
        )
        return cur.lastrowid


def list_backups(limit: int = 100) -> list[dict]:
    """Danh sách bản sao lưu, không kèm cột noi_dung vì cột này nặng."""
    with _connect() as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, stored_filename, ten_goc, dataset_type, nguon, "
            "local_source_path, kich_thuoc, xoa_luc, ly_do, da_khoi_phuc "
            "FROM deleted_dataset_backups ORDER BY xoa_luc DESC LIMIT ?", (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_backup_content(backup_id: int) -> Optional[dict]:
    """Lấy một bản sao lưu kèm nội dung, dùng khi khôi phục."""
    with _connect() as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM deleted_dataset_backups WHERE id = ?", (backup_id,),
        ).fetchone()
        return dict(row) if row else None


def mark_restored(backup_id: int) -> None:
    with _connect() as conn:
        conn.execute("UPDATE deleted_dataset_backups SET da_khoi_phuc = 1 WHERE id = ?", (backup_id,))
