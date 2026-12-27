"""
file_checker.py
===============
Kiểm tra các tệp trong app/uploads: tệp trùng nội dung, tệp hỏng/rỗng, cột nhãn sinh ngẫu nhiên;
và đổi lỗi kỹ thuật (pandas, hệ điều hành…) thành câu người dùng hiểu được, kèm cách sửa.

Mã băm và kết quả kiểm tra được nhớ ở data/file_check.json (khoá theo cỡ + thời điểm sửa tệp) nên chỉ
đọc lại tệp khi tệp thay đổi. Chỉ băm các tệp cùng CỠ với tệp khác: khác cỡ thì chắc chắn khác nội dung.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading

import numpy as np

from . import column_mapper as cm
from . import file_registry as freg

CACHE_PATH = os.path.join(freg.DATA_DIR, "file_check.json")
_LOCK = threading.RLock()
_QUET = {"dang_chay": False}

_CO_DAU = re.compile("[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", re.I)
CACH_LUU_CSV = "Cách sửa: mở tệp bằng Excel, chọn Tệp → Lưu thành → “CSV UTF-8 (phân tách bằng dấu phẩy)”, rồi nạp lại."


def loi_de_hieu(e: BaseException) -> str:
    """Câu lỗi cho người dùng. Lỗi do app tự viết (tiếng Việt) giữ nguyên; lỗi kỹ thuật được đổi thành
    nguyên nhân + cách sửa. Chi tiết kỹ thuật chỉ nằm ở cửa sổ đang chạy app."""
    msg = str(e).strip()
    ten = type(e).__name__
    if ten == "UnicodeDecodeError" or ten == "UnicodeError":
        return "tệp không phải dạng chữ UTF-8 hoặc nội dung đã hỏng. " + CACH_LUU_CSV
    if ten == "EmptyDataError":
        return "tệp rỗng, không có dữ liệu. Cách sửa: mở tệp kiểm tra, xuất lại từ nguồn rồi nạp lại."
    if ten == "ParserError":
        return "các dòng trong tệp có số cột không đều nhau. " + CACH_LUU_CSV
    if ten == "JSONDecodeError":
        return "tệp JSON sai cú pháp. Cách sửa: tệp phải là một danh sách các bản ghi, ví dụ [{\"source\": \"A\", \"target\": \"B\"}]."
    if ten in ("BadZipFile", "XLRDError", "InvalidFileException", "OptionError"):
        return "tệp Excel bị hỏng hoặc sai định dạng. Cách sửa: mở bằng Excel, lưu lại dạng .xlsx rồi nạp lại."
    if isinstance(e, ValueError) and "excel file format" in msg.lower():
        return "tệp Excel bị hỏng hoặc sai định dạng. Cách sửa: mở bằng Excel, lưu lại dạng .xlsx rồi nạp lại."
    if isinstance(e, MemoryError):
        return "máy không đủ RAM. Cách sửa: đóng bớt ứng dụng khác, hoặc rút gọn bộ dữ liệu ở trang Nạp dữ liệu."
    if isinstance(e, PermissionError):
        return "tệp đang được chương trình khác mở hoặc bị khoá. Cách sửa: đóng Excel hay chương trình đang mở tệp rồi thử lại."
    if isinstance(e, FileNotFoundError):
        return "không tìm thấy tệp, có thể tệp đã bị xoá hoặc đổi tên. Cách sửa: chọn lại tệp."
    if isinstance(e, OSError) and getattr(e, "errno", None) == 28:
        return "ổ đĩa đã đầy. Cách sửa: dọn bớt tệp ở mục Tệp đã nạp rồi thử lại."
    if isinstance(e, (ConnectionError, TimeoutError)) or ten in ("URLError", "HTTPError", "ConnectTimeout", "ReadTimeout"):
        return "không kết nối được mạng. Cách sửa: kiểm tra Internet rồi thử lại."
    if _CO_DAU.search(msg):
        return msg
    if isinstance(e, ImportError):
        return "máy chưa cài đủ thư viện cho chức năng này. Cách sửa: chạy lệnh pip install -r requirements.txt rồi mở lại app."
    return "có lỗi ngoài dự kiến. Cách sửa: thử lại; nếu vẫn lỗi, xem dòng báo lỗi ở cửa sổ đang chạy app."


def nhan_ngau_nhien(raw_df) -> bool:
    """True nếu cột label là dãy ngẫu nhiên tự sinh (seed 99), không phải nhãn thật.
    Cách nhận ra: dựng lại đúng dãy số đó, mọi dòng "fake" phải có số nhỏ hơn mọi dòng "real".
    """
    if "label" not in raw_df.columns or len(raw_df) < 50:
        return False
    s = raw_df["label"].astype(str).str.strip().str.lower().to_numpy()
    fake = s == "fake"
    if not (fake | (s == "real")).all() or fake.all() or not fake.any():
        return False
    u = np.random.default_rng(99).random(len(s))
    return bool(u[fake].max() < u[~fake].min())


def _doc_cache() -> dict:
    try:
        with open(CACHE_PATH, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _ghi_cache(c: dict) -> None:
    try:
        os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
        tam = CACHE_PATH + ".tmp"
        with open(tam, "w", encoding="utf-8") as f:
            json.dump(c, f, ensure_ascii=False)
        os.replace(tam, CACHE_PATH)
    except OSError:
        pass


def bam(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            khoi = f.read(1 << 22)
            if not khoi:
                return h.hexdigest()
            h.update(khoi)


def ly_do_hong(path: str) -> str | None:
    """None nếu tệp đọc được và có ít nhất 1 dòng dữ liệu; ngược lại trả lý do. Chỉ đọc phần đầu tệp."""
    try:
        if os.path.getsize(path) == 0:
            return "Tệp rỗng"
        return "Chỉ có dòng tiêu đề, không có dữ liệu" if len(cm.read_raw(path, nrows=5)) == 0 else None
    except (PermissionError, FileNotFoundError, MemoryError, ImportError):
        return None
    except Exception as e:
        return "Tệp rỗng" if type(e).__name__ == "EmptyDataError" else "Không đọc được nội dung"


def _tep(upload_dir: str) -> dict:
    out = {}
    for n in os.listdir(upload_dir):
        p = os.path.join(upload_dir, n)
        if os.path.isfile(p) and os.path.splitext(n)[1].lower() in (".csv", ".tsv", ".json", ".xlsx", ".xls"):
            s = os.stat(p)
            out[n] = (s.st_size, s.st_mtime_ns)
    return out


def _con_moi(m: dict | None, dau: tuple) -> bool:
    return bool(m) and (m.get("co"), m.get("mt")) == dau


def tim_trung(upload_dir: str, stored: str) -> str | None:
    """Tên tệp khác trong uploads có nội dung giống hệt `stored`, hoặc None."""
    ds = _tep(upload_dir)
    if stored not in ds:
        return None
    cung_co = [n for n, d in ds.items() if n != stored and d[0] == ds[stored][0]]
    if not cung_co:
        return None
    with _LOCK:
        c = _doc_cache()
        minh = bam(os.path.join(upload_dir, stored))
        c[stored] = {**(c[stored] if _con_moi(c.get(stored), ds[stored]) else {}), "co": ds[stored][0], "mt": ds[stored][1], "sha": minh}
        thay = None
        for n in cung_co:
            m = c.get(n) if _con_moi(c.get(n), ds[n]) else {"co": ds[n][0], "mt": ds[n][1]}
            if not m.get("sha"):
                try:
                    m["sha"] = bam(os.path.join(upload_dir, n))
                except OSError:
                    continue
            c[n] = m
            if m["sha"] == minh:
                thay = n
                break
        _ghi_cache(c)
    return thay


def quet(upload_dir: str) -> dict:
    """Băm các tệp cùng cỡ + kiểm tra tệp hỏng; trả {tên: {co, mt, sha?, hong}}."""
    with _LOCK:
        ds, c = _tep(upload_dir), _doc_cache()
        dem: dict = {}
        for co, _ in ds.values():
            dem[co] = dem.get(co, 0) + 1
        moi = {}
        for n, d in ds.items():
            m = dict(c[n]) if _con_moi(c.get(n), d) else {"co": d[0], "mt": d[1]}
            p = os.path.join(upload_dir, n)
            try:
                if "hong" not in m:
                    m["hong"] = ly_do_hong(p)
                if dem[d[0]] > 1 and not m.get("sha"):
                    m["sha"] = bam(p)
            except OSError:
                continue
            moi[n] = m
        if moi != c:
            _ghi_cache(moi)
        return moi


def ket_qua_san(upload_dir: str) -> tuple[dict, bool]:
    """Kết quả đã nhớ (không chờ). Còn tệp chưa kiểm tra thì quét tiếp ở luồng nền; trả (kết quả, đang_quét)."""
    ds, c = _tep(upload_dir), _doc_cache()
    co = {n: c[n] for n, d in ds.items() if _con_moi(c.get(n), d) and "hong" in c[n]}
    dem: dict = {}
    for kc, _ in ds.values():
        dem[kc] = dem.get(kc, 0) + 1
    thieu = any(n not in co or (dem[d[0]] > 1 and not co[n].get("sha")) for n, d in ds.items())
    if thieu and not _QUET["dang_chay"]:
        _QUET["dang_chay"] = True

        def chay():
            try:
                quet(upload_dir)
            finally:
                _QUET["dang_chay"] = False
        threading.Thread(target=chay, daemon=True).start()
    return co, thieu


def nhom_trung(kq: dict) -> list[list[str]]:
    g: dict = {}
    for n, m in kq.items():
        if m.get("sha") and not m.get("hong"):
            g.setdefault(m["sha"], []).append(n)
    return [v for v in g.values() if len(v) > 1]
