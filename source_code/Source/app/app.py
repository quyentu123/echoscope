"""
app.py
======
Ứng dụng web Flask của EchoScope: phát hiện buồng âm vang tin giả bằng Louvain và Directed Path Homology.

File này khai báo các trang, các API và phần chạy nền. Phần tính toán nằm trong thư mục core/.

Trạng thái phiên:
    Mỗi trình duyệt có một session_id (cookie). SESSION_STORE[session_id] giữ dữ liệu đang nạp (social_df),
    đồ thị, kết quả chia cộng đồng và kết quả homology của phiên đó.
    Trạng thái nằm trong bộ nhớ tiến trình và được chép xuống đĩa, phù hợp khi chạy trên một máy.

Phân tích chạy nền (JOBS):
    POST /api/build_pipeline_start    bắt đầu, trả job_id
    GET  /api/build_pipeline_status   tiến độ (bước hiện tại, thời gian)
    POST /api/build_pipeline_cancel   huỷ
    POST /api/build_pipeline          chạy đồng bộ, dùng cho dữ liệu nhỏ
"""

from __future__ import annotations
import os
import io
import json
import pickle
import ipaddress
import random
import re
import secrets
import shutil
import socket
import sys
import threading
import time
import uuid
import traceback
from datetime import datetime

from flask import Flask, render_template, request, jsonify, session, redirect, url_for, abort
from functools import wraps
from flask import g as flask_g

from core import data_loader as dl
from core import dataset_reducer as dred
from core import graph_builder as gb
from core import baseline_methods as bm
from core import path_homology as ph
from core import echo_detector as ed
from core import sample_data as sample
from core import column_mapper as cm
from core import user_codec as ucodec
from core import fake_news_ai as fnai
from core import topic_analyzer as ta
from core import topic_classifier as tc
from core import history_store as hs
from core import action_log as alog
from core import glossary as glos
from core import ai_docs as aidocs
from core import ml_classifiers as mlc
from core import file_registry as freg
from core import file_checker as fchk
from core import sim_manifest as sman
from core import shared_datasets as sds
from core import model_seed as mseed
from core import backup_store as bstore
from core import graph_layout as glayout
from core import app_settings as aps
from core import secret_store as sstore
from core import topic_analysis_store as tas
from core import echo_params as eparams
from core import pipeline_core as pcore
from core import pre_check as precheck
from core import partitioner as ptn
from core import user_echo as uecho
from core import ec_methods as ecm
from core.validation import method_bench as mbench

PIPELINE_RESULT_KEYS = ("graph", "partition", "community_metrics", "thresholds", "classification",
                        "homology_global", "louvain_result", "layout", "graph_stats", "pipeline_summary",
                        "account_table", "baselines_result", "method_compare", "method_compare_raw")
USER_CENTRIC_KEYS = ("huong_canh", "df_chuan", "df_annot", "user_echo", "user_thresholds", "params_dung",
                     "topic_meta", "community_topics", "chamber_profiles", "signal_profiles", "topic_cache",
                     "flow_index", "flow_cache", "user_profile_cache")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)


def _khoa_phien() -> str:
    """Khoá ký cookie phiên: lấy từ ECHOSCOPE_SECRET_KEY, không có thì sinh ngẫu nhiên một lần rồi lưu trong data/
    (không lên git) — mỗi máy một khoá riêng, không ai đọc mã nguồn mà giả được cookie."""
    env = os.environ.get("ECHOSCOPE_SECRET_KEY")
    if env:
        return env
    path = os.path.join(os.path.dirname(BASE_DIR), "data", "flask_secret.key")
    try:
        with open(path, encoding="utf-8") as f:
            khoa = f.read().strip()
        if len(khoa) >= 32:
            return khoa
    except OSError:
        pass
    khoa = secrets.token_hex(32)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(khoa)
    except OSError:
        traceback.print_exc()
    return khoa


app.secret_key = _khoa_phien()
MAX_UPLOAD_MB = 500
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


@app.errorhandler(413)
def _too_large(_e):
    return jsonify({"loi": f"Tệp vượt quá {MAX_UPLOAD_MB} MB. Hãy dùng 'Thêm tệp từ thư mục' "
                           f"hoặc rút gọn bộ dữ liệu trước khi tải lên."}), 413


@app.errorhandler(404)
def _khong_co_trang(e):
    if request.path.startswith("/api/"):
        return jsonify({"loi": "Không tìm thấy chức năng này. Cách sửa: tải lại trang rồi thử lại."}), 404
    if request.path.startswith("/static/"):
        return e
    return render_template("404.html"), 404


SESSION_STORE: dict = {}

_PROJECT_DIR = os.path.dirname(BASE_DIR)
SESSION_CACHE_DIR = os.path.join(_PROJECT_DIR, "data", "session_cache")

OWNER_FLAG = os.path.join(_PROJECT_DIR, "data", "chu_may.flag")


_TEN_MAY_NAY = {"localhost", "127.0.0.1", "::1"}


def _ten_mien(host: str) -> str:
    """'localhost:5000' → 'localhost'; '[::1]:5000' → '::1'."""
    host = (host or "").strip().lower()
    if host.startswith("["):
        return host[1:].split("]", 1)[0]
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


def _ten_mien_hop_le(ten: str) -> bool:
    """Chỉ nhận localhost, địa chỉ IP, tên máy này và tên khai báo trong ECHOSCOPE_HOSTS (cách nhau dấu phẩy).
    Tên miền lạ trỏ về 127.0.0.1 (DNS rebinding) bị từ chối."""
    if ten in _TEN_MAY_NAY:
        return True
    try:
        ipaddress.ip_address(ten)
        return True
    except ValueError:
        pass
    may = socket.gethostname().lower()
    them = {h.strip().lower() for h in os.environ.get("ECHOSCOPE_HOSTS", "").split(",") if h.strip()}
    return ten in {may, f"{may}.local"} | them


@app.before_request
def _chan_nguon_la():
    """Trang web khác mở trong cùng trình duyệt không được gửi lệnh (xoá tệp, đổi cài đặt…) tới EchoScope."""
    if not _ten_mien_hop_le(_ten_mien(request.host)):
        return _err("Tên miền này không được phép truy cập EchoScope.", 403)
    if request.method in ("GET", "HEAD", "OPTIONS"):
        return None
    origin = request.headers.get("Origin")
    cung_nguon = origin is None or origin.split("://", 1)[-1].lower() == request.host.lower()
    if not cung_nguon or request.headers.get("Sec-Fetch-Site") in ("cross-site", "same-site"):
        return _err("Yêu cầu đến từ trang web khác nên bị chặn.", 403)
    return None


@app.before_request
def _cap_phien_som():
    """Cấp mã phiên ngay khi mở trang, để nhiều lệnh gọi API cùng lúc dùng chung một mã.
    Nếu cấp muộn hơn, tệp nạp trong giây đầu có thể rơi vào một phiên khác.
    """
    if request.endpoint != "static" and "sid" not in session:
        session["sid"] = str(uuid.uuid4())


def la_may_nay() -> bool:
    """Người dùng mở app ngay trên máy đang chạy nó (không qua mạng LAN hay đường hầm)."""
    return request.remote_addr in ("127.0.0.1", "::1", None) and _ten_mien(request.host) in _TEN_MAY_NAY


def chi_may_nay(f):
    """API đọc/xoá tệp trên ổ đĩa: chỉ phục vụ chính máy đang chạy EchoScope."""
    @wraps(f)
    def wrap(*a, **kw):
        if not la_may_nay():
            return _err("Chức năng này chỉ dùng được trên máy đang chạy EchoScope.", 403)
        return f(*a, **kw)
    return wrap


def la_chu_may() -> bool:
    if not la_may_nay():
        return False
    env = os.environ.get("ECHOSCOPE_CHU_MAY")
    if env in ("0", "1"):
        return env == "1"
    return os.path.isfile(OWNER_FLAG)


def chi_chu_may(f):
    """Trang/API chỉ dành cho chủ máy: người khác nhận 404 như thể không tồn tại."""
    @wraps(f)
    def wrap(*a, **kw):
        if not la_chu_may():
            abort(404)
        return f(*a, **kw)
    return wrap
os.makedirs(SESSION_CACHE_DIR, exist_ok=True)
SESSION_CACHE_MAX_AGE_DAYS = 7


def _session_cache_path(sid: str) -> str:
    return os.path.join(SESSION_CACHE_DIR, f"{sid}.pkl")


_LEGACY_SESSION_KEYS = ("model", "scaler", "feature_df", "train_history", "feature_df_tich_luy", "train_config_used",
                        "chat_train_config", "chat_train_messages", "assistant_messages")


def _load_session_cache(sid: str) -> dict:
    """Nạp lại trạng thái phiên từ đĩa khi bộ nhớ không có (ví dụ sau khi khởi động lại).
    Cache phụ thuộc phiên bản thư viện lúc lưu, nên nếu đọc lỗi thì xoá file cache đó và coi như phiên trống.
    """
    path = _session_cache_path(sid)
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "rb") as f:
            data = pickle.load(f)
        if not isinstance(data, dict):
            return {}
        for k in _LEGACY_SESSION_KEYS:
            data.pop(k, None)
        return data
    except Exception:
        traceback.print_exc()
        try:
            os.remove(path)
        except OSError:
            pass
        return {}


def _cleanup_old_session_cache() -> None:
    """Xoá file cache của phiên quá SESSION_CACHE_MAX_AGE_DAYS ngày. Mỗi lần gọi chỉ chạy với xác suất thấp."""
    if random.random() >= 0.01:
        return
    cutoff = time.time() - SESSION_CACHE_MAX_AGE_DAYS * 86400
    try:
        for name in os.listdir(SESSION_CACHE_DIR):
            path = os.path.join(SESSION_CACHE_DIR, name)
            try:
                if os.path.isfile(path) and os.path.getmtime(path) < cutoff:
                    os.remove(path)
            except OSError:
                pass
    except OSError:
        pass


def _sid() -> str:
    if "sid" not in session:
        session["sid"] = str(uuid.uuid4())
    sid = session["sid"]
    if sid not in SESSION_STORE:
        SESSION_STORE[sid] = _load_session_cache(sid)
    _cleanup_old_session_cache()
    return sid


def _state() -> dict:
    return SESSION_STORE[_sid()]


@app.after_request
def _persist_session_store(response):
    """Ghi trạng thái phiên xuống đĩa sau mỗi request.

    Dùng after_request vì nhiều route sửa trực tiếp dict hoặc list nằm sâu bên trong trạng thái, theo dõi phép gán
    ở cấp ngoài sẽ bỏ sót các thay đổi đó.

    Request hỏi tiến độ đặt flask_g.skip_persist để không ghi lại đồ thị lớn mỗi giây. Lần hỏi cuối, khi đã xong,
    vẫn ghi bình thường.
    """
    if flask_g.get("skip_persist"):
        return response
    sid = session.get("sid")
    if sid and sid in SESSION_STORE:
        if request.method != "GET" or _state_fingerprint(sid) != _PERSIST_FP.get(sid):
            _mark_dirty(sid)
    return response


_NO_PERSIST_KEYS = {"account_table", "flow_index", "flow_cache", "user_profile_cache", "_summary_cache", "_col_info_cache", "_reduce_info_cache", "_plan_cache"}
_PERSIST_DEBOUNCE = 3.0
_PERSIST_DIRTY: dict = {}
_PERSIST_FP: dict = {}
_PERSIST_LOCK = threading.Lock()
_PERSIST_WAKE = threading.Event()


def _state_fingerprint(sid: str):
    st = SESSION_STORE.get(sid) or {}
    try:
        return frozenset((k, id(v)) for k, v in list(st.items()))
    except RuntimeError:
        return None


def _mark_dirty(sid: str) -> None:
    with _PERSIST_LOCK:
        _PERSIST_DIRTY.setdefault(sid, time.time())
    _PERSIST_WAKE.set()


def _persist_loop():
    while True:
        _PERSIST_WAKE.wait(timeout=5)
        _PERSIST_WAKE.clear()
        time.sleep(_PERSIST_DEBOUNCE)
        with _PERSIST_LOCK:
            sids = list(_PERSIST_DIRTY)
            _PERSIST_DIRTY.clear()
        for sid in sids:
            if sid in SESSION_STORE:
                _write_session_cache(sid)


def _start_persist_thread():
    if not getattr(_start_persist_thread, "started", False):
        _start_persist_thread.started = True
        threading.Thread(target=_persist_loop, name="session-persist", daemon=True).start()


_start_persist_thread()


def _flush_dirty_sessions():
    """Tắt app (Ctrl+C) trong lúc còn phiên chưa ghi → ghi nốt, không mất kết quả vừa làm."""
    with _PERSIST_LOCK:
        sids = list(_PERSIST_DIRTY)
        _PERSIST_DIRTY.clear()
    for sid in sids:
        if sid in SESSION_STORE:
            _write_session_cache(sid)


import atexit as _atexit
_atexit.register(_flush_dirty_sessions)
try:
    import signal as _signal
    if threading.current_thread() is threading.main_thread():
        _signal.signal(_signal.SIGTERM, lambda *_: sys.exit(0))
except Exception:
    pass


def _write_session_cache(sid: str) -> None:
    """Ghi state phiên xuống đĩa an toàn khi có luồng nền (job) đang sửa state cùng lúc:
    pickle một bản sao nông (thử lại nếu dict con đổi kích thước giữa chừng), ghi ra file tạm
    rồi os.replace — lỗi giữa chừng không bao giờ để lại file cache bị cắt dở."""
    data = None
    for _ in range(3):
        try:
            snap = {k: v for k, v in list(SESSION_STORE[sid].items()) if k not in _NO_PERSIST_KEYS}
            _PERSIST_FP[sid] = _state_fingerprint(sid)
            data = pickle.dumps(snap, protocol=pickle.HIGHEST_PROTOCOL)
            break
        except RuntimeError:
            time.sleep(0.05)
        except Exception:
            traceback.print_exc()
            return
    if data is None:
        return
    path = _session_cache_path(sid)
    tmp = f"{path}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except Exception:
        traceback.print_exc()
        try:
            os.remove(tmp)
        except OSError:
            pass


def _de_hieu(e) -> str:
    """Lỗi kỹ thuật → câu người dùng hiểu được kèm cách sửa; chi tiết chỉ in ở cửa sổ chạy app."""
    if not isinstance(e, (dl.DataValidationError, ValueError)) or type(e).__name__ == "UnicodeDecodeError":
        print(f"[chi tiết lỗi] {type(e).__name__}: {e}")
    return fchk.loi_de_hieu(e)


def _err(msg, code=400):
    return jsonify({"loi": msg}), code


def _num(v, default, cast=int):
    """Ép số an toàn cho tham số người dùng gửi lên ('abc', '', None → mặc định) — trước
    đây int('abc') ném ValueError và trả lỗi 500."""
    try:
        return cast(v) if v not in (None, "") else default
    except (TypeError, ValueError):
        return default


def _social_summary(st: dict) -> dict:
    """Tóm tắt dataset đang nạp, nhớ theo đúng đối tượng DataFrame — mọi trang đều gọi
    /api/current_summary; dataset 1 triệu dòng mất ~1–1,5 giây mỗi lần tính lại."""
    df = st.get("social_df")
    c = st.get("_summary_cache")
    if c and c[0] is df:
        return dict(c[1])
    s = dl.dataframe_summary(df, "social")
    st["_summary_cache"] = (df, s)
    return dict(s)


def _arg_int(name: str, default: int) -> int:
    return _num(request.args.get(name), default)


def _file_ctx(st: dict) -> dict | None:
    """File dataset phiên đang dùng (cho trường "tep" của nhật ký) hoặc None."""
    sf = st.get("social_df_stored")
    if not sf:
        return None
    ten = st.get("social_df_filename") or freg.load_registry().get(sf, {}).get("ten_goc")
    df = st.get("social_df")
    return {"stored_filename": sf, "ten_goc": ten, "so_dong": len(df) if df is not None else None}


def _log(action: str, chi_tiet: dict | None = None, tep="auto", st: dict | None = None, sid: str | None = None):
    """Ghi nhật ký hành động cho trang Lưu trữ dữ liệu. Lỗi khi ghi không ảnh hưởng luồng chính.

    tep="auto": lấy file đang dùng của phiên cho các hành động trong alog.ACTIONS_THEO_FILE, truyền dict hoặc None
    để ghi đè. Luồng nền phải truyền st và sid vì không gọi được _state().
    """
    try:
        if tep == "auto":
            tep = _file_ctx(st if st is not None else _state()) if action in alog.ACTIONS_THEO_FILE else None
        alog.log_action(action, chi_tiet, session_id=sid if sid is not None else session.get("sid"), tep=tep)
    except Exception:
        traceback.print_exc()


def _running_job(sid: str, kind: str):
    job = _find_job(sid, None, kind)
    return job if job is not None and job["status"] == "running" else None


_TAS_SHORT = ("analysis_id", "stored_filename", "tao_luc", "trang_thai", "phuong_phap", "che_do", "cau_hinh", "thong_ke", "da_loc")


def _tas_info(meta: dict, metas: list | None = None) -> dict:
    """Thông tin bản đã lưu kèm vào result (dải thông tin phía trên kết quả)."""
    info = {k: meta.get(k) for k in _TAS_SHORT}
    info["danh_sach"] = [{k: m.get(k) for k in _TAS_SHORT} for m in (metas or [meta])]
    return info


def _put_ai_result(st: dict, stored: str, result: dict, ai_config: dict, che_do: str) -> None:
    pending = st.get("pending_uploads", {}).get(stored)
    if che_do == "tep_cho" and pending is not None:
        pending["ai_result"], pending["ai_config"] = result, ai_config
        st.pop("ai_result_session", None)
        st.pop("ai_config_session", None)
    else:
        st["ai_result_session"], st["ai_config_session"] = result, ai_config
        if pending is not None:
            pending.pop("ai_result", None)
            pending.pop("ai_config", None)


def _restore_topic_analysis(st: dict, stored: str, path: str, so_dong_tho: int | None = None,
                            so_dong_phien: int | None = None, after_mapping: bool = False,
                            analysis_id: str | None = None) -> dict | None:
    """Khôi phục kết quả "AI phân tích chủ đề" đã lưu của file vào phiên (đúng chỗ
    api_upload_page_state đọc). Trả phan_tich_cu hoặc None (chưa từng phân tích /
    đang có phân tích chạy nền — không khôi phục đè lên)."""
    try:
        if _running_job(_sid(), "ai_topic") is not None:
            return None
        metas = tas.list_for(stored)
        for m in metas:
            tas.validate(m, path, so_dong_phien if m.get("che_do") == "phien" else so_dong_tho)
        if after_mapping:
            metas = [m for m in metas if (m.get("dau_van_tay") or {}).get("so_dong") == so_dong_phien]
        if not metas:
            return None
        chosen = next((m for m in metas if m["analysis_id"] == analysis_id), None) if analysis_id else None
        chosen = chosen or next((m for m in metas if m["trang_thai"] == "con_hieu_luc"), metas[0])
        data = tas.load(chosen["analysis_id"])
        if data is None:
            return None
        result, ai_config, meta = data
        result["tu_bo_nho"] = True
        result["luc_phan_tich"] = meta.get("tao_luc")
        result["thong_tin_luu"] = _tas_info({**meta, "trang_thai": chosen["trang_thai"]}, metas)
        _put_ai_result(st, stored, result, ai_config, "phien" if after_mapping else meta.get("che_do", "tep_cho"))
        _log("dung_lai_phan_tich_chu_de", {"analysis_id": chosen["analysis_id"], "trang_thai": chosen["trang_thai"],
                                          "tom_tat": f"bản {chosen['trang_thai']} lúc {meta.get('tao_luc', '')[:16]}"},
             tep={"stored_filename": stored, "ten_goc": meta.get("ten_goc"), "so_dong": so_dong_phien or so_dong_tho})
        return {"analysis_id": chosen["analysis_id"], "danh_sach": metas, "dang_hien": chosen["analysis_id"],
                "trang_thai": chosen["trang_thai"], "tu_bo_nho": True}
    except Exception:
        traceback.print_exc()
        return None


def _dung_viec_cua_bo_cu(st: dict) -> None:
    """Dừng các tác vụ của bộ dữ liệu trước khi nạp bộ khác, tránh kết quả bộ này hiện dưới tên bộ kia."""
    st.pop("_da_dung_lan_chay", None)
    for job in list(JOBS.values()):
        if job["status"] == "running" and job["kind"] in ("pipeline", "baselines", "method_compare") \
                and SESSION_STORE.get(job["sid"]) is st:
            _cancel_job(job)
            if job["kind"] == "pipeline":
                st["_da_dung_lan_chay"] = job.get("ten_du_lieu") or "bộ trước"


_LUOT_NAP: dict = {}
_LUOT_LOCK = threading.Lock()


def _khoa_luot(ma=None):
    ma = str(ma or request.headers.get("X-Ma-Luot") or "")[:64]
    return (_sid(), ma) if ma else None


def _ghi_luot(khoa, tt: str) -> None:
    _LUOT_NAP[khoa] = tt
    while len(_LUOT_NAP) > 500:
        _LUOT_NAP.pop(next(iter(_LUOT_NAP)))


def _luot_bi_huy(chot: bool = False) -> bool:
    """True nếu lượt này đã bị huỷ. chot=True: chưa bị huỷ thì chốt luôn, từ đây không huỷ được nữa."""
    khoa = _khoa_luot()
    if khoa is None:
        return False
    with _LUOT_LOCK:
        if _LUOT_NAP.get(khoa) == "huy":
            return True
        if chot:
            _ghi_luot(khoa, "xong")
    return False


def _tra_loi_huy(save_path: str, tep_moi: bool):
    if tep_moi:
        freg.unregister(os.path.basename(save_path))
        try:
            os.remove(save_path)
        except OSError:
            pass
    return _err("Đã hủy thao tác.", 409)


@app.route("/api/huy_luot", methods=["POST"])
def api_huy_luot():
    """huy_duoc=False: dữ liệu mới đã được đưa vào dùng trước khi lệnh huỷ tới."""
    khoa = _khoa_luot((request.get_json(silent=True) or {}).get("ma"))
    if khoa is None:
        return _err("Thiếu mã lượt.")
    with _LUOT_LOCK:
        xong = _LUOT_NAP.get(khoa) == "xong"
        if not xong:
            _ghi_luot(khoa, "huy")
    return jsonify({"ok": True, "huy_duoc": not xong})


def _mark_dataset_loaded(st: dict, stored_filename: str | None = None) -> None:
    """Đánh dấu dataset trong phiên vừa được nạp/đổi: nhớ file vật lý tương ứng
    (nếu có) và đặt lại trạng thái "chưa xác nhận" — người dùng cần bấm "Xác
    nhận dùng dataset này" để ghi vào lịch sử (xem /api/confirm_dataset)."""
    _dung_viec_cua_bo_cu(st)
    st["social_df_stored"] = stored_filename
    st["social_df_confirmed"] = False
    st["social_df_da_loc"] = False
    st["ma_bo"] = uuid.uuid4().hex
    for k in (*PIPELINE_RESULT_KEYS, *USER_CENTRIC_KEYS):
        if k != "topic_cache":
            st.pop(k, None)
    st.pop("social_df_rut_gon", None)
    st.pop("nhan_can_hoi", None)


def _tom_tat_moi(st: dict, df, cot_nhan) -> dict:
    """Tóm tắt bộ vừa nạp; nhãn ghi 0/1 hoặc true/false thì kèm "hoi_nhan" để trang Nạp dữ liệu hỏi người dùng."""
    hoi = dl.nhan_can_hoi(cot_nhan)
    if hoi:
        st["nhan_can_hoi"] = hoi
    return {**dl.dataframe_summary(df, "social"), "hoi_nhan": hoi}


def _resolve_node(st: dict, node_or_code: str):
    """Chấp nhận cả ID thật lẫn mã đã hoá (U0001...) khi tra cứu 1 người dùng."""
    partition = st.get("partition") or {}
    if node_or_code in partition:
        return node_or_code
    social_df = st.get("social_df")
    if social_df is not None:
        code_map = ucodec.build_code_map(social_df, "social")
        reverse = {v: k for k, v in code_map.items()}
        real = reverse.get(node_or_code.upper()) or reverse.get(node_or_code)
        if real is not None and real in partition:
            return real
    return None


def _match_community(raw, partition: dict):
    """Khớp id cộng đồng từ JSON với khoá thật trong partition (có thể là numpy int/str)."""
    if raw is None:
        return None
    ids = set(partition.values())
    if raw in ids:
        return raw
    for cid in ids:
        if str(cid) == str(raw):
            return cid
    return None


_CODE_MAP_CACHE: dict = {}


def _code_map(st: dict) -> dict:
    """Bảng mã U0001… của dataset hiện tại, cache theo id(social_df) (không lưu vào phiên)."""
    df = st.get("social_df")
    if df is None:
        return {}
    key = (id(df), len(df))
    if key not in _CODE_MAP_CACHE:
        _CODE_MAP_CACHE.clear()
        _CODE_MAP_CACHE[key] = ucodec.build_code_map(df, "social")
    return _CODE_MAP_CACHE[key]


def _display_code(st: dict, node) -> str:
    return _code_map(st).get(node) or str(node)


def _json_safe(obj):
    """Ép numpy/khoá không phải chuỗi về kiểu JSON thuần."""
    import numpy as np
    if isinstance(obj, dict):
        return {(k if isinstance(k, str) else str(_json_safe(k))): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return None if (f != f or f in (float("inf"), float("-inf"))) else f
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


@app.route("/")
def index():
    return redirect(url_for("page_upload"))


@app.route("/upload")
def page_upload():
    return render_template("upload.html", extensions=dl.supported_extensions())


@app.route("/graph")
def page_graph():
    return render_template("graph.html")


@app.route("/echo")
def page_echo():
    return render_template("echo.html")


@app.route("/data-view")
def page_data_view():
    return render_template("data_view.html")


@app.route("/baselines")
def page_baselines():
    lib = {k: ecm.co_goi(k) for k in ("cdlib", "pymetis", "infomap")}
    du_kien = {"CON": "Ngưỡng 0,7 chọn theo MPR; bài gốc không nêu ngưỡng",
               "MPR": None if lib["cdlib"] else "Eva → Louvain (thiếu gói cdlib)",
               "CIN": "Bài gốc đọc buồng từ bản đồ mật độ (x, xᴺ), không có ngưỡng; ngưỡng τ là phỏng theo",
               "RWC": None if lib["pymetis"] else "METIS → Kernighan–Lin (thiếu gói pymetis)", "INF": None}
    info = {"phuong_phap": {ma: {"ma": ma, **ecm.THONG_TIN[ma],
                                 **({"ap_dung": False, "ly_do": "Thiếu gói infomap — cài `pip install infomap` để bật"}
                                    if ma == "INF" and not lib["infomap"] else {})} for ma in ecm.MA},
            "khao_sat": ecm.KHAO_SAT, "tham_khao": ecm.THAM_KHAO, "phong_theo_du_kien": du_kien, "thu_vien": lib}
    return render_template("baselines.html", ec_info=info)


@app.route("/analyze")
def page_analyze():
    return render_template("analyze.html")


@app.context_processor
def _ctx_chu_may():
    return {"la_chu_may": la_chu_may(), "la_may_nay": la_may_nay()}


@app.route("/luu-tru-du-lieu")
@chi_chu_may
def page_archive():
    return render_template("archive.html")


@app.route("/thong-tin-ai")
def page_ai_info():
    return render_template("ai_info.html")


@app.route("/kiem-thu-mo-hinh")
def page_test_models():
    return render_template("kiem_thu_mo_hinh.html")


@app.route("/api/load_sample", methods=["POST"])
def api_load_sample():
    payload = request.get_json(force=True) or {}
    dataset_type = "social"
    st = _state()
    try:
        n_comm = int(payload.get("n_communities", 5))
        upc = int(payload.get("users_per_community", 25))
        ratio = float(payload.get("echo_community_ratio", 0.4))
    except (TypeError, ValueError):
        return _err("Tham số dữ liệu mẫu phải là số.")
    minh_hoa = payload.get("kich_ban") == "minh_hoa"
    if not (2 <= n_comm <= 50 and 5 <= upc <= 500 and 0.0 <= ratio <= 1.0):
        return _err("Tham số dữ liệu mẫu ngoài miền cho phép: 2–50 cộng đồng, 5–500 người/cộng đồng, tỷ lệ buồng 0–1.")
    try:
        if minh_hoa:
            from core.validation import scenarios as kb
            df = dl.load_dataframe(kb.generate("S4", 42, n_buong=2, n_nen=300).df, dataset_type)
        else:
            df = sample.generate_social_sample(
                n_communities=n_comm,
                users_per_community=upc,
                echo_community_ratio=ratio,
            )
        st["social_df"] = df
        st["social_df_auto_cols"] = []
        st["social_df_filename"] = "(dữ liệu mẫu, cấy sẵn 2 buồng)" if minh_hoa else "(dữ liệu mẫu sinh tự động)"
        _mark_dataset_loaded(st, None)
        _log("load_sample", {"n_communities": payload.get("n_communities"),
                              "users_per_community": payload.get("users_per_community"),
                              "so_dong": len(df)})
        return jsonify({
            "ok": True,
            "dataset_type": dataset_type,
            "summary": dl.dataframe_summary(df, dataset_type),
            "so_dong": len(df),
        })
    except Exception as e:
        return _err(f"Lỗi sinh dữ liệu mẫu: {_de_hieu(e)}")


def _ingest_uploaded_file(st: dict, save_path: str, dataset_type: str, original_filename: str,
                           nguon: str = "upload", local_source_path: str | None = None):
    """
    Thân xử lý dùng chung cho mọi cách đưa file vào hệ thống (tải qua trình
    duyệt trong api_upload(), hoặc chọn từ thư mục dataset cục bộ trong
    api_add_local_dataset()): đọc raw, kiểm cột thiếu, gợi ý cột, rồi hoặc nạp
    thẳng (đủ cột) hoặc giữ lại chờ điều chỉnh cột (thiếu cột).
    """
    try:
        raw_df = cm.read_raw(save_path)
    except Exception as e:
        try:
            os.remove(save_path)
        except OSError:
            pass
        return _err(f"Không đọc được tệp: {_de_hieu(e)}")

    ten_luu = os.path.basename(save_path)
    tep_moi = nguon in ("upload", "add_local_dataset") and ten_luu not in freg.load_registry()
    if _luot_bi_huy():
        return _tra_loi_huy(save_path, tep_moi)
    if len(raw_df) == 0:
        if ten_luu not in freg.load_registry():
            os.remove(save_path)
        return _err(f"Tệp '{original_filename}' chỉ có dòng tiêu đề, không có dòng dữ liệu nào nên không được nạp. "
                    "Cách sửa: mở tệp kiểm tra, xuất lại từ nguồn cho có dữ liệu rồi nạp lại.")
    trung = None
    if nguon in ("upload", "add_local_dataset") and ten_luu not in freg.load_registry():
        cu = fchk.tim_trung(UPLOAD_DIR, ten_luu)
        if cu and cu in freg.load_registry():
            meta_cu = freg.load_registry()[cu]
            trung = {"ten_goc": meta_cu.get("ten_goc") or cu, "them_luc": meta_cu.get("them_luc")}
            os.remove(save_path)
            tep_moi = False
            save_path = os.path.join(UPLOAD_DIR, cu)
            local_source_path = local_source_path or meta_cu.get("local_source_path")
            original_filename = trung["ten_goc"]
    co_nhan_ngau_nhien = fchk.nhan_ngau_nhien(raw_df)
    if co_nhan_ngau_nhien:
        raw_df["label"] = dl.KHONG_NHAN
    missing = cm.missing_required_columns(raw_df, dataset_type)
    goi_y_cot = ta.detect_columns(raw_df)

    if _luot_bi_huy():
        return _tra_loi_huy(save_path, tep_moi)
    freg.register(os.path.basename(save_path), original_filename, dataset_type, nguon,
                  local_source_path=local_source_path)

    if not missing:
        try:
            df = dl.load_dataframe(raw_df, dataset_type)
        except dl.DataValidationError as e:
            return _err(_de_hieu(e))
        if len(df) == 0:
            return _err(f"Tệp '{original_filename}' không còn dòng nào dùng được sau khi bỏ dòng thiếu dữ liệu. "
                        "Cách sửa: kiểm tra các cột source, target, relation, event_id, label, timestamp có để trống không.")

        if _luot_bi_huy(chot=True):
            return _tra_loi_huy(save_path, tep_moi)
        key = "social_df"
        st[key] = df
        st[f"{key}_auto_cols"] = []
        st[f"{key}_filename"] = original_filename
        st.pop("sim_references", None)
        _mark_dataset_loaded(st, os.path.basename(save_path))

        temp_id = os.path.basename(save_path)
        st.setdefault("pending_uploads", {})[temp_id] = {
            "path": save_path, "dataset_type": dataset_type, "filename": original_filename, "trung": bool(trung),
        }
        freg.set_last_active(temp_id, dataset_type)

        _log(nguon, {"ten_file": original_filename, "so_dong": len(df), "can_dieu_chinh": False})
        st.pop("ai_result_session", None)
        st.pop("ai_config_session", None)
        phan_tich_cu = _restore_topic_analysis(st, temp_id, save_path, so_dong_tho=len(raw_df), so_dong_phien=len(df))
        return jsonify({
            "ok": True, "can_dieu_chinh": False, "temp_id": temp_id,
            "dataset_type": dataset_type,
            "cot_hien_co": list(raw_df.columns),
            "goi_y_cot": goi_y_cot,
            "summary": _tom_tat_moi(st, df, raw_df["label"]),
            "so_dong": len(df),
            "phan_tich_cu": phan_tich_cu,
            "trung": trung, "nhan_ngau_nhien": co_nhan_ngau_nhien,
            "da_dung_lan_chay": st.pop("_da_dung_lan_chay", None),
        })

    if _luot_bi_huy(chot=True):
        return _tra_loi_huy(save_path, tep_moi)
    temp_id = os.path.basename(save_path)
    st.setdefault("pending_uploads", {})[temp_id] = {
        "path": save_path, "dataset_type": dataset_type, "filename": original_filename, "trung": bool(trung),
    }
    _log(nguon, {"ten_file": original_filename, "so_dong": len(raw_df), "can_dieu_chinh": True,
                 "cot_thieu": missing},
         tep={"stored_filename": temp_id, "ten_goc": original_filename, "so_dong": len(raw_df)})
    return jsonify({**_mapping_panel_payload(raw_df, dataset_type, missing, temp_id), "trung": trung})


def _mapping_panel_payload(raw_df, dataset_type: str, missing: list, temp_id: str) -> dict:
    """Cấu trúc JSON của khung 'Điều chỉnh cột dữ liệu' — tách riêng để dùng
    lại được ở cả lúc vừa tải file lên (_ingest_uploaded_file) lẫn lúc khôi
    phục trạng thái trang sau khi rời đi rồi quay lại (api_upload_page_state)."""
    return {
        "ok": True, "can_dieu_chinh": True, "temp_id": temp_id,
        "dataset_type": dataset_type,
        "cot_hien_co": list(raw_df.columns),
        "cot_thieu": missing,
        "mau_du_lieu": raw_df.head(6).fillna("").astype(str).to_dict(orient="records"),
        "goi_y_chien_luoc": cm.suggest_autofill(dataset_type, missing),
        "khong_the_tu_sinh": sorted(cm.NOT_AUTOFILLABLE.get(dataset_type, set()) & set(missing)),
        "goi_y_cot": ta.detect_columns(raw_df),
        "mo_ta_cot_thieu": cm.COLUMN_DESCRIPTIONS.get(dataset_type, {}),
        "goi_y_nguon_cot_thieu": cm.suggest_column_sources(raw_df, missing),
        "so_dong": len(raw_df),
    }


MAX_GOP_FILE = 20


def _gop_file(paths: list, names: list) -> tuple:
    """Gộp nhiều file thành 1 dataset: đọc từng file, nối dòng (hợp các cột), thêm cột `file_goc` ghi
    file nguồn của từng dòng, lưu thành 1 CSV mới trong uploads. Trả (đường dẫn, tên hiển thị, thông tin gộp)."""
    import pandas as pd
    dfs, cot = [], []
    for p, n in zip(paths, names):
        d = cm.read_raw(p)
        d["file_goc"] = n
        dfs.append(d)
        cot.append(set(d.columns))
    chung = set.intersection(*cot)
    khac = sorted(set.union(*cot) - chung)
    df = pd.concat(dfs, ignore_index=True, sort=False)
    save_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}.csv")
    df.to_csv(save_path, index=False)
    ten = f"Gộp {len(names)} tệp: " + ", ".join(names[:3]) + (f" và {len(names) - 3} tệp khác" if len(names) > 3 else "")
    info = {"so_file": len(names), "ten_file": names, "so_dong_tung_file": [len(d) for d in dfs],
            "cot_khong_chung": khac}
    return save_path, ten, info


def _ingest_gop(st: dict, paths: list, names: list, nguon: str):
    """Gộp rồi đưa qua đúng luồng nạp 1 file (_ingest_uploaded_file); gắn thông tin gộp vào phản hồi."""
    try:
        save_path, ten, info = _gop_file(paths, names)
    except Exception as e:
        return _err(f"Không gộp được các tệp: {_de_hieu(e)}")
    resp = _ingest_uploaded_file(st, save_path, "social", ten, nguon=nguon)
    if isinstance(resp, tuple):
        return resp
    data = resp.get_json()
    data["gop"] = info
    return jsonify(data)


@app.route("/api/upload", methods=["POST"])
def api_upload():
    """Nhận file tải lên. Đủ cột bắt buộc thì xử lý luôn. Thiếu cột thì trả thông tin để giao diện mở bước
    "Điều chỉnh cột dữ liệu", sau đó hoàn tất qua /api/finalize_mapping.
    """
    st = _state()
    dataset_type = "social"
    files = [f for f in request.files.getlist("file") if f and f.filename]
    if len(files) > 1:
        if len(files) > MAX_GOP_FILE:
            return _err(f"Chỉ gộp tối đa {MAX_GOP_FILE} tệp mỗi lần.")
        paths, names = [], []
        for f in files:
            ext = os.path.splitext(f.filename)[1].lower()
            if ext not in dl.LOADER_REGISTRY:
                return _err(f"Chưa đọc được tệp '{f.filename}' (đuôi '{ext}'). Cách sửa: lưu thành {', '.join(dl.supported_extensions())} rồi nạp lại.")
            p = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}{ext}")
            f.save(p)
            paths.append(p); names.append(f.filename)
        try:
            return _ingest_gop(st, paths, names, "upload")
        finally:
            for p in paths:
                try:
                    os.remove(p)
                except OSError:
                    pass
    file = request.files.get("file")
    if file is None or file.filename == "":
        return _err("Chưa chọn tệp.")
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in dl.LOADER_REGISTRY:
        return _err(
            f"Chưa đọc được tệp đuôi '{ext}'. Cách sửa: lưu dữ liệu thành một trong các dạng "
            f"{', '.join(dl.supported_extensions())} rồi nạp lại."
        )
    save_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}{ext}")
    file.save(save_path)
    return _ingest_uploaded_file(st, save_path, dataset_type, file.filename)


def _picker_state() -> dict:
    st = aps.get("picker") or {}
    folder = st.get("folder")
    if folder and not os.path.isdir(folder):
        folder, sel = None, None
    else:
        sel = st.get("selected_file")
    return {"folder": folder, "selected_file": sel, "single_file": st.get("single_file"),
            "recent": [p for p in st.get("recent", []) if p and os.path.isdir(p)][:8]}


def _save_picker_state(**kw) -> dict:
    cur = _picker_state()
    for k, v in kw.items():
        cur[k] = v
    folder = kw.get("folder")
    if folder:
        rec = [f for f in cur.get("recent", []) if f != folder]
        cur["recent"] = ([folder] + rec)[:8]
    aps.save({"picker": cur})
    return cur


def _fs_roots() -> list:
    roots = []
    if os.name == "nt":
        import string
        for letter in string.ascii_uppercase:
            d = f"{letter}:\\"
            if os.path.exists(d):
                roots.append({"name": f"Ổ {letter}:", "path": d})
    else:
        roots.append({"name": "/", "path": "/"})
    home = os.path.expanduser("~")
    roots.append({"name": "Thư mục người dùng", "path": home})
    for sub in ("Downloads", "Desktop", "Documents"):
        p = os.path.join(home, sub)
        if os.path.isdir(p):
            roots.append({"name": sub, "path": p})
    return roots


def _file_info(path: str) -> dict:
    stat = os.stat(path)
    ext = os.path.splitext(path)[1].lower()
    return {"name": os.path.basename(path), "path": path, "size": stat.st_size,
            "mtime": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
            "ext": ext, "supported": ext in dl.LOADER_REGISTRY}


@app.route("/api/fs/roots")
@chi_may_nay
def api_fs_roots():
    root = aps.dataset_root()
    return jsonify({"ok": True, "roots": _fs_roots(), "state": _picker_state(),
                    "dataset_root": root if os.path.isdir(root) else None,
                    "extensions": dl.supported_extensions()})


@app.route("/api/fs/list")
@chi_may_nay
def api_fs_list():
    path = (request.args.get("path") or "").strip()
    if not path:
        return _err("Thiếu đường dẫn thư mục.")
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isdir(path):
        return _err(f"Không tìm thấy thư mục: {path}", 404)
    dirs, files = [], []
    try:
        with os.scandir(path) as it:
            for e in it:
                if e.name.startswith(".") or e.name.startswith("$"):
                    continue
                try:
                    if e.is_dir(follow_symlinks=False):
                        dirs.append({"name": e.name, "path": e.path})
                    elif e.is_file():
                        ext = os.path.splitext(e.name)[1].lower()
                        if ext in dl.LOADER_REGISTRY:
                            st_ = e.stat()
                            files.append({"name": e.name, "path": e.path, "size": st_.st_size, "ext": ext,
                                          "mtime": datetime.fromtimestamp(st_.st_mtime).isoformat(timespec="seconds")})
                except OSError:
                    continue
    except PermissionError:
        return _err(f"Không có quyền đọc thư mục: {path}", 403)
    dirs.sort(key=lambda d: d["name"].lower())
    files.sort(key=lambda f: f["name"].lower())
    parts = []
    acc = path
    while True:
        base = acc.rstrip("\\/")
        parts.append({"name": os.path.basename(base) or acc, "path": acc})
        nxt = os.path.dirname(base) if base else acc
        if os.name == "nt" and len(nxt) == 2 and nxt[1] == ":":
            nxt += "\\"
        if not nxt or nxt == acc or len(parts) > 60:
            break
        acc = nxt
    parts.reverse()
    parent = parts[-2]["path"] if len(parts) >= 2 else None
    return jsonify({"ok": True, "path": path, "parent": parent, "crumbs": parts,
                    "dirs": dirs[:1500], "files": files[:3000], "truncated": len(files) > 3000})


@app.route("/api/picker_state", methods=["GET", "POST"])
@chi_may_nay
def api_picker_state():
    if request.method == "POST":
        payload = request.get_json(force=True) or {}
        upd = {k: payload[k] for k in ("folder", "selected_file", "single_file") if k in payload}
        return jsonify({"ok": True, "state": _save_picker_state(**upd)})
    return jsonify({"ok": True, "state": _picker_state()})


def _existing_copy_of(src: str) -> str | None:
    """File trên máy đã từng được thêm và bản sao trong uploads còn y nguyên (copy2 giữ
    mtime; cùng kích thước + mtime) -> dùng lại đúng stored_filename đó để khôi phục
    được kết quả phân tích chủ đề đã lưu. File gốc hoặc bản sao đã đổi -> None (sao chép mới)."""
    try:
        st_src = os.stat(src)
        for stored, meta in freg.load_registry().items():
            if os.path.abspath(meta.get("local_source_path") or "") != src:
                continue
            path = os.path.join(UPLOAD_DIR, stored)
            if os.path.isfile(path):
                st_cp = os.stat(path)
                if st_cp.st_size == st_src.st_size and int(st_cp.st_mtime) == int(st_src.st_mtime):
                    return path
    except OSError:
        pass
    return None


@app.route("/api/fs/add_file", methods=["POST"])
@chi_may_nay
def api_fs_add_file():
    """Thêm 1 file trên máy (đường dẫn tuyệt đối) vào hệ thống: COPY vào
    app/uploads rồi xử lý — file gốc không bị đổi."""
    st = _state()
    payload = request.get_json(force=True) or {}
    ds = [os.path.abspath(str(p).strip()) for p in (payload.get("paths") or []) if str(p).strip()]
    ds = list(dict.fromkeys(ds))
    if len(ds) > 1:
        if len(ds) > MAX_GOP_FILE:
            return _err(f"Chỉ gộp tối đa {MAX_GOP_FILE} tệp mỗi lần.")
        for p in ds:
            if not os.path.isfile(p):
                return _err(f"Không tìm thấy tệp: {p}", 404)
            ext = os.path.splitext(p)[1].lower()
            if ext not in dl.LOADER_REGISTRY:
                return _err(f"Đuôi '{ext}' ({os.path.basename(p)}) chưa hỗ trợ. Hỗ trợ: {', '.join(dl.supported_extensions())}.")
        return _ingest_gop(st, ds, [os.path.basename(p) for p in ds], "add_local_dataset")
    src = (payload.get("path") or (ds[0] if ds else "") or "").strip()
    if not src:
        return _err("Chưa chọn tệp.")
    src = os.path.abspath(src)
    if not os.path.isfile(src):
        return _err(f"Không tìm thấy tệp: {src}", 404)
    ext = os.path.splitext(src)[1].lower()
    if ext not in dl.LOADER_REGISTRY:
        return _err(f"Đuôi '{ext}' chưa hỗ trợ. Hỗ trợ: {', '.join(dl.supported_extensions())}.")
    save_path = _existing_copy_of(src) or os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}{ext}")
    if not os.path.isfile(save_path):
        shutil.copy2(src, save_path)
    which = payload.get("tu")
    if which == "single":
        _save_picker_state(single_file=src)
    else:
        _save_picker_state(selected_file=src)
    return _ingest_uploaded_file(st, save_path, "social", os.path.basename(src), nguon="add_local_dataset",
                                 local_source_path=src)


@app.route("/api/fs/delete_file", methods=["POST"])
@chi_chu_may
def api_fs_delete_file():
    """Xoá thật 1 file trên máy — sao lưu nội dung vào SQLite trước (khôi phục
    ở trang Lưu trữ dữ liệu). Sao lưu lỗi thì không xoá."""
    payload = request.get_json(force=True) or {}
    path = os.path.abspath((payload.get("path") or "").strip() or ".")
    ly_do = str(payload.get("ly_do", "")).strip()[:500]
    if not os.path.isfile(path):
        return _err(f"Không tìm thấy tệp: {path}", 404)
    if os.path.abspath(os.path.dirname(path)) == os.path.abspath(UPLOAD_DIR):
        return _err("Tệp này là bản lưu trong hệ thống — hãy xoá ở trang Lịch sử & tệp.")
    try:
        with open(path, "rb") as f:
            file_bytes = f.read()
        backup_id = bstore.backup_before_delete(os.path.basename(path), os.path.basename(path), "social",
                                                "xoa_tren_may", path, file_bytes, ly_do)
    except Exception as e:
        return _err(f"Không sao lưu được nên CHƯA xoá: {_de_hieu(e)}")
    try:
        os.remove(path)
    except OSError as e:
        return _err(f"Đã sao lưu (mã #{backup_id}) nhưng xoá tệp thất bại: {_de_hieu(e)}")
    stt = _picker_state()
    upd = {}
    if stt.get("selected_file") == path:
        upd["selected_file"] = None
    if stt.get("single_file") == path:
        upd["single_file"] = None
    if upd:
        _save_picker_state(**upd)
    _log("xoa_dataset", {"ten_goc": os.path.basename(path), "duong_dan": path, "backup_id": backup_id, "nguon": "xoa_tren_may"})
    return jsonify({"ok": True, "backup_id": backup_id})


def _tach_ban_rieng(st: dict, temp_id: str) -> str:
    """Tạo bản riêng trước khi ghi đè lên bộ dữ liệu dùng chung (ánh xạ cột, lọc theo chủ đề). File dùng chung giữ
    nguyên. Trả temp_id mới, hoặc temp_id ban đầu nếu không phải bộ dùng chung.
    """
    if not (sds.la_dung_chung(temp_id) or freg.load_registry().get(temp_id, {}).get("nguon") == sds.NGUON
            or st["pending_uploads"][temp_id].get("trung")
            or not temp_id.lower().endswith(".csv")):
        return temp_id
    pend = st["pending_uploads"].pop(temp_id)
    new_id = f"{uuid.uuid4().hex}.csv"
    pend["path"] = os.path.join(UPLOAD_DIR, new_id)
    st["pending_uploads"][new_id] = pend
    return new_id


@app.route("/api/shared_datasets/toggle", methods=["POST"])
@chi_chu_may
def api_shared_datasets_toggle():
    """Chủ máy bật/tắt chia sẻ 1 bộ dữ liệu: bản nén vào app/seed/datasets, commit + push là máy khác có."""
    payload = request.get_json(force=True) or {}
    stored = os.path.basename(str(payload.get("stored_filename") or "").strip())
    if not stored:
        return _err("Thiếu tên tệp.")
    try:
        if payload.get("chia_se"):
            info = sds.share(stored, UPLOAD_DIR)
            _log("chia_se_dataset", {"stored_filename": stored, "ten_goc": info["ten_goc"],
                                     "kich_thuoc_nen": info["kich_thuoc_nen"]})
            return jsonify({"ok": True, "dung_chung": True, "thong_tin": info})
        sds.unshare(stored)
        _log("bo_chia_se_dataset", {"stored_filename": stored})
        return jsonify({"ok": True, "dung_chung": False})
    except ValueError as e:
        return _err(_de_hieu(e))


@app.route("/api/input_files")
def api_input_files():
    """Danh sách file đã đưa vào hệ thống (mới nhất trước) — cho mục Thông tin
    dữ liệu đầu vào: dùng lại / mở thư mục gốc / xoá."""
    try:
        sds.sync(UPLOAD_DIR)
    except Exception:
        traceback.print_exc()
    chung = sds.load_index()
    reg = freg.load_registry()
    last = freg.get_last_active()
    last_name = last["stored_filename"] if last else None
    st = _state()
    may_nay = la_may_nay()
    out = []
    for stored, meta in reg.items():
        p = os.path.join(UPLOAD_DIR, stored)
        if not os.path.isfile(p):
            continue
        src = meta.get("local_source_path") if may_nay else None
        out.append({
            "stored_filename": stored, "ten_goc": meta.get("ten_goc") or stored,
            "them_luc": meta.get("them_luc"), "nguon": meta.get("nguon"),
            "kich_thuoc": os.path.getsize(p),
            "duong_dan_goc": src, "goc_con_ton_tai": bool(src and os.path.isfile(src)),
            "thu_muc_goc": os.path.dirname(src) if src else None,
            "la_gan_nhat": stored == last_name, "dang_dung": stored == st.get("social_df_stored"),
            "dung_chung": stored in chung,
            "co_phan_tich_luu": any(m.get("trang_thai") == "con_hieu_luc" for m in tas.list_for(stored)),
        })
    out.sort(key=lambda r: r.get("them_luc") or "", reverse=True)
    kq, dang_quet = fchk.ket_qua_san(UPLOAD_DIR)
    for r in out:
        r["hong"] = (kq.get(r["stored_filename"]) or {}).get("hong")
    out.sort(key=lambda r: bool(r["hong"]))
    theo_ten = {r["stored_filename"]: r for r in out}
    for nhom in fchk.nhom_trung(kq):
        ds = [theo_ten[n] for n in nhom if n in theo_ten]
        if len(ds) < 2:
            continue
        giu = next((r for r in ds if r["dang_dung"]), None) or theo_ten[_chon_giu([r["stored_filename"] for r in ds])]
        giu["trung"] = [{"stored_filename": r["stored_filename"], "ten_goc": r["ten_goc"], "them_luc": r["them_luc"]}
                        for r in ds if r is not giu]
        for r in ds:
            if r is not giu:
                r["an_vi_trung"] = True
    return jsonify({"ok": True, "file": [r for r in out if not r.get("an_vi_trung")][:200], "dang_quet": dang_quet,
                    "don": _don_dep_danh_sach(kq) if may_nay else None})


def _tep_duoc_giu(n: str) -> bool:
    """Tệp không được dọn: đang dùng ở một phiên, dùng chung, hoặc có kết quả/hồ sơ lưu riêng."""
    if sds.la_dung_chung(n) or freg.load_registry().get(n, {}).get("nguon") == sds.NGUON:
        return True
    for st in list(SESSION_STORE.values()):
        if st.get("social_df_stored") == n:
            return True
    return bool(tas.list_for(n)) or sman.load(n) is not None or n in _load_sim_refs()


def _chon_giu(nhom: list) -> str:
    """Trong nhóm tệp giống hệt nhau, chọn bản giữ lại: bản đang được dùng/có kết quả lưu, rồi bản nạp gần nhất."""
    reg = freg.load_registry()
    return max(nhom, key=lambda n: (_tep_duoc_giu(n), n in reg, reg.get(n, {}).get("them_luc") or ""))


def _don_dep_danh_sach(kq: dict) -> dict:
    """Tệp có thể dọn: {"trung": [...], "hong": [...], "byte": tổng dung lượng thu lại}."""
    reg = freg.load_registry()
    mo_ta = lambda n: {"stored_filename": n, "ten_goc": reg.get(n, {}).get("ten_goc") or n,
                       "kich_thuoc": kq[n]["co"], "them_luc": reg.get(n, {}).get("them_luc")}
    trung = []
    for nhom in fchk.nhom_trung(kq):
        nhom = [n for n in nhom if os.path.isfile(os.path.join(UPLOAD_DIR, n))]
        if len(nhom) < 2:
            continue
        giu = _chon_giu(nhom)
        trung += [{**mo_ta(n), "giu": reg.get(giu, {}).get("ten_goc") or giu, "giu_file": giu}
                  for n in nhom if n != giu and not _tep_duoc_giu(n)]
    hong = [{**mo_ta(n), "ly_do": m["hong"]} for n, m in kq.items()
            if m.get("hong") and not _tep_duoc_giu(n) and os.path.isfile(os.path.join(UPLOAD_DIR, n))]
    return {"trung": trung, "hong": hong, "byte": sum(x["kich_thuoc"] for x in trung + hong)}


@app.route("/api/files/don_dep", methods=["GET", "POST"])
@chi_may_nay
def api_files_don_dep():
    """GET: quét và liệt kê tệp trùng/hỏng trong uploads. POST {"tep": [tên]}: xoá đúng các tệp người dùng đã
    xem và xác nhận. Kiểm tra lại từng tệp ngay trước khi xoá: tệp trùng phải còn một bản giống hệt được giữ,
    tệp hỏng được sao lưu trước. Không đụng tới tệp gốc bên ngoài app/uploads."""
    ds = _don_dep_danh_sach(fchk.quet(UPLOAD_DIR))
    if request.method == "GET":
        return jsonify({"ok": True, **ds})
    chon = {os.path.basename(str(x)) for x in ((request.get_json(force=True) or {}).get("tep") or [])}
    if not chon:
        return _err("Chưa chọn tệp nào để xoá.")
    da_xoa, bo_qua, thu_lai = [], [], 0
    for loai, x in [("trung", x) for x in ds["trung"]] + [("hong", x) for x in ds["hong"]]:
        n = x["stored_filename"]
        if n not in chon:
            continue
        p = os.path.join(UPLOAD_DIR, n)
        try:
            if loai == "trung":
                if fchk.bam(p) != fchk.bam(os.path.join(UPLOAD_DIR, x["giu_file"])):
                    bo_qua.append(x["ten_goc"])
                    continue
            else:
                with open(p, "rb") as f:
                    bstore.backup_before_delete(n, x["ten_goc"], "social", "don_tep_hong", None, f.read(), x["ly_do"])
            last = freg.get_last_active()
            os.remove(p)
            freg.unregister(n)
            if loai == "trung" and last and last.get("stored_filename") == n:
                freg.set_last_active(x["giu_file"], "social")
            else:
                freg.clear_last_active_if_matches(n)
            for st in list(SESSION_STORE.values()):
                (st.get("pending_uploads") or {}).pop(n, None)
            da_xoa.append(n)
            thu_lai += x["kich_thuoc"]
        except Exception as e:
            _de_hieu(e)
            bo_qua.append(x["ten_goc"])
    _log("don_tep", {"so_tep": len(da_xoa), "byte": thu_lai})
    return jsonify({"ok": True, "da_xoa": len(da_xoa), "bo_qua": bo_qua, "byte": thu_lai})


@app.route("/api/reuse_uploaded_file", methods=["POST"])
def api_reuse_uploaded_file():
    """Nạp lại một file đã lưu trong UPLOAD_DIR vào phiên hiện tại, không cần tải lên lần nữa.
    Dùng cho nút "Dùng lại" ở trang Lưu trữ dữ liệu và gợi ý bộ gần nhất ở trang Nạp dữ liệu.
    """
    st = _state()
    payload = request.get_json(force=True) or {}
    stored_filename = os.path.basename((payload.get("stored_filename") or "").strip())
    if not stored_filename:
        return _err("Vui lòng chọn 1 tệp để dùng lại.")

    path = os.path.join(UPLOAD_DIR, stored_filename)
    if (os.path.dirname(os.path.abspath(path)) != os.path.abspath(UPLOAD_DIR)
            or not os.path.isfile(path)):
        return _err(f"Không tìm thấy tệp '{stored_filename}' trên hệ thống (có thể đã bị xoá thủ công).")

    meta = freg.load_registry().get(stored_filename, {})
    original_filename = meta.get("ten_goc", stored_filename)
    dataset_type = meta.get("dataset_type", "social")
    resp = _ingest_uploaded_file(st, path, dataset_type, original_filename, nguon="reuse_uploaded_file")
    refs = _load_sim_refs().get(stored_filename)
    if refs:
        st["sim_references"] = refs
    return resp


@app.route("/api/finalize_mapping", methods=["POST"])
def api_finalize_mapping():
    """Hoàn tất bước điều chỉnh cột: ánh xạ + tự sinh cột thiếu, rồi validate/lưu vào phiên."""
    st = _state()
    payload = request.get_json(force=True) or {}
    temp_id = payload.get("temp_id")
    dataset_type = "social"
    mapping = payload.get("mapping", {})
    autofill_config = payload.get("autofill", {})

    pending = st.get("pending_uploads", {}).get(temp_id)
    if pending is None:
        return _err("Không tìm thấy phiên tải tệp này (có thể đã hết hạn). Hãy tải tệp lên lại.")

    try:
        loi = cm.loi_trung_cot(cm.read_raw(pending["path"], nrows=5).columns, mapping)
    except Exception as e:
        return _err(f"Không đọc được tệp: {_de_hieu(e)}")
    if loi:
        return _err(loi)
    try:
        raw_df = cm.read_raw(pending["path"])
        mapped_df, auto_cols, log = cm.build_mapped_dataframe(raw_df, dataset_type, mapping, autofill_config)
        df = dl.load_dataframe(mapped_df, dataset_type)
        temp_id = _tach_ban_rieng(st, temp_id)
        pending = st["pending_uploads"][temp_id]
        mapped_df.to_csv(pending["path"], index=False)
    except dl.DataValidationError as e:
        return _err(_de_hieu(e))
    except Exception as e:
        traceback.print_exc()
        return _err(f"Lỗi khi hoàn tất ánh xạ cột: {_de_hieu(e)}", 500)
    finally:
        st.get("pending_uploads", {}).pop(temp_id, None)

    key = "social_df"
    st[key] = df
    st[f"{key}_auto_cols"] = auto_cols
    st[f"{key}_filename"] = pending.get("filename")
    _mark_dataset_loaded(st, temp_id)
    freg.register(temp_id, f"{pending.get('filename')} (đã ánh xạ cột)", dataset_type, "finalize_mapping")
    freg.set_last_active(temp_id, dataset_type)

    _log("finalize_mapping", {"ten_file": pending.get("filename"), "so_dong": len(df), "cot_tu_sinh": auto_cols})
    st.pop("ai_result_session", None)
    st.pop("ai_config_session", None)
    phan_tich_cu = _restore_topic_analysis(st, temp_id, pending["path"], so_dong_phien=len(df), after_mapping=True)
    return jsonify({
        "ok": True,
        "dataset_type": dataset_type,
        "summary": _tom_tat_moi(st, df, mapped_df["label"]),
        "so_dong": len(df),
        "phan_tich_cu": phan_tich_cu,
        "cot_tu_sinh": auto_cols,
        "da_dung_lan_chay": st.pop("_da_dung_lan_chay", None),
        "cot_hien_co": list(df.columns),
        "goi_y_cot": ta.detect_columns(df) if dataset_type == "social" else None,
        "log": log,
    })


@app.route("/api/xac_nhan_nhan", methods=["POST"])
def api_xac_nhan_nhan():
    """Người dùng cho biết 1/true trong cột label nghĩa là tin giả hay tin thật → ghi lại nhãn thành fake/real trong bản
    lưu của hệ thống (tệp gốc trên máy không đổi) rồi nạp lại. Bản lưu đã rõ nghĩa nên lần dùng lại sau không hỏi nữa."""
    st = _state()
    mot_la = (request.get_json(force=True) or {}).get("mot_la")
    if mot_la not in ("fake", "real"):
        return _err("Hãy chọn tin giả hoặc tin thật.")
    stored = st.get("social_df_stored")
    if not st.get("nhan_can_hoi") or not stored:
        return _err("Bộ dữ liệu đang dùng không cần xác nhận nhãn. Hãy tải lại trang.")
    ten = st.get("social_df_filename")
    auto_cols = st.get("social_df_auto_cols") or []
    path = os.path.join(UPLOAD_DIR, stored)
    pend = st.setdefault("pending_uploads", {})
    cho_san = stored in pend
    pend.setdefault(stored, {"path": path, "dataset_type": "social", "filename": ten})
    meta = freg.load_registry().get(stored, {})
    moi = stored
    try:
        raw_df = cm.read_raw(path)
        raw_df["label"] = dl.doi_nhan(raw_df["label"], mot_la)
        df = dl.load_dataframe(raw_df, "social")
        moi = _tach_ban_rieng(st, stored)
        tam = pend[moi]["path"] + ".tmp"
        raw_df.to_csv(tam, index=False)
        os.replace(tam, pend[moi]["path"])
    except Exception as e:
        traceback.print_exc()
        return _err(f"Chưa ghi được nhãn: {_de_hieu(e)}", 500)
    finally:
        if not cho_san:
            pend.pop(moi, None)
    st["social_df"] = df
    st["social_df_auto_cols"] = auto_cols
    _mark_dataset_loaded(st, moi)
    st.pop("ai_result_session", None)
    st.pop("ai_config_session", None)
    nguon = meta.get("nguon") if moi == stored else "upload"
    freg.register(moi, meta.get("ten_goc") or ten, "social", nguon or "upload", local_source_path=meta.get("local_source_path"))
    freg.set_last_active(moi, "social")
    _log("xac_nhan_nhan", {"ten_file": ten, "mot_la": mot_la, "so_dong": len(df)})
    return jsonify({"ok": True, "temp_id": moi if cho_san else "", "so_dong": len(df),
                    "summary": {**dl.dataframe_summary(df, "social"), "hoi_nhan": None},
                    "cot_hien_co": list(raw_df.columns), "goi_y_cot": ta.detect_columns(raw_df)})


@app.route("/api/check_mapping_quality", methods=["POST"])
def api_check_mapping_quality():
    """Kiểm tra lựa chọn ánh xạ cột có hợp lý không, gọi lại mỗi khi người dùng đổi một lựa chọn
    (xem column_mapper.evaluate_mapping_quality).
    Tính trên toàn bộ file gốc. Chỉ áp dụng cho file đang chờ xử lý, tức là có temp_id.
    """
    payload = request.get_json(force=True) or {}
    temp_id = payload.get("temp_id")
    mapping = payload.get("mapping", {})
    st = _state()
    pending = st.get("pending_uploads", {}).get(temp_id)
    if pending is None:
        return _err("Không tìm thấy phiên tải tệp này (có thể đã hết hạn). Hãy tải tệp lên lại.")
    try:
        raw_df = cm.read_raw(pending["path"])
    except Exception as e:
        return _err(f"Không đọc được tệp: {_de_hieu(e)}")
    return jsonify({"ok": True, "ket_qua": cm.evaluate_mapping_quality(raw_df, mapping)})


def _get_active_ai_result(st: dict, temp_id: str):
    """Trả về (tham chiếu trực tiếp, sửa được) kết quả 'AI phân tích chủ đề'
    đang lưu trong phiên — đúng nơi mà api_ai_topic_analysis() đã lưu vào lúc
    phân tích: pending_uploads[temp_id]['ai_result'] nếu đang ở chế độ file
    chờ xử lý, hoặc ai_result_session nếu đang ở chế độ phiên (temp_id rỗng).
    Trả None nếu chưa từng phân tích/đã bị xoá."""
    if temp_id:
        pending = st.get("pending_uploads", {}).get(temp_id)
        return pending.get("ai_result") if pending else None
    return st.get("ai_result_session")


@app.route("/api/upload_page_state")
def api_upload_page_state():
    """Trả trạng thái đang có của trang Nạp dữ liệu (dữ liệu, bảng điều chỉnh cột, kết quả phân tích chủ đề, bản dịch)
    để khi rời trang rồi quay lại vẫn thấy đúng như trước.
    """
    st = _state()
    out = {"ok": True, "social": None, "pending": None, "ai_result": None,
           "ai_temp_id": None, "ai_cot_hien_co": None}

    if "social_df" in st:
        out["social"] = _social_summary(st)
        out["social"]["so_dong"] = len(st["social_df"])
        out["social"]["hoi_nhan"] = st.get("nhan_can_hoi")
        out["social_confirmed"] = bool(st.get("social_df_confirmed"))
        out["social_da_loc"] = bool(st.get("social_df_da_loc"))

    pending_uploads = st.get("pending_uploads") or {}
    pending_temp_id = next(reversed(pending_uploads), None)

    if pending_temp_id:
        pending = pending_uploads[pending_temp_id]
        try:
            raw_df = cm.read_raw(pending["path"], nrows=200)
            missing = cm.missing_required_columns(raw_df, pending["dataset_type"])
            if missing:
                raw_df = cm.read_raw(pending["path"])
            if missing:
                out["pending"] = _mapping_panel_payload(raw_df, pending["dataset_type"], missing, pending_temp_id)
            if pending.get("ai_result"):
                out["ai_result"] = pending["ai_result"]
                out["ai_temp_id"] = pending_temp_id
                out["ai_cot_hien_co"] = list(raw_df.columns)
        except Exception:
            traceback.print_exc()

    if out["ai_result"] is None and st.get("ai_result_session") and "social_df" in st:
        out["ai_result"] = st["ai_result_session"]
        out["ai_temp_id"] = ""
        out["ai_cot_hien_co"] = list(st["social_df"].columns)

    out["last_active_file"] = None
    if out["social"] is None and out["pending"] is None:
        last_active = freg.get_last_active()
        p_cu = os.path.join(UPLOAD_DIR, last_active["stored_filename"]) if last_active else ""
        if last_active and os.path.isfile(p_cu) and not fchk.ly_do_hong(p_cu):
            out["last_active_file"] = last_active

    return jsonify(out)


AI_TOPIC_STEPS = ["Đọc dữ liệu", "Phân loại chủ đề", "Kiểm tra thật/giả", "Tổng hợp & gợi ý chủ đề"]


class _AiTopicError(Exception):
    def __init__(self, msg: str, code: int = 400):
        super().__init__(msg)
        self.code = code


def _ai_topic_config(st: dict, payload: dict) -> dict:
    """Kiểm tra đầu vào của bước "AI phân tích chủ đề" (nhanh, chạy ngay trong request)."""
    temp_id = payload.get("temp_id") or None
    text_col = payload.get("text_col")
    if not text_col:
        raise _AiTopicError("Vui lòng chọn cột nội dung văn bản để phân tích.")
    if temp_id:
        if st.get("pending_uploads", {}).get(temp_id) is None:
            raise _AiTopicError("Không tìm thấy phiên tải tệp này (có thể đã hết hạn). Hãy tải tệp lên lại.")
    else:
        raw_df = st.get("social_df")
        if raw_df is None or len(raw_df) == 0:
            raise _AiTopicError("Chưa có dữ liệu mạng xã hội. Hãy thêm tệp hoặc sinh dữ liệu mẫu trước.")
    cfg = {"temp_id": temp_id, "text_col": text_col, "user_col": payload.get("user_col") or None,
           "label_col": payload.get("label_col") or None, "url_col": payload.get("url_col") or None,
           "sample_size": max(5, min(ta.MAX_AI_TOPIC_SAMPLE, _num(payload.get("sample_size"), ta.MAX_AI_TOPIC_SAMPLE))),
           "force": bool(payload.get("force"))}
    try:
        from core import topic_classifier as tcls
        cfg["phuong_phap"] = tcls.current_topic_model().get("ten")
    except Exception:
        cfg["phuong_phap"] = None
    if temp_id:
        pend = st["pending_uploads"][temp_id]
        cfg.update(stored=temp_id, path=pend["path"], che_do="tep_cho", ten_goc=pend.get("filename"))
    else:
        stored = st.get("social_df_stored")
        cfg.update(stored=stored, path=os.path.join(UPLOAD_DIR, stored) if stored else None, che_do="phien",
                   ten_goc=st.get("social_df_filename"))
    return cfg


def _ai_topic_reuse(st: dict, cfg: dict) -> dict | None:
    """Cùng file chưa đổi + cùng cấu hình + cùng phương pháp đã từng phân tích -> nạp bản đã lưu (không chạy mô hình)."""
    if cfg.get("force") or not cfg.get("stored"):
        return None
    try:
        so_dong = len(st["social_df"]) if cfg["che_do"] == "phien" and st.get("social_df") is not None else None
        meta = tas.find_reusable(cfg["stored"], cfg, cfg["path"], so_dong, che_do=cfg["che_do"])
        if meta is None:
            return None
        data = tas.load(meta["analysis_id"])
        if data is None:
            return None
        result, ai_config, meta = data
        result["tu_bo_nho"] = True
        result["luc_phan_tich"] = meta.get("tao_luc")
        result["thong_tin_luu"] = _tas_info(meta, tas.list_for(cfg["stored"]))
        _put_ai_result(st, cfg["stored"], result, ai_config, cfg["che_do"])
        _log("dung_lai_phan_tich_chu_de", {"analysis_id": meta["analysis_id"], "trang_thai": "con_hieu_luc",
                                          "tom_tat": "trùng cấu hình, không chạy lại mô hình"},
             tep={"stored_filename": cfg["stored"], "ten_goc": cfg.get("ten_goc"), "so_dong": so_dong})
        return result
    except Exception:
        traceback.print_exc()
        return None


def _ai_topic_compute(st: dict, cfg: dict, on_step=None) -> dict:
    """Chạy phân tích + lưu kết quả vào phiên. on_step(i) báo bước (AI_TOPIC_STEPS)."""
    step = on_step or (lambda i: None)
    step(0)
    pending = None
    if cfg["temp_id"]:
        pending = st.get("pending_uploads", {}).get(cfg["temp_id"])
        if pending is None:
            raise _AiTopicError("Không tìm thấy phiên tải tệp này (có thể đã hết hạn). Hãy tải tệp lên lại.")
        try:
            raw_df = cm.read_raw(pending["path"])
        except Exception as e:
            raise _AiTopicError(f"Không đọc được tệp: {_de_hieu(e)}")
    else:
        raw_df = st.get("social_df")
        if raw_df is None or len(raw_df) == 0:
            raise _AiTopicError("Chưa có dữ liệu mạng xã hội. Hãy thêm tệp hoặc sinh dữ liệu mẫu trước.")

    try:
        result = ta.analyze_dataset(
            raw_df, cfg["text_col"], user_col=cfg["user_col"], label_col=cfg["label_col"], url_col=cfg["url_col"],
            sample_size=cfg["sample_size"],
            dataset_id=os.path.basename(pending["path"]) if pending else st.get("social_df_stored"),
            on_step=lambda i: step(i + 1),
        )
    except ta.ModelUnavailableError as e:
        raise _AiTopicError(_de_hieu(e), 503)
    except (_AiTopicError, JobCancelled):
        raise
    except Exception as e:
        traceback.print_exc()
        raise _AiTopicError(f"Lỗi khi phân tích tự động: {_de_hieu(e)}", 500)

    if not result.get("ok"):
        raise _AiTopicError(result.get("loi", "Lỗi không xác định khi phân tích."))

    model = hs.train_preference_model(hs.load_history())
    goi_y = hs.score_topics(model, result["theo_chu_de"])
    for t in result["theo_chu_de"]:
        t["goi_y_diem"] = goi_y.get(t["chu_de"])

    ai_config = {"text_col": cfg["text_col"], "label_col": cfg["label_col"]}
    if cfg.get("stored"):
        try:
            aid = tas.save(cfg["stored"], cfg.get("ten_goc"), result, ai_config, cfg, path=cfg.get("path"),
                           so_dong=len(raw_df), che_do=cfg["che_do"])
            result["analysis_id"] = ai_config["analysis_id"] = aid
        except Exception:
            traceback.print_exc()
    cfg["_tep"] = ({"stored_filename": cfg["stored"], "ten_goc": cfg.get("ten_goc"), "so_dong": len(raw_df)}
                   if cfg.get("stored") else None)
    if pending is not None:
        pending["ai_result"] = result
        pending["ai_config"] = ai_config
    else:
        st["ai_result_session"] = result
        st["ai_config_session"] = ai_config
    return result


def _ai_topic_log(cfg: dict, result: dict, sid: str | None = None) -> None:
    info = {
        "text_col": cfg["text_col"], "user_col": cfg["user_col"], "label_col": cfg["label_col"],
        "so_chu_de": len(result["theo_chu_de"]), "tong_so_dong": result["tong_so_dong_phan_tich"],
        "ty_le_khong_khop_tu_khoa": result.get("ty_le_khong_khop_tu_khoa", result.get("ty_le_chu_de_khac")),
        "analysis_id": result.get("analysis_id"), "topic_method": cfg.get("phuong_phap"),
    }
    _log("ai_topic_analysis", info, tep=cfg.get("_tep"), sid=sid)


@app.route("/api/ai_topic_analysis", methods=["POST"])
def api_ai_topic_analysis():
    """Phân tích chủ đề và nhận định thật/giả của nội dung (xem topic_analyzer.py).

    - Có temp_id: chạy trên file đang chờ xử lý, kết quả lưu ở pending_uploads[temp_id]["ai_result"].
    - Không có temp_id: chạy trên st["social_df"] của phiên, kết quả lưu ở st["ai_result_session"].
    """
    st = _state()
    try:
        cfg = _ai_topic_config(st, request.get_json(force=True) or {})
        if _running_job(_sid(), "ai_topic") is not None:
            return _err("Đang có một lần phân tích tự động chạy — chờ xong hoặc bấm Hủy.", 409)
        reused = _ai_topic_reuse(st, cfg)
        if reused is not None:
            return jsonify(reused)
        result = _ai_topic_compute(st, cfg)
    except _AiTopicError as e:
        return _err(_de_hieu(e), e.code)
    _ai_topic_log(cfg, result)
    return jsonify(result)


def _ai_topic_worker(job: dict, st: dict, cfg: dict) -> dict:
    try:
        result = _ai_topic_compute(st, cfg, on_step=lambda i: _job_step(job, i))
    except _AiTopicError as e:
        raise RuntimeError(_de_hieu(e))
    _ai_topic_log(cfg, result, job["sid"])
    return result


@app.route("/api/ai_topic_analysis_start", methods=["POST"])
def api_ai_topic_analysis_start():
    """Như /api/ai_topic_analysis nhưng chạy nền (JOBS, loại "ai_topic"): rời trang
    rồi quay lại vẫn theo dõi tiếp được qua /api/job_status?kind=ai_topic."""
    st = _state()
    try:
        cfg = _ai_topic_config(st, request.get_json(force=True) or {})
    except _AiTopicError as e:
        return _err(_de_hieu(e), e.code)
    if _running_job(_sid(), "ai_topic") is not None:
        return _err("Đang có một lần phân tích tự động chạy — chờ xong hoặc bấm Hủy.", 409)
    reused = _ai_topic_reuse(st, cfg)
    if reused is not None:
        return jsonify({"ok": True, "tu_bo_nho": True, "ket_qua": reused})
    job, dang_chay = _start_job("ai_topic", AI_TOPIC_STEPS, _ai_topic_worker, st, cfg)
    if dang_chay:
        return _err("Đang có một lần phân tích tự động chạy — chờ xong hoặc bấm Hủy.", 409)
    job["live"] = {k: cfg[k] for k in ("temp_id", "text_col", "user_col", "label_col", "sample_size", "force")}
    flask_g.skip_persist = True
    return jsonify({"ok": True, "job_id": job["id"]})


@app.route("/api/apply_ai_filter", methods=["POST"])
def api_apply_ai_filter():
    """Lọc dữ liệu theo các chủ đề đã chọn, mặc định chỉ giữ dòng được đánh giá "đúng".

    - Có temp_id: lọc file đang chờ và ghi đè file đó, trả cùng cấu trúc JSON như /api/upload.
    - Không có temp_id: lọc trực tiếp st["social_df"] của phiên.
    """
    st = _state()
    payload = request.get_json(force=True) or {}
    temp_id = payload.get("temp_id")
    selected_topics = set(payload.get("selected_topics") or [])
    keep_only_correct = bool(payload.get("keep_only_correct", True))
    excluded_idx = set(payload.get("excluded_idx") or [])

    if not selected_topics:
        return _err("Vui lòng chọn ít nhất 1 chủ đề để giữ lại.")

    pending = None
    if temp_id:
        pending = st.get("pending_uploads", {}).get(temp_id)
        if pending is None:
            return _err("Không tìm thấy phiên tải tệp này (có thể đã hết hạn). Hãy tải tệp lên lại.")
        ai_result = pending.get("ai_result")
        ai_config = pending.get("ai_config") or {}
        dataset_type = pending["dataset_type"]
        filename = pending.get("filename")
    else:
        ai_result = st.get("ai_result_session")
        ai_config = st.get("ai_config_session") or {}
        dataset_type = "social"
        filename = st.get("social_df_filename")

    if ai_result is None:
        return _err("Chưa chạy 'Phân tích chủ đề & đúng/sai' cho dữ liệu này.")

    try:
        source_df = cm.read_raw(pending["path"]) if pending is not None else st.get("social_df")
    except Exception as e:
        return _err(f"Không đọc được tệp: {_de_hieu(e)}")
    if source_df is None:
        return _err("Chưa có dữ liệu mạng xã hội.")

    topic_rows = [
        r for r in ai_result["ket_qua_dong"]
        if r["chu_de"] in selected_topics and r["idx"] not in excluded_idx
    ]
    if keep_only_correct and ai_config.get("text_col"):
        try:
            ta.evaluate_unclassified_rows(source_df, topic_rows, ai_config["text_col"], ai_config.get("label_col"))
        except ta.ModelUnavailableError as e:
            return _err(_de_hieu(e), 503)
    keep_rows = [r for r in topic_rows if (not keep_only_correct or r["ai_verdict"] == "đúng")]
    if not keep_rows:
        return _err(
            "Không còn dòng nào sau khi lọc theo lựa chọn hiện tại — hãy chọn thêm chủ đề "
            "hoặc bỏ đánh dấu 'chỉ giữ dòng được đánh giá đúng'."
        )

    try:
        idx_map = {r["idx"]: r for r in keep_rows}
        filtered = source_df.loc[list(idx_map.keys())].copy()
        filtered["chu_de"] = [idx_map[i]["chu_de"] for i in filtered.index]
        filtered["ai_verdict"] = [idx_map[i]["ai_verdict"] for i in filtered.index]
        filtered["do_tin_cay"] = [idx_map[i]["do_tin_cay"] for i in filtered.index]
        filtered = filtered.reset_index(drop=True)
        if pending is not None:
            goc_id = temp_id
            temp_id = _tach_ban_rieng(st, temp_id)
            pending = st["pending_uploads"][temp_id]
            filtered.to_csv(pending["path"], index=False)
    except Exception as e:
        traceback.print_exc()
        return _err(f"Lỗi khi lọc dữ liệu tự động: {_de_hieu(e)}", 500)

    aid = ai_result.get("analysis_id")
    loc_tep = ({"stored_filename": temp_id, "ten_goc": filename, "so_dong": len(filtered)} if pending is not None
               else _file_ctx(st))
    if pending is not None and temp_id == goc_id:
        try:
            tas.mark_filtered(aid, selected_topics, keep_only_correct, len(filtered))
            tas.mark_stale(temp_id, except_id=aid)
        except Exception:
            traceback.print_exc()

    if pending is not None:
        pending.pop("ai_result", None)
        pending.pop("ai_config", None)
    else:
        st.pop("ai_result_session", None)
        st.pop("ai_config_session", None)

    try:
        hs.append_record(filename, dataset_type, ai_result["theo_chu_de"], selected_topics)
    except Exception:
        traceback.print_exc()

    _log("apply_ai_filter", {
        "ten_file": filename, "chu_de_da_chon": sorted(selected_topics),
        "chi_giu_dung": keep_only_correct, "so_dong_sau_loc": len(filtered), "analysis_id": aid,
    }, tep=loc_tep)

    missing = cm.missing_required_columns(filtered, dataset_type)
    if not missing:
        try:
            df = dl.load_dataframe(filtered, dataset_type)
        except dl.DataValidationError as e:
            return _err(_de_hieu(e))
        key = "social_df"
        st[key] = df
        st[f"{key}_auto_cols"] = []
        st[f"{key}_filename"] = filename
        _mark_dataset_loaded(st, temp_id if pending is not None else st.get("social_df_stored"))
        st["social_df_confirmed"] = True
        st["social_df_da_loc"] = True
        if pending is not None:
            st.get("pending_uploads", {}).pop(temp_id, None)
            freg.register(temp_id, f"{filename} (đã lọc tự động theo chủ đề)", dataset_type, "apply_ai_filter")
            freg.set_last_active(temp_id, dataset_type)
        return jsonify({
            "ok": True, "can_dieu_chinh": False, "da_loc_ai": True,
            "dataset_type": dataset_type,
            "summary": dl.dataframe_summary(df, dataset_type),
            "so_dong": len(df),
            "cot_hien_co": list(df.columns),
            "goi_y_cot": ta.detect_columns(df),
        })

    if pending is None:
        return _err(
            f"Dữ liệu sau khi lọc bị thiếu {len(missing)} cột bắt buộc ({', '.join(missing)}) "
            f"— trường hợp này không nên xảy ra với dữ liệu đã nạp hợp lệ trong phiên."
        )

    return jsonify({
        "ok": True, "can_dieu_chinh": True, "da_loc_ai": True, "temp_id": temp_id,
        "dataset_type": dataset_type,
        "cot_hien_co": list(filtered.columns),
        "cot_thieu": missing,
        "mau_du_lieu": filtered.head(6).fillna("").astype(str).to_dict(orient="records"),
        "goi_y_chien_luoc": cm.suggest_autofill(dataset_type, missing),
        "khong_the_tu_sinh": sorted(cm.NOT_AUTOFILLABLE.get(dataset_type, set()) & set(missing)),
        "mo_ta_cot_thieu": cm.COLUMN_DESCRIPTIONS.get(dataset_type, {}),
        "goi_y_nguon_cot_thieu": cm.suggest_column_sources(filtered, missing),
        "so_dong": len(filtered),
    })


def _ghi_da_dung_bo(st: dict) -> None:
    """Ghi vào lịch sử bộ dữ liệu được dùng, tự động khi bắt đầu phân tích."""
    if st.get("social_df_confirmed"):
        return
    try:
        api_confirm_dataset()
    except Exception:
        traceback.print_exc()


@app.route("/api/confirm_dataset", methods=["POST"])
def api_confirm_dataset():
    """Xác nhận dùng bộ dữ liệu vừa nạp mà không lọc chủ đề: ghi lịch sử (nguon="xac_nhan"), ghi nhật ký và đánh dấu
    là bộ gần nhất. Dữ liệu trong phiên giữ nguyên.
    """
    st = _state()
    df = st.get("social_df")
    if df is None or len(df) == 0:
        return _err("Chưa có dữ liệu để xác nhận. Hãy thêm tệp hoặc sinh dữ liệu mẫu trước.")

    summary = dl.dataframe_summary(df, "social")
    summary["so_dong"] = len(df)
    filename = st.get("social_df_filename") or "(không rõ tên tệp)"

    if st.get("social_df_confirmed"):
        return jsonify({"ok": True, "da_xac_nhan_truoc": True, "filename": filename, "summary": summary})

    try:
        hs.append_record(
            filename, "social", [], set(), nguon="xac_nhan",
            thong_ke={
                "so_dong": summary["so_dong"], "so_nguoi_dung": summary.get("so_nguoi_dung"),
                "ty_le_fake": summary.get("ty_le_fake"), "so_su_kien": summary.get("so_su_kien"),
            },
        )
    except Exception as e:
        traceback.print_exc()
        return _err(f"Không ghi được lịch sử bộ dữ liệu: {_de_hieu(e)}", 500)

    stored = st.get("social_df_stored")
    if stored and os.path.isfile(os.path.join(UPLOAD_DIR, stored)):
        try:
            freg.set_last_active(stored, "social")
        except Exception:
            traceback.print_exc()

    st["social_df_confirmed"] = True
    _log("xac_nhan_dataset", {"ten_file": filename, "so_dong": summary["so_dong"],
                               "so_nguoi_dung": summary.get("so_nguoi_dung"),
                               "ty_le_fake": summary.get("ty_le_fake")})
    return jsonify({"ok": True, "da_xac_nhan_truoc": False, "filename": filename, "summary": summary})


@app.route("/api/dataset_history")
def api_dataset_history():
    """Lịch sử các lần thêm dataset + chọn chủ đề làm buồng âm vang (mới nhất trước)."""
    history = list(reversed(hs.load_history()))
    return jsonify({"ok": True, "lich_su": history})


@app.route("/api/action_log")
@chi_chu_may
def api_action_log():
    """Nhật ký mọi hành động (tải file, chạy AI, huấn luyện...) — mới nhất trước."""
    limit = max(1, min(500, _arg_int("limit", 200)))
    entries = alog.load_log()
    tong = len(entries)
    f = request.args.get("file")
    acts = set(request.args.getlist("hanh_dong"))
    if f:
        entries = [e for e in entries if (e.get("tep") or {}).get("stored_filename") == f]
    if acts:
        entries = [e for e in entries if e.get("hanh_dong") in acts]
    log = [{**e, "tep": e.get("tep")} for e in reversed(entries)][:limit]
    return jsonify({"ok": True, "tong_so": tong, "so_khop": len(entries), "nhat_ky": log,
                    "nhan_hanh_dong": alog.ACTION_LABELS})


@app.route("/api/file_activity")
def api_file_activity():
    """Chỉ mục "file nào đã được làm gì" (không bị cắt theo giới hạn nhật ký)."""
    sf = request.args.get("stored_filename")
    if sf:
        rec = alog.file_activity_of(sf)
        log = [e for e in reversed(alog.load_log()) if (e.get("tep") or {}).get("stored_filename") == sf][:50]
        return jsonify({"ok": True, "stored_filename": sf, "hoat_dong": rec, "nhat_ky": log})
    return jsonify({"ok": True, "tep": alog.load_file_activity()})


@app.route("/api/topic_analyses")
def api_topic_analyses():
    sf = os.path.basename(request.args.get("stored_filename") or "")
    if not sf:
        return _err("Thiếu stored_filename.")
    path = os.path.join(UPLOAD_DIR, sf)
    metas = tas.list_for(sf)
    for m in metas:
        tas.validate(m, path)
    return jsonify({"ok": True, "danh_sach": metas})


@app.route("/api/topic_analysis_load", methods=["POST"])
def api_topic_analysis_load():
    """Nạp 1 bản phân tích đã lưu (của file đang nạp trong phiên) để xem."""
    st = _state()
    payload = request.get_json(force=True) or {}
    sf = os.path.basename(payload.get("stored_filename") or "")
    aid = payload.get("analysis_id")
    if not sf or not aid:
        return _err("Thiếu stored_filename hoặc analysis_id.")
    if sf not in (st.get("pending_uploads") or {}) and st.get("social_df_stored") != sf:
        return _err("Tệp này chưa được nạp vào phiên — bấm \"Dùng lại\" tệp trước.")
    if _running_job(_sid(), "ai_topic") is not None:
        return _err("Đang có một lần phân tích tự động chạy — chờ xong hoặc bấm Hủy.", 409)
    df = st.get("social_df") if st.get("social_df_stored") == sf else None
    info = _restore_topic_analysis(st, sf, os.path.join(UPLOAD_DIR, sf), so_dong_phien=len(df) if df is not None else None,
                                   analysis_id=aid)
    if info is None or info["dang_hien"] != aid:
        return _err("Không mở được bản phân tích này (có thể đã bị xoá hoặc hỏng).", 404)
    result = _get_active_ai_result(st, sf) or st.get("ai_result_session")
    return jsonify(_json_safe({"ok": True, "result": result, "trang_thai": info["trang_thai"],
                               "temp_id": sf if (st.get("pending_uploads") or {}).get(sf, {}).get("ai_result") else ""}))


@app.route("/api/topic_analysis", methods=["DELETE"])
def api_topic_analysis_delete():
    payload = request.get_json(force=True, silent=True) or {}
    aid = payload.get("analysis_id") or request.args.get("analysis_id")
    meta = tas.get_meta(aid) if aid else None
    if meta is None:
        return _err("Không tìm thấy bản phân tích này.", 404)
    tas.delete(aid)
    _log("xoa_phan_tich_chu_de", {"analysis_id": aid},
         tep={"stored_filename": meta.get("stored_filename"), "ten_goc": meta.get("ten_goc")})
    return jsonify({"ok": True})


def _list_dir_files(path: str, nhom: str) -> list:
    if not os.path.isdir(path):
        return []
    out = []
    for name in sorted(os.listdir(path)):
        full = os.path.join(path, name)
        if not os.path.isfile(full):
            continue
        stat = os.stat(full)
        out.append({
            "nhom": nhom,
            "thu_muc": path,
            "ten_file": name,
            "kich_thuoc": stat.st_size,
            "sua_doi_luc": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
        })
    return out


@app.route("/api/stored_files")
@chi_may_nay
def api_stored_files():
    """Liệt kê các file hệ thống đang giữ trên máy: file đã nạp, cache bộ tham khảo (FakeNewsNet, VFND), lịch sử và
    nhật ký hành động.
    """
    upload_files = _list_dir_files(UPLOAD_DIR, "Tệp dữ liệu đã đưa vào hệ thống (dùng lại được)")
    registry = freg.load_registry()
    last_active = freg.get_last_active()
    last_active_name = last_active["stored_filename"] if last_active else None
    for f in upload_files:
        meta = registry.get(f["ten_file"], {})
        f["ten_goc"] = meta.get("ten_goc")
        f["dung_lai_duoc"] = True
        f["la_gan_nhat"] = (f["ten_file"] == last_active_name)
        f["local_source_path"] = meta.get("local_source_path")

    files = (
        upload_files
        + _list_dir_files(fnai.CACHE_DIR, "Bộ nhớ đệm bộ dữ liệu tham khảo đã tải về")
        + _list_dir_files(hs.DATA_DIR, "Dữ liệu bền vững của hệ thống")
    )
    files.sort(key=lambda f: f["sua_doi_luc"], reverse=True)
    return jsonify({"ok": True, "so_luong": len(files), "file": files})


@app.route("/api/delete_dataset_file", methods=["POST"])
@chi_may_nay
def api_delete_dataset_file():
    """Xoá một file dữ liệu trong UPLOAD_DIR, kèm file gốc trong LOCAL_DATASET_DIR nếu người dùng chọn.

    Nội dung được sao lưu vào SQLite (backup_store.py) trước khi xoá. Sao lưu lỗi thì dừng và giữ lại file.
    """
    payload = request.get_json(force=True) or {}
    stored_filename = os.path.basename((payload.get("stored_filename") or "").strip())
    also_delete_local = bool(payload.get("also_delete_local", False))
    ly_do = str(payload.get("ly_do", "")).strip()[:500]

    if not stored_filename:
        return _err("Thiếu tên tệp cần xoá.")
    if sds.la_dung_chung(stored_filename) or freg.load_registry().get(stored_filename, {}).get("nguon") == sds.NGUON:
        return _err("Đây là bộ dữ liệu dùng chung nên không xoá được."
                    + (" Bỏ chia sẻ trước rồi mới xoá." if la_chu_may() else ""), 403)
    path = os.path.join(UPLOAD_DIR, stored_filename)
    if (os.path.dirname(os.path.abspath(path)) != os.path.abspath(UPLOAD_DIR)
            or not os.path.isfile(path)):
        return _err(f"Không tìm thấy tệp '{stored_filename}' trên hệ thống.")

    meta = freg.load_registry().get(stored_filename, {})
    ten_goc = meta.get("ten_goc", stored_filename)
    dataset_type = meta.get("dataset_type", "social")
    nguon = meta.get("nguon", "upload")
    local_source_path = meta.get("local_source_path")

    try:
        with open(path, "rb") as f:
            file_bytes = f.read()
        backup_id = bstore.backup_before_delete(
            stored_filename, ten_goc, dataset_type, nguon, local_source_path, file_bytes, ly_do,
        )
    except Exception as e:
        return _err(f"Không sao lưu được trước khi xoá — ĐÃ HUỶ thao tác xoá để an toàn: {_de_hieu(e)}")

    try:
        os.remove(path)
        freg.unregister(stored_filename)
        freg.clear_last_active_if_matches(stored_filename)
        from core import dataset_simulator as dsim
        dsim.forget_uploaded_inspect(stored_filename)
    except OSError as e:
        return _err(f"Đã sao lưu (mã #{backup_id}) nhưng xoá tệp thất bại: {_de_hieu(e)}. Có thể thử xoá lại.")

    da_xoa_local = False
    loi_xoa_local = None
    if also_delete_local and local_source_path:
        try:
            if os.path.isfile(local_source_path):
                with open(local_source_path, "rb") as f:
                    bstore.backup_before_delete(os.path.basename(local_source_path), ten_goc, dataset_type,
                                                "xoa_tren_may", local_source_path, f.read(), ly_do)
                os.remove(local_source_path)
                da_xoa_local = True
            else:
                loi_xoa_local = "Tệp gốc không còn ở vị trí ban đầu — bỏ qua."
        except OSError as e:
            loi_xoa_local = f"Xoá tệp gốc thất bại: {_de_hieu(e)}"

    st = _state()
    st.get("pending_uploads", {}).pop(stored_filename, None)

    try:
        from core import sim_manifest as sman
        sman.delete(stored_filename)
        so_phan_tich_xoa = tas.delete_for_file(stored_filename)
    except Exception:
        traceback.print_exc()
        so_phan_tich_xoa = 0
    _log("xoa_dataset", {"stored_filename": stored_filename, "ten_goc": ten_goc, "backup_id": backup_id,
                          "da_xoa_local": da_xoa_local, "so_phan_tich_chu_de_da_xoa": so_phan_tich_xoa},
         tep={"stored_filename": stored_filename, "ten_goc": ten_goc})
    return jsonify({
        "ok": True, "backup_id": backup_id, "da_xoa_upload": True,
        "da_xoa_local": da_xoa_local, "loi_xoa_local": loi_xoa_local,
    })


@app.route("/api/deleted_backups")
@chi_chu_may
def api_deleted_backups():
    return jsonify({"ok": True, "backup": bstore.list_backups()})


@app.route("/api/restore_deleted_dataset", methods=["POST"])
@chi_chu_may
def api_restore_deleted_dataset():
    """Khôi phục một file đã xoá từ bản sao lưu, ghi thành file mới trong UPLOAD_DIR rồi đăng ký lại.
    Không tự ghi vào LOCAL_DATASET_DIR, việc chép về thư mục cá nhân do người dùng quyết định.
    """
    payload = request.get_json(force=True) or {}
    try:
        backup_id = int(payload.get("backup_id"))
    except (TypeError, ValueError):
        return _err("Thiếu hoặc sai backup_id.")

    rec = bstore.get_backup_content(backup_id)
    if not rec:
        return _err(f"Không tìm thấy bản sao lưu #{backup_id}.")

    ext = ".csv"
    for name in (rec.get("stored_filename"), rec.get("ten_goc")):
        m = re.search(r"\.(csv|tsv|xlsx|xls|json)(?![a-z0-9])", str(name or "").lower())
        if m:
            ext = "." + m.group(1)
            break
    new_stored_filename = f"{uuid.uuid4().hex}{ext}"
    with open(os.path.join(UPLOAD_DIR, new_stored_filename), "wb") as f:
        f.write(rec["noi_dung"])
    freg.register(new_stored_filename, rec["ten_goc"], rec["dataset_type"], nguon="khoi_phuc_tu_backup")
    bstore.mark_restored(backup_id)
    _log("khoi_phuc_dataset", {"backup_id": backup_id, "ten_goc": rec["ten_goc"]},
         tep={"stored_filename": new_stored_filename, "ten_goc": rec["ten_goc"]})
    return jsonify({"ok": True, "stored_filename": new_stored_filename,
                    "thong_bao": "Đã khôi phục tệp. Kết quả phân tích chủ đề cũ không được khôi phục — cần chạy lại phân tích chủ đề."})


@app.route("/api/dataset_reference")
def api_dataset_reference():
    """Thông tin mô tả 2 dataset tham khảo (GNN-FakeNews, FakeNewsNet) cho khung giới thiệu."""
    return jsonify({"ok": True, "datasets": fnai.DATASET_REFERENCE})


@app.route("/api/ai_analyze_reference", methods=["POST"])
def api_ai_analyze_reference():
    """
    Chạy mô hình tiếng Anh (hamzab/roberta-fake-news-classification) trên mẫu
    thật từ FakeNewsNet (tiêu đề + nhãn fact-check thật của Politifact/Gossipcop),
    kèm phân cụm chủ đề (TF-IDF+KMeans) và số lượt chia sẻ làm proxy phản ứng
    người dùng. Tải + cache dữ liệu tự động, không cần thao tác thủ công.
    """
    payload = request.get_json(force=True) or {}
    per_category = max(10, min(150, _num(payload.get("per_category"), 40)))
    n_topics = max(2, min(12, _num(payload.get("n_topics"), 6)))
    try:
        result = fnai.analyze_reference_dataset(per_category=per_category, n_topics=n_topics)
        return jsonify(result)
    except fnai.ModelUnavailableError as e:
        return _err(_de_hieu(e), 503)
    except Exception as e:
        traceback.print_exc()
        return _err(f"Lỗi khi phân tích bộ dữ liệu tham khảo: {_de_hieu(e)}", 500)


@app.route("/api/ai_analyze_vietnamese_reference", methods=["POST"])
def api_ai_analyze_vietnamese_reference():
    """
    Chạy PhoBERT tiếng Việt trên mẫu thật từ VFND (226 bài báo/post tiếng Việt,
    nhãn thật/giả kiểm chứng chéo thủ công) — đối chiếu độ chính xác thật, kèm
    phân cụm chủ đề. Tải + cache tự động, không cần thao tác thủ công.
    """
    payload = request.get_json(force=True) or {}
    limit = max(20, min(226, _num(payload.get("limit"), 150)))
    n_topics = max(2, min(12, _num(payload.get("n_topics"), 6)))
    try:
        result = fnai.analyze_vietnamese_reference(limit=limit, n_topics=n_topics)
        return jsonify(result)
    except fnai.ModelUnavailableError as e:
        return _err(_de_hieu(e), 503)
    except Exception as e:
        traceback.print_exc()
        return _err(f"Lỗi khi phân tích bộ dữ liệu tham khảo tiếng Việt: {_de_hieu(e)}", 500)


@app.route("/api/ai_analyze_covid_reference", methods=["POST"])
def api_ai_analyze_covid_reference():
    """Chạy mô hình tiếng Anh trên bộ COVID-19 (CONSTRAINT@AAAI2021) đọc từ thư mục trên máy
    (fake_news_ai.COVID_LOCAL_DATASET_DIR) và đối chiếu với nhãn gốc. Các mẫu có nhãn thật được thêm vào kho học
    của mô hình phụ trợ (xem ml_classifiers.py).
    """
    payload = request.get_json(force=True) or {}
    limit = max(20, min(2000, _num(payload.get("limit"), 300)))
    n_topics = max(2, min(12, _num(payload.get("n_topics"), 6)))
    try:
        result = fnai.analyze_covid_reference(limit=limit, n_topics=n_topics)
        return jsonify(result)
    except fnai.LocalDatasetMissingError as e:
        return _err(_de_hieu(e), 404)
    except fnai.ModelUnavailableError as e:
        return _err(_de_hieu(e), 503)
    except Exception as e:
        traceback.print_exc()
        return _err(f"Lỗi khi phân tích bộ dữ liệu tham khảo COVID-19: {_de_hieu(e)}", 500)


@app.route("/api/ai_analyze_vietnamese", methods=["POST"])
def api_ai_analyze_vietnamese():
    """
    Chạy PhoBERT tiếng Việt trên cột 'content' của dữ liệu social đang nạp
    trong phiên hiện tại (nếu có) — phân loại đúng/giả + phân cụm chủ đề.
    """
    st = _state()
    payload = request.get_json(force=True) or {}
    n_topics = max(2, min(12, _num(payload.get("n_topics"), 6)))

    df = st.get("social_df")
    if df is None or len(df) == 0:
        return _err("Chưa có dữ liệu mạng xã hội. Hãy tải tệp lên hoặc sinh dữ liệu mẫu trước.")
    if "content" not in df.columns:
        return _err(
            "Dữ liệu hiện tại không có cột 'content' (nội dung/tiêu đề bài viết tiếng Việt) — "
            "đây là cột tuỳ chọn, hãy ánh xạ nó lúc tải tệp lên nếu muốn dùng khung phân tích này."
        )
    try:
        result = fnai.analyze_vietnamese_content(df["content"].tolist(), n_topics=n_topics)
        return jsonify(result)
    except fnai.ModelUnavailableError as e:
        return _err(_de_hieu(e), 503)
    except Exception as e:
        traceback.print_exc()
        return _err(f"Lỗi khi phân tích nội dung tiếng Việt: {_de_hieu(e)}", 500)


@app.route("/api/translate_text", methods=["POST"])
def api_translate_text():
    """Dịch hai chiều Anh - Việt trên trang Thông tin AI bằng Gemini API (gemini_translator.py), kèm đánh dấu thuật ngữ
    trong glossary.py ở cả bản gốc và bản dịch.
    """
    payload = request.get_json(force=True) or {}
    text = (payload.get("text") or "").strip()
    direction = payload.get("direction", "en_vi")
    if not text:
        return _err("Vui lòng nhập văn bản cần dịch.")
    if len(text) > 2000:
        return _err("Văn bản quá dài (tối đa 2000 ký tự cho công cụ dùng thử này).")
    if direction not in ("en_vi", "vi_en"):
        return _err("direction phải là 'en_vi' hoặc 'vi_en'.")

    translate_fn = fnai.translate_en_to_vi if direction == "en_vi" else fnai.translate_vi_to_en
    try:
        ban_dich = translate_fn([text])[0]
    except fnai.ModelUnavailableError as e:
        return _err(_de_hieu(e), 503)
    except Exception as e:
        traceback.print_exc()
        return _err(f"Lỗi không mong đợi khi dịch: {_de_hieu(e)}", 502)

    _log("translate_text", {"direction": direction, "so_ky_tu": len(text)})
    return jsonify({
        "ok": True,
        "goc": text,
        "ban_dich": ban_dich,
        "thuat_ngu": glos.annotate_terms(text, ban_dich),
    })


@app.route("/api/translate_batch", methods=["POST"])
def api_translate_batch():
    """Dịch các bài mẫu của một chủ đề khi người dùng mở phần "Chi tiết".
    Chỉ dịch lúc cần để bước phân tích chủ đề chạy nhanh.
    """
    st = _state()
    payload = request.get_json(force=True) or {}
    texts = payload.get("texts") or []
    idx_list = payload.get("idx") or []
    temp_id = payload.get("temp_id") or ""
    direction = payload.get("direction", "en_vi")
    if not isinstance(texts, list) or not texts:
        return _err("Vui lòng gửi danh sách văn bản cần dịch.")
    if len(texts) > 50:
        return _err("Tối đa 50 đoạn văn bản mỗi lượt dịch (đúng bằng cỡ 1 chủ đề chi tiết).")
    if sum(len(t) for t in texts) > 30_000:
        return _err("Tổng độ dài văn bản quá lớn cho 1 lượt dịch.")
    if direction not in ("en_vi", "vi_en"):
        return _err("direction phải là 'en_vi' hoặc 'vi_en'.")

    translate_fn = fnai.translate_en_to_vi if direction == "en_vi" else fnai.translate_vi_to_en
    try:
        ban_dich_list = translate_fn(texts)
    except fnai.ModelUnavailableError as e:
        return _err(_de_hieu(e), 503)
    except Exception as e:
        traceback.print_exc()
        return _err(f"Lỗi không mong đợi khi dịch: {_de_hieu(e)}", 502)

    ket_qua = [
        {"ban_dich": bd, "thuat_ngu": glos.annotate_terms(t, bd)}
        for t, bd in zip(texts, ban_dich_list)
    ]

    if idx_list and len(idx_list) == len(texts):
        ai_result = _get_active_ai_result(st, temp_id)
        if ai_result:
            idx_to_result = dict(zip(idx_list, ket_qua))
            for entry in ai_result.get("theo_chu_de", []):
                for item in entry.get("chi_tiet", []):
                    r = idx_to_result.get(item.get("idx"))
                    if r is not None:
                        item["ban_dich"] = r["ban_dich"]
                        item["thuat_ngu"] = r["thuat_ngu"]
            try:
                tas.update_translations(ai_result.get("analysis_id"), ai_result)
            except Exception:
                traceback.print_exc()

    return jsonify({"ok": True, "ket_qua": ket_qua})


@app.route("/api/glossary")
def api_glossary():
    """Mục "Thuật ngữ" ở trang Thông tin AI: thuật ngữ của hệ thống (ai_docs.APP_TERMS) + từ điển chuyên ngành
    (glossary.py) + thuật ngữ người dùng tự thêm, mỗi mục có nhóm và giải thích song ngữ."""
    return jsonify({"ok": True, "nhom": aidocs.NHOM_THUAT_NGU,
                    "thuat_ngu": aidocs.glossary_payload(glos.GLOSSARY, glos.user_terms())})


@app.route("/api/ai_docs")
def api_ai_docs():
    """Mục "Các thuật toán" ở trang Thông tin AI: cách hoạt động, phép tính, tài liệu tham khảo (ai_docs.py)."""
    return jsonify({"ok": True, **aidocs.docs_payload()})


@app.route("/api/ml_classifiers_status")
def api_ml_classifiers_status():
    """
    Trạng thái mô hình học máy phụ trợ phân loại tin giả (xem ml_classifiers.py):
    độ chính xác thật (đo trên tập giữ lại) qua từng lần huấn luyện lại, số
    mẫu đã tích luỹ, lần huấn luyện gần nhất — hiển thị ở trang "Thông tin AI".
    """
    mseed.kiem_tra()
    return jsonify({"ok": True, "trang_thai": mlc.get_status()})


def _relearn_handlers() -> dict:
    """name -> hàm học lại ngay (đồng bộ)."""
    return {
        "fakenews": lambda st: mlc.maybe_retrain_fake_news_classifier(force=True),
        "topic_clf": lambda st: tc.retrain_topic_model(force=True),
        "fakenews_ket_hop": lambda st: (threading.Thread(target=lambda: mlc.retrain_stack(force=True), daemon=True).start()
                                        or {"dang_hoc_nen": True}),
    }


@app.route("/api/learning_status")
def api_learning_status():
    from core import learning_store as ls
    mseed.kiem_tra()
    models = ls.all_status()
    for m in models:
        if m["name"] == "topic_clf":
            t = tc.learned_topic_status()
            m["them"] = (f"Đang dùng thay mô hình mặc định (đúng {round(t['diem_hoc'] * 100)}% so với "
                         f"{round((t.get('diem_mac_dinh') or 0) * 100)}% trên cùng tập giữ lại)." if t["dang_dung"] else
                         f"Chưa dùng: cần ≥ {t['can_toi_thieu']} mẫu (đang có {t['so_mau_hien_co']}) và không kém mô hình mặc định"
                         + (f" (hiện {round(t['diem_hoc'] * 100)}% so với {round((t.get('diem_mac_dinh') or 0) * 100)}%)." if t.get("diem_hoc") is not None else "."))
        elif m["name"] == "fakenews_ket_hop":
            k = mlc.stack_status()
            m["them"] = ((f"Đang bật: kết hợp {round(k['diem_ket_hop'] * 100)}% > PhoBERT/RoBERTa {round(k['diem_transformer'] * 100)}% "
                          f"và TF-IDF {round(k['diem_tfidf'] * 100)}%." if k["dang_bat"] else
                          f"Chưa bật: kết hợp {round(k['diem_ket_hop'] * 100)}% chưa vượt cả PhoBERT/RoBERTa "
                          f"({round(k['diem_transformer'] * 100)}%) lẫn TF-IDF ({round(k['diem_tfidf'] * 100)}%).")
                         if k.get("diem_ket_hop") is not None else f"Chưa học: cần kho ≥ {k['can_toi_thieu']} nhãn thật (đang có {k['so_mau_kho']}).")
    return jsonify(_json_safe({"ok": True, "models": models}))


@app.route("/api/learning_retrain", methods=["POST"])
@chi_chu_may
def api_learning_retrain():
    from core import learning_store as ls
    st = _state()
    name = (request.get_json(force=True) or {}).get("name")
    handler = _relearn_handlers().get(name)
    if handler is None or name not in ls.REGISTRY:
        return _err(f"Không có mô hình '{name}'.")
    m = ls.REGISTRY[name]
    if m.status()["so_mau"] < m.min_samples:
        return _err(f"Chưa đủ dữ liệu: cần ít nhất {m.min_samples} mẫu, hiện có {m.status()['so_mau']}.")
    try:
        res = handler(st)
    except ValueError as e:
        return _err(_de_hieu(e))
    except Exception as e:
        traceback.print_exc()
        return _err(f"Lỗi khi học lại: {_de_hieu(e)}", 500)
    _log("learning_retrain", {"name": name})
    return jsonify(_json_safe({"ok": True, "ket_qua": res, "trang_thai": m.status()}))


@app.route("/api/learning_rollback", methods=["POST"])
@chi_chu_may
def api_learning_rollback():
    from core import learning_store as ls
    payload = request.get_json(force=True) or {}
    m = ls.REGISTRY.get(payload.get("name"))
    if m is None:
        return _err("Không có mô hình này.")
    try:
        version = int(payload.get("version"))
    except (TypeError, ValueError):
        return _err("Thiếu phiên bản.")
    if not m.rollback(version):
        return _err(f"Không còn tệp của phiên bản {version} (chỉ giữ {ls.KEEP_VERSIONS} bản gần nhất).")
    _log("learning_rollback", {"name": m.name, "version": version})
    return jsonify(_json_safe({"ok": True, "trang_thai": m.status()}))


@app.route("/api/topic_labels")
def api_topic_labels():
    return jsonify({"ok": True, "chu_de": tc.TOPIC_LABELS, "hoc": tc.learned_topic_status()})


@app.route("/api/topic_feedback", methods=["POST"])
def api_topic_feedback():
    """Người dùng sửa/xác nhận chủ đề từng dòng -> nhãn thật cho model chủ đề học dần."""
    st = _state()
    payload = request.get_json(force=True) or {}
    items = payload.get("items") or []
    if not isinstance(items, list) or not all(isinstance(it, dict) for it in items):
        return _err("Dữ liệu phản hồi không hợp lệ: 'items' phải là danh sách {text, chu_de}.")
    texts = [str(it.get("text") or "") for it in items]
    topics = [str(it.get("chu_de") or "") for it in items]
    bad = sorted({t for t in topics if t not in tc.TOPIC_LABELS})
    if bad:
        return _err("Chủ đề không hợp lệ: " + ", ".join(bad))
    if not any(t.strip() for t in texts):
        return _err("Chưa có dòng nào để lưu.")
    n = tc.record_topic_samples(texts, topics, "nguoi_dung", payload.get("dataset_id") or st.get("social_df_stored"))
    tc.retrain_topic_model_async()
    s = tc.TOPIC_LEARN.status()
    con = max(0, s["hoc_lai_moi"] - s["so_mau_moi_cho_hoc"])
    _log("topic_feedback", {"so_mau": n})
    return jsonify({"ok": True, "so_mau_ghi": n, "tong_mau": s["so_mau"],
                    "thong_bao": f"Đã ghi {n} mẫu, mô hình sẽ học lại khi đủ 20 mẫu mới"
                                 + (f" (còn {con})." if con else " — đang học lại.")})


@app.route("/api/ml_classifiers_retrain", methods=["POST"])
@chi_chu_may
def api_ml_classifiers_retrain():
    """Huấn luyện lại ngay mô hình phụ trợ, không đợi đủ RETRAIN_EVERY_N_NEW mẫu mới.
    Dùng cho nút "Huấn luyện lại ngay" ở trang Thông tin AI.
    """
    try:
        mlc.import_reference_corpora()
        mlc.maybe_retrain_fake_news_classifier(force=True)
    except Exception as e:
        traceback.print_exc()
        return _err(f"Lỗi khi huấn luyện lại: {_de_hieu(e)}", 500)
    return jsonify({"ok": True, "trang_thai": mlc.get_status()})


@app.route("/api/test_models", methods=["POST"])
def api_test_models():
    """Chạy một đoạn văn bản qua các mô hình được chọn và trả kết quả từng mô hình (trang Kiểm thử mô hình).
    Kết quả không được lưu và không dùng làm mẫu học.
    """
    payload = request.get_json(force=True) or {}
    text = (payload.get("text") or "").strip()
    if not text:
        return _err("Chưa nhập văn bản cần kiểm thử.")

    lang_override = payload.get("lang")
    lang = lang_override if lang_override in ("vi", "en") else ta.detect_language(text)

    topic_models = set(payload.get("topic_models", []))
    fake_models = set(payload.get("fake_models", []))
    translate_models = set(payload.get("translate_models", []))

    out = {"lang_phat_hien": lang, "chu_de": {}, "tin_gia": {}, "dich": {}}

    if "zero_shot" in topic_models or "ai" in topic_models:
        try:
            preds = tc.classify_topics_zero_shot([text], [lang])
            out["chu_de"]["zero_shot"] = {"ket_qua": preds[0]["chu_de"], "do_tin_cay": preds[0]["do_tin_cay"]}
        except tc.ModelUnavailableError as e:
            out["chu_de"]["zero_shot"] = {"loi": _de_hieu(e)}
    if "chon" in topic_models or "ml_phu_tro" in topic_models:
        try:
            preds = tc.classify_topics([text], [lang])
            out["chu_de"]["chon"] = {"ket_qua": preds[0]["chu_de"], "do_tin_cay": preds[0]["do_tin_cay"],
                                     "mo_hinh": tc.current_topic_model()["ten"]}
        except Exception as e:
            out["chu_de"]["chon"] = {"loi": _de_hieu(e)}

    if "pretrained" in fake_models:
        try:
            classify_fn = fnai.classify_vi if lang == "vi" else fnai.classify_en
            pred = classify_fn([text])[0]
            out["tin_gia"]["pretrained"] = {
                "ket_qua": pred["du_doan"], "do_tin_cay": pred["do_tin_cay"],
                "mo_hinh": fnai.VI_MODEL_NAME if lang == "vi" else fnai.EN_MODEL_NAME,
            }
        except fnai.ModelUnavailableError as e:
            out["tin_gia"]["pretrained"] = {"loi": _de_hieu(e)}
    if "ml_phu_tro" in fake_models:
        da_huan_luyen = mlc.get_status().get("fakenews", {}).get("da_huan_luyen")
        if not da_huan_luyen:
            out["tin_gia"]["ml_phu_tro"] = {"loi": "Mô hình chưa được huấn luyện đủ dữ liệu (cần ≥30 mẫu THẬT). Xem trang Thông tin."}
        else:
            preds = mlc.predict_fake_news_ml([text])
            out["tin_gia"]["ml_phu_tro"] = {"ket_qua": preds[0] if preds else None}

    huong_dich = fnai.translate_vi_to_en if lang == "vi" else fnai.translate_en_to_vi
    if "gemini" in translate_models:
        try:
            out["dich"]["gemini"] = {"ket_qua": huong_dich([text])[0]}
        except Exception as e:
            out["dich"]["gemini"] = {"loi": _de_hieu(e)}

    return jsonify({"ok": True, **out})


@app.route("/api/topic_models/current")
def api_topic_models_current():
    from core import topic_benchmark as tb
    mseed.kiem_tra()
    ch = tb.load_choice()
    ch.setdefault("ten", tb.model_name(ch.get("key")))
    return jsonify({"ok": True, **ch})


def _bench_worker(job: dict, include_zs: bool) -> dict:
    from core import topic_benchmark as tb
    return tb.run_benchmark(include_zero_shot=include_zs, on_step=lambda i, s: _job_step(job, i))


@app.route("/api/topic_models/benchmark_start", methods=["POST"])
@chi_chu_may
def api_topic_benchmark_start():
    from core import topic_benchmark as tb
    payload = request.get_json(force=True) or {}
    include_zs = bool(payload.get("include_zero_shot", True))
    steps = ["Chuẩn bị dữ liệu có nhãn"] + list(tb.SUPERVISED.values()) + list(tb.ZERO_SHOT.values()) + \
            ["Huấn luyện lại mô hình tốt nhất & lưu"]
    job, existed = _start_job("topic_benchmark", steps, _bench_worker, include_zs)
    return jsonify({"ok": True, "job_id": job["id"], "da_dang_chay": existed})


@app.route("/api/current_summary")
def api_current_summary():
    st = _state()
    out = {"ma_bo": st.get("ma_bo") if "social_df" in st else None}
    if "social_df" in st:
        out["social"] = _social_summary(st)
        out["social"]["so_dong"] = len(st["social_df"])
        out["social"]["hoi_nhan"] = st.get("nhan_can_hoi")
    return jsonify(out)


PIPELINE_STEPS = list(pcore.STEPS)


class JobCancelled(BaseException):
    """Ném ra giữa các bước khi người dùng bấm Huỷ."""


PipelineCancelled = JobCancelled

JOBS: dict = {}
JOBS_LOCK = threading.Lock()


def _job_step(job: dict, i: int, chi_tiet: str | None = None) -> None:
    """Chuyển sang bước i (kiểm tra cờ huỷ trước)."""
    if job["cancel"]:
        raise JobCancelled()
    job["step"] = i
    job["chi_tiet"] = chi_tiet
    job.setdefault("step_started", {})[i] = time.time()


def _job_detail(job: dict, chi_tiet: str, progress: float | None = None) -> None:
    """Cập nhật mô tả tiến độ trong bước hiện tại (vd 'epoch 12/60')."""
    if job["cancel"]:
        raise JobCancelled()
    job["chi_tiet"] = chi_tiet
    if progress is not None:
        job["progress"] = max(0.0, min(1.0, float(progress)))


def _cleanup_old_jobs() -> None:
    cutoff = time.time() - 3600
    with JOBS_LOCK:
        for jid in [j for j, job in JOBS.items() if job["finished_at"] and job["finished_at"] < cutoff]:
            JOBS.pop(jid, None)


def _start_job(kind: str, steps: list, worker, *args):
    """Tạo + chạy 1 tác vụ nền. worker(job, *args) -> result (dict).
    Mỗi phiên chỉ chạy 1 tác vụ cùng loại tại 1 thời điểm."""
    sid = _sid()
    _cleanup_old_jobs()
    with JOBS_LOCK:
        for job in JOBS.values():
            if job["sid"] == sid and job["kind"] == kind and job["status"] == "running":
                return job, True
        job = {
            "id": uuid.uuid4().hex, "sid": sid, "kind": kind, "steps": list(steps),
            "status": "running", "step": 0, "chi_tiet": None, "progress": None,
            "started_at": time.time(), "finished_at": None, "cancel": False,
            "result": None, "error": None, "step_started": {0: time.time()}, "step_times": {},
        }
        JOBS[job["id"]] = job

    def run():
        job["thread_id"] = threading.get_ident()
        status, result, error = "error", None, None
        try:
            result = worker(job, *args)
            status = "done"
        except JobCancelled:
            status = "cancelled"
        except Exception as e:
            traceback.print_exc()
            error = _de_hieu(e)
        job["thread_id"] = None
        if job["status"] == "cancelled" and status != "done":
            return
        job["result"] = result
        job["error"] = error
        job["finished_at"] = time.time()
        job["status"] = status

    threading.Thread(target=run, daemon=True).start()
    return job, False


def _cancel_job(job: dict) -> None:
    """Huỷ tác vụ ngay: đổi trạng thái thành "đã huỷ" và ném JobCancelled vào luồng đang tính.
    Riêng bước cuối, khi đang ghi kết quả, thì để chạy nốt để không ghi dở.
    """
    if job["status"] != "running":
        return
    if job["step"] >= len(job["steps"]) - 1:
        return
    job["cancel"] = True
    job["status"] = "cancelled"
    job["finished_at"] = time.time()
    tid = job.get("thread_id")
    if tid:
        try:
            import ctypes
            ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(tid), ctypes.py_object(JobCancelled))
        except Exception:
            traceback.print_exc()


def _job_public(job: dict) -> dict:
    end = job["finished_at"] or time.time()
    starts = job.get("step_started", {})
    step_secs = []
    for i in range(len(job["steps"])):
        if i not in starts:
            step_secs.append(None)
        elif i + 1 in starts:
            step_secs.append(round(starts[i + 1] - starts[i], 1))
        else:
            step_secs.append(round(end - starts[i], 1))
    out = {
        "job_id": job["id"],
        "loai": job["kind"],
        "ten_du_lieu": job.get("ten_du_lieu"),
        "trang_thai": job["status"],
        "buoc_hien_tai": job["step"],
        "tong_so_buoc": len(job["steps"]),
        "ten_cac_buoc": job["steps"],
        "thoi_gian_tung_buoc": step_secs,
        "chi_tiet": job.get("chi_tiet"),
        "tien_do": job.get("progress"),
        "da_chay_giay": round(end - job["started_at"], 1),
        "huy_yeu_cau": job["cancel"],
        "du_lieu_tam": job.get("live"),
    }
    if job["status"] == "done":
        out["ket_qua"] = job["result"]
    if job["status"] == "error":
        out["loi"] = job["error"]
    return out


def _find_job(sid: str, job_id: str | None, kind: str | None):
    with JOBS_LOCK:
        if job_id:
            job = JOBS.get(job_id)
            return job if (job is not None and job["sid"] == sid) else None
        mine = [j for j in JOBS.values() if j["sid"] == sid and (kind is None or j["kind"] == kind)]
        return max(mine, key=lambda j: j["started_at"]) if mine else None


@app.route("/api/job_status")
def api_job_status():
    sid = _sid()
    job = _find_job(sid, request.args.get("job_id"), request.args.get("kind"))
    if job is None:
        return jsonify({"ok": True, "job": None})
    if job["status"] == "running":
        flask_g.skip_persist = True
    return jsonify({"ok": True, "job": _job_public(job)})


@app.route("/api/job_cancel", methods=["POST"])
def api_job_cancel():
    sid = _sid()
    payload = request.get_json(force=True) or {}
    job = _find_job(sid, payload.get("job_id"), payload.get("kind"))
    if job is None:
        return _err("Không tìm thấy tác vụ này.", 404)
    _cancel_job(job)
    flask_g.skip_persist = True
    return jsonify({"ok": True, "job": _job_public(job)})


def _dac_trung(st: dict, df) -> dict:
    """Đặc trưng đồ thị dùng cho kiểm vòng + ước tính, nhớ theo đúng DataFrame đang nạp."""
    c = st.get("_plan_cache")
    if not (c and c[0] is df):
        c = st["_plan_cache"] = (df, precheck.dac_trung(df))
    return c[1]


@app.route("/api/pipeline_plan")
def api_pipeline_plan():
    """Xem trước khi chạy: có chắc chắn 0 buồng không, chạy mất bao lâu, có nên chạy theo chủ đề không."""
    st = _state()
    df = st.get("social_df")
    if df is None or len(df) == 0:
        return _err("Chưa có dữ liệu. Hãy nạp dữ liệu ở trang Nạp dữ liệu hoặc Mô phỏng dữ liệu.")
    return jsonify(_json_safe({"ok": True, **precheck.ke_hoach(df, eparams.get_params(), _dac_trung(st, df))}))


def _run_pipeline_core(st: dict, df, percentile: int, on_step=None, params=None, on_detail=None,
                       seed: int | None = None, chia: dict | None = None, con_dung=None) -> dict:
    """Thân phân tích, dùng chung cho route đồng bộ và tác vụ nền. Phần tính toán ở core/pipeline_core.py.
    Kết quả chỉ ghi vào phiên ở bước cuối, nên huỷ giữa chừng thì kết quả đang có vẫn giữ nguyên.
    """
    over = {**(params or {}), "phan_vi": percentile}
    if seed is not None:
        over["seed"] = seed
    p = eparams.load_params(over)["params"]
    topic_cache = dict(st.get("topic_cache") or {})
    out = pcore.compute_pipeline(df, p, on_step=on_step, on_detail=on_detail,
                                 layout_max_nodes=GRAPH_JSON_DEFAULT_MAX_NODES, topic_cache=topic_cache, chia=chia)
    if on_step:
        on_step(pcore.STEP_SAVE)
    if con_dung is not None and not con_dung():
        raise JobCancelled()
    summary = out["summary"]
    for k in ("graph", "partition", "community_metrics", "thresholds", "classification", "homology_global",
              "louvain_result", "layout", "huong_canh", "df_chuan", "df_annot", "user_echo", "user_thresholds",
              "params_dung", "topic_meta", "community_topics", "chamber_profiles", "signal_profiles"):
        st[k] = out[k]
    st["topic_cache"] = topic_cache
    st["graph_stats"] = summary["graph_stats"]
    for k in ("account_table", "flow_index", "flow_cache", "user_profile_cache"):
        st.pop(k, None)
    result = {**summary, "classification": out["classification"]}
    st["pipeline_summary"] = summary
    if con_dung is not None and not con_dung():
        for k in (*PIPELINE_RESULT_KEYS, *USER_CENTRIC_KEYS):
            if k != "topic_cache":
                st.pop(k, None)
        raise JobCancelled()
    return result


def _pipeline_worker(job: dict, st: dict, df, percentile: int, params: dict | None = None,
                     chia: dict | None = None) -> dict:
    chia = ptn.chuan_hoa_tuy_chon(chia)
    result = _run_pipeline_core(st, df, percentile, lambda i: _job_step(job, i), params=params, chia=chia,
                                con_dung=lambda: st.get("social_df") is df and not job["cancel"],
                                on_detail=lambda text, frac=None: _job_detail(job, text, frac))
    try:
        _log("build_pipeline", {
            "percentile": percentile, "so_cong_dong": result["so_cong_dong"],
            "so_echo_chamber": result["so_echo_chamber"],
            "thoi_gian_giay": round(time.time() - job["started_at"], 1), "cach_chia": chia,
        }, st=st, sid=job["sid"])
        precheck.ghi_lan_chay(time.time() - job["started_at"],
                              precheck.giay_chuan(_dac_trung(st, df), chia["kieu"], ptn.co_igraph()))
    except Exception:
        traceback.print_exc()
    _persist_state_now(job["sid"])
    return result


def _persist_state_now(sid: str) -> None:
    """Ghi state xuống đĩa từ thread nền (không có request context)."""
    if sid in SESSION_STORE:
        _write_session_cache(sid)


def _ram_guard(n_rows: int, mb_per_1k: float, viec: str, bo_qua: bool = False):
    """Chặn tác vụ nặng khi chắc chắn không đủ RAM, tránh hệ điều hành dừng server và mất phiên đang làm.
    Không đo được RAM thì cho chạy.
    """
    if bo_qua:
        return None
    trong = dred.ram_trong_mb()
    if trong is None:
        return None
    can = int(dred.RAM_NEN_MB + mb_per_1k * n_rows / 1000)
    try:
        import psutil
        dang_dung = int(psutil.Process().memory_info().rss // 2**20)
    except Exception:
        dang_dung = 0
    if can > 0.9 * (trong + dang_dung):
        gb = lambda mb: f"{mb / 1024:.1f}".replace(".", ",")
        return _err(f"Không đủ RAM để {viec}: bộ dữ liệu {dred._so(n_rows)} dòng cần khoảng {gb(can)} GB, "
                    f"máy chỉ còn khoảng {gb(trong + dang_dung)} GB dùng được. Hãy rút gọn bộ dữ liệu ở trang "
                    f"Nạp dữ liệu (mục Rút gọn bộ dữ liệu) hoặc đóng bớt ứng dụng khác rồi chạy lại.", 409)
    return None


@app.route("/api/build_pipeline_start", methods=["POST"])
def api_build_pipeline_start():
    st = _state()
    payload = request.get_json(force=True) or {}
    params = payload.get("params") if isinstance(payload.get("params"), dict) else None
    try:
        percentile = int(payload.get("percentile") or (params or {}).get("phan_vi")
                         or eparams.get_params()["phan_vi"])
        eparams.load_params({**(params or {}), "phan_vi": percentile})
    except ValueError as e:
        return _err(_de_hieu(e))
    df = st.get("social_df")
    if df is None or len(df) == 0:
        return _err("Chưa có dữ liệu. Hãy nạp dữ liệu ở trang Nạp dữ liệu hoặc Mô phỏng dữ liệu.")
    bad = _ram_guard(len(df), dred.HE_SO_RAM_MB, "chạy phân tích", bool(payload.get("bo_qua_kiem_tra_ram")))
    if bad:
        return bad
    _ghi_da_dung_bo(st)
    job, existed = _start_job("pipeline", PIPELINE_STEPS, _pipeline_worker, st, df, percentile, params,
                              ptn.chuan_hoa_tuy_chon(payload.get("chia")))
    job.setdefault("ten_du_lieu", st.get("social_df_filename"))
    return jsonify({"ok": True, "job_id": job["id"], "da_dang_chay": existed})


@app.route("/api/build_pipeline_status")
def api_build_pipeline_status():
    sid = _sid()
    job = _find_job(sid, request.args.get("job_id"), "pipeline")
    if job is None:
        return jsonify({"ok": True, "job": None})
    if job["status"] == "running":
        flask_g.skip_persist = True
    return jsonify({"ok": True, "job": _job_public(job)})


@app.route("/api/build_pipeline_cancel", methods=["POST"])
def api_build_pipeline_cancel():
    sid = _sid()
    payload = request.get_json(force=True) or {}
    job = _find_job(sid, payload.get("job_id"), "pipeline")
    if job is None:
        return _err("Không tìm thấy tiến trình quy trình phân tích này.", 404)
    _cancel_job(job)
    flask_g.skip_persist = True
    return jsonify({"ok": True, "job": _job_public(job)})


@app.route("/api/build_pipeline", methods=["POST"])
def api_build_pipeline():
    """Bản đồng bộ (giữ để tương thích)."""
    st = _state()
    payload = request.get_json(force=True) or {}
    percentile = _num(payload.get("percentile"), 70)
    df = st.get("social_df")
    if df is None or len(df) == 0:
        return _err("Chưa có dữ liệu. Hãy nạp dữ liệu trước.")
    try:
        result = _run_pipeline_core(st, df, percentile)
        _log("build_pipeline", {"percentile": percentile, "so_cong_dong": result["so_cong_dong"],
                                 "so_echo_chamber": result["so_echo_chamber"]})
        return jsonify(result)
    except Exception as e:
        traceback.print_exc()
        return _err(f"Lỗi khi chạy phân tích: {_de_hieu(e)}", 500)


@app.route("/api/pipeline_summary")
def api_pipeline_summary():
    st = _state()
    return jsonify(_json_safe({"ok": True, "tom_tat": st.get("pipeline_summary"),
                               "classification": st.get("classification")}))


GRAPH_JSON_DEFAULT_MAX_NODES = 2000


@app.route("/api/graph_json")
def api_graph_json():
    """Dữ liệu sơ đồ mạng đã có sẵn toạ độ (tính ở bước 'Tính bố cục sơ đồ
    mạng'). Định dạng gọn: nodes là list object, edges là [i, j, w] theo chỉ số."""
    st = _state()
    g = st.get("graph")
    if g is None:
        return _err("Chưa dựng đồ thị. Hãy chạy phân tích trước.")
    partition = st.get("partition", {})
    classification = st.get("classification", {})
    layout = st.get("layout")
    if layout is None:
        layout = glayout.compute_layout(g, partition, classification, max_nodes=GRAPH_JSON_DEFAULT_MAX_NODES)
        st["layout"] = layout
    social_df = st.get("social_df")
    code_map = ucodec.build_code_map(social_df, "social") if social_df is not None else {}

    pos = layout["positions"]
    index = {}
    nodes = []
    has_stance = False
    udf = st.get("user_echo")
    nhan_map = dict(zip(udf["node"], udf["nhan"])) if udf is not None and len(udf) else {}
    topic_meta = st.get("topic_meta") or {}
    chu_de_ds = [t["ten"] for t in topic_meta.get("danh_sach_chu_de", [])] if "danh_sach_chu_de" in topic_meta \
        else sorted({t for t in (udf["chu_de_chinh"] if udf is not None and len(udf) else []) if t is not None}, key=str)
    t_idx = {t: i for i, t in enumerate(chu_de_ds)}
    topic_map = dict(zip(udf["node"], udf["chu_de_chinh"])) if udf is not None and len(udf) else {}
    for i, (n, (x, y)) in enumerate(pos.items()):
        index[n] = i
        cid = partition.get(n)
        c = classification.get(cid) if cid is not None else None
        stance = g.nodes[n].get("stance")
        has_stance = has_stance or bool(stance)
        nodes.append({
            "id": code_map.get(n, str(n)),
            "x": x, "y": y,
            "g": cid if c is not None else -1,
            "f": g.nodes[n].get("fake_exposure_ratio", 0.0),
            "n": g.nodes[n].get("n_interactions", 0),
            "d": g.degree(n),
            "e": bool(c and c.get("la_echo_chamber")),
            "s": stance,
            "l": uecho.NHAN_NGAN.get(nhan_map.get(n)) if nhan_map else None,
            "t": t_idx.get(topic_map.get(n), -1),
        })
    from core.community_flow import edge_label
    _lt = {"real": 0, "fake": 1, "khac": 2}
    edges = [[index[u], index[v], w, int("va" in ((g[u][v].get("loai") or ()) if g.has_edge(u, v) else ())),
              _lt[edge_label(g[u][v].get("labels") if g.has_edge(u, v) else None)]]
             for u, v, w in layout["edges"]]
    groups = [{**grp, "id": (grp["id"] if grp["id"] is None else (int(grp["id"]) if str(grp["id"]).lstrip("-").isdigit() else grp["id"]))}
              for grp in layout["groups"]]
    ctopics = st.get("community_topics") or {}
    profs = st.get("chamber_profiles") or {}
    origin, ho_so = _chamber_origin(st)
    for grp in groups:
        cid = _match_community(grp["id"], partition)
        c = classification.get(cid) or {}
        ct = ctopics.get(cid) or {}
        pf = profs.get(cid) or {}
        cds = pf.get("chu_de_chinh") or []
        phe = pf.get("phe_chi_phoi") or ({"loai_phe": ct.get("loai_phe"), "phe": ct.get("phe_chu"),
                                          "ty_le": ct.get("ty_le_phe_chu")} if ct.get("phe_chu") is not None else None)
        grp.update(la_echo_chamber=bool(c.get("la_echo_chamber")), n_loi=int(c.get("so_loi", 0)),
                   n_ria=int(c.get("so_ria", 0)), chu_de=(cds[0]["ten"] if cds else ct.get("chu_de_chinh")),
                   phe=phe, loai_buong=pf.get("loai_buong") or ("khong_phai_buong" if c else None),
                   phan_loai_mo_phong=(origin.get(cid) or {}).get("phan_loai"))
    return jsonify({
        "ok": True, "nodes": nodes, "edges": edges, "groups": groups,
        "tong_so_nut": g.number_of_nodes(), "so_nut_hien_thi": len(nodes),
        "truncated": len(nodes) < g.number_of_nodes(), "co_quan_diem": has_stance,
        "chu_de_ds": chu_de_ds, "co_nhan_ca_nhan": bool(nhan_map),
        "huong_canh": st.get("huong_canh"),
        "co_canh_va": any(e[3] for e in edges), "ho_so_mo_phong": ho_so,
    })



def _need_user_echo(st: dict):
    """None nếu đã có kết quả chấm điểm người dùng; ngược lại response 409."""
    if st.get("user_echo") is None or st.get("graph") is None or st.get("classification") is None:
        return jsonify({"loi": "Chưa chạy phân tích phát hiện buồng âm vang.", "can_chay_pipeline": True}), 409
    return None


def _lru_put(cache: dict, key, value, limit: int) -> None:
    cache[key] = value
    while len(cache) > limit:
        cache.pop(next(iter(cache)))


def _user_record(st: dict, node) -> dict | None:
    udf = st.get("user_echo")
    if udf is None or node not in udf.index:
        return None
    return udf.loc[node].to_dict()


def _user_chi_so(st: dict, rec: dict) -> dict:
    return uecho.indicator_detail(rec, st.get("user_thresholds") or {})


def _flow_index(st: dict) -> dict:
    fi = st.get("flow_index")
    if fi is None:
        from core import info_flow as ifl
        fi = ifl.build_flow_index(st["df_annot"])
        st["flow_index"] = fi
    return fi


def _user_bundle(st: dict, node) -> dict:
    """{rec, ho_so, luong, tom_tat} cho 1 người (cache flow_cache ≤ 200, user_profile_cache ≤ 500)."""
    from core import explain_text as etext
    from core import info_flow as ifl
    from core import user_profile as uprof
    params = st.get("params_dung") or eparams.get_params()
    rec = _user_record(st, node) or {}
    code_map = _code_map(st)
    fi = _flow_index(st)
    pc = st.setdefault("user_profile_cache", {})
    ho_so = pc.get(node)
    if ho_so is None:
        ho_so = uprof.build_user_profile(node, st["df_annot"], st["graph"], st["partition"], st["user_echo"], params,
                                         classification=st["classification"], code_map=code_map, flow_index=fi)
        _lru_put(pc, node, ho_so, 500)
    fc = st.setdefault("flow_cache", {})
    luong = fc.get(node)
    if luong is None:
        luong = ifl.explain_user_flow(node, st["df_annot"], st["graph"], st["partition"], st["classification"],
                                      st["user_echo"], params, flow_index=fi, code_map=code_map)
        _lru_put(fc, node, luong, 200)
    labels = dict(zip(st["user_echo"]["node"], st["user_echo"]["nhan"]))
    ctx = uprof.summary_context(node, rec, ho_so, luong, st["graph"], labels, params, _display_code(st, node))
    return {"rec": rec, "ho_so": ho_so, "luong": luong, "tom_tat": etext.compose_user_summary(ctx)}


@app.route("/api/echo_params", methods=["GET", "POST"])
def api_echo_params():
    if request.method == "GET":
        return jsonify({"ok": True, "params": eparams.get_params(), "mac_dinh": eparams.DEFAULTS,
                        "khoang": eparams.MO_TA_KHOANG})
    payload = request.get_json(force=True) or {}
    try:
        params = eparams.save_params(payload)
    except ValueError as e:
        return _err(_de_hieu(e))
    _log("echo_params", {"cap_nhat": sorted(payload)})
    return jsonify({"ok": True, "params": params, "can_chay_lai_pipeline": True})


@app.route("/api/user_echo")
def api_user_echo():
    st = _state()
    bad = _need_user_echo(st)
    if bad:
        return bad
    node = _resolve_node(st, (request.args.get("node") or "").strip())
    rec = _user_record(st, node) if node is not None else None
    if rec is None:
        return _err("Không tìm thấy người dùng này trong kết quả hiện tại.", 404)
    return jsonify(_json_safe({
        "ok": True, "node": node, "hien_thi": _display_code(st, node), "nhan": rec.get("nhan"),
        "ten_nhan": uecho.TEN_NHAN.get(rec.get("nhan")), "muc_nguy_co": rec.get("muc_nguy_co"),
        "la_buong": bool(rec.get("la_buong")), "community_id": rec.get("community_id"),
        "n_tuong_tac": rec.get("n_tuong_tac"), "dat_ca_nhan": rec.get("dat_ca_nhan"),
        "so_chi_so_dat": rec.get("so_chi_so_dat"), "diem_ca_nhan": rec.get("diem_ca_nhan"),
        "muc_chinh_xac": rec.get("muc_chinh_xac"), "co_lap_cau_truc": bool(rec.get("co_lap_cau_truc")),
        "chi_so": _user_chi_so(st, rec),
    }))


@app.route("/api/user_flow")
def api_user_flow():
    st = _state()
    bad = _need_user_echo(st)
    if bad:
        return bad
    node = _resolve_node(st, (request.args.get("node") or "").strip())
    if node is None or _user_record(st, node) is None:
        return _err("Không tìm thấy người dùng này trong kết quả hiện tại.", 404)
    b = _user_bundle(st, node)
    return jsonify(_json_safe({"ok": True, "node": node, "hien_thi": _display_code(st, node),
                               "nhan": b["rec"].get("nhan"), "luong": b["luong"], "ho_so": b["ho_so"],
                               "tom_tat": b["tom_tat"]}))


@app.route("/api/community_flow")
def api_community_flow():
    """Luồng thông tin trong 1 cộng đồng (vai trò, loại tin của cạnh, vòng khép kín) cho trang Đồ thị."""
    from core import community_flow as cflow
    st = _state()
    if st.get("graph") is None or st.get("partition") is None:
        return _err("Chưa chạy phân tích phát hiện buồng.")
    cid = _match_community(request.args.get("id"), st["partition"])
    if cid is None:
        return _err("Không có cộng đồng này trong kết quả hiện tại.", 404)
    params = st.get("params_dung") or eparams.get_params()
    return jsonify(_json_safe({"ok": True, **cflow.compute(cid, st["graph"], st["partition"], st.get("classification") or {},
                                                          st.get("df_annot"), _code_map(st), params)}))


STATUS_KEYS = ("trang_thai_cong_dong", "kiem_tra_dieu_kien", "cong_bat_buoc", "muc_thieu", "so_muc_thieu",
               "ly_do_khong_danh_dau", "so_thanh_vien_P5", "ghi_chu_trang_thai", "so_thanh_vien_dat",
               "so_thanh_vien_du_dl", "so_dieu_kien_dat", "dat_dieu_kien_6")


def _chamber_row(p: dict, c: dict | None = None) -> dict:
    cds = p.get("chu_de_chinh") or []
    row = {"community_id": p["community_id"], "hien_thi": p["hien_thi"], "loai_buong": p["loai_buong"],
           "chu_de_chinh_1": cds[0] if cds else None, "phe_chi_phoi": p.get("phe_chi_phoi"),
           "so_thanh_vien": p["so_thanh_vien"], "so_loi": p["so_loi"], "so_ria": p["so_ria"],
           "tom_tat": p.get("tom_tat"), "van_de": [v["ten"] for v in (p.get("van_de") or [])[:3]]}
    if c:
        row.update({k: c.get(k) for k in STATUS_KEYS})
    return row


@app.route("/api/chamber_profiles")
def api_chamber_profiles():
    st = _state()
    bad = _need_user_echo(st)
    if bad:
        return bad
    profs = st.get("chamber_profiles") or {}
    cls = st["classification"]
    rows = sorted((_chamber_row(p, cls.get(p["community_id"])) for p in profs.values()), key=lambda r: -r["so_thanh_vien"])
    n_buong = sum(1 for c in cls.values() if c.get("la_echo_chamber"))
    sig = st.get("signal_profiles") or {}
    dau_hieu = []
    for cid, c in cls.items():
        if c.get("trang_thai_cong_dong") != "dau_hieu":
            continue
        p = sig.get(cid) or {"community_id": cid, "hien_thi": f"Cộng đồng #{cid}", "loai_buong": "khong_phai_buong",
                             "chu_de_chinh": [], "so_thanh_vien": c.get("so_thanh_vien"), "so_loi": c.get("so_loi", 0),
                             "so_ria": c.get("so_ria", 0), "tom_tat": None}
        dau_hieu.append({**_chamber_row(p, c), "co_ho_so": cid in sig})
    dau_hieu.sort(key=lambda r: (r["so_muc_thieu"] or 0, -(r["so_thanh_vien"] or 0)))
    origin, ho_so = _chamber_origin(st)
    for r in rows + dau_hieu:
        if r.get("community_id") in origin:
            r["nguon_goc"] = origin[r["community_id"]]
    params = st.get("params_dung") or eparams.get_params()
    return jsonify(_json_safe({"ok": True, "chamber": rows, "meta": {**(st.get("topic_meta") or {}), "khong_nhan": bool((st.get("pipeline_summary") or {}).get("khong_nhan"))},
                               "so_buong": n_buong, "so_ho_so": len(rows), "ho_so_mo_phong": ho_so,
                               "dau_hieu": dau_hieu, "so_dau_hieu": len(dau_hieu),
                               "dau_hieu_so_muc_thieu_toi_da": int(params.get("dau_hieu_so_muc_thieu_toi_da", 1)),
                               "trang_thai_dem": ed.count_status(cls)}))


@app.route("/api/chamber_profile")
def api_chamber_profile():
    st = _state()
    bad = _need_user_echo(st)
    if bad:
        return bad
    cid = _match_community(request.args.get("id"), st["partition"])
    if cid is None or cid not in st["classification"]:
        return _err("Không có cộng đồng này trong kết quả hiện tại.", 404)
    profs = st.get("chamber_profiles") or {}
    prof = profs.get(cid) or (st.get("signal_profiles") or {}).get(cid)
    if prof is None:
        from core import chamber_profile as cprof
        params = st.get("params_dung") or eparams.get_params()
        prof = cprof.build_chamber_profiles(st["df_annot"], st["graph"], st["partition"], st["classification"],
                                            st["user_echo"], st["thresholds"], params, topic_meta=st.get("topic_meta"),
                                            community_topics=st.get("community_topics"), code_map=_code_map(st),
                                            only=[cid]).get(cid)
        if prof is not None and st["classification"][cid].get("la_echo_chamber"):
            profs[cid] = prof
    if prof is not None and "van_de" not in prof:
        from core import chamber_profile as cprof
        try:
            prof["van_de"] = cprof.van_de_cua_cong_dong(st.get("df_annot"), st["partition"], cid,
                                                        int((st.get("params_dung") or eparams.get_params()).get("seed", 42)))
        except Exception:
            traceback.print_exc()
            prof["van_de"] = []
    udf = st["user_echo"]
    mem = udf[udf["community_id"] == cid]
    nhan = request.args.get("nhan") or "tat_ca"
    if nhan != "tat_ca":
        mem = mem[mem["nhan"] == nhan]
    sap_xep = request.args.get("sap_xep") or "diem"
    if sap_xep == "tuong_tac":
        mem = mem.sort_values("n_tuong_tac", ascending=False, kind="stable")
    elif sap_xep == "ma":
        codes = _code_map(st)
        mem = mem.assign(_k=[int(str(codes.get(n, "0"))[1:] or 0) if str(codes.get(n, "")).startswith("U") else 0
                             for n in mem["node"]]).sort_values("_k", kind="stable")
    else:
        mem = mem.assign(_k=[-1 if v is None else v for v in mem["diem_ca_nhan"]]).sort_values(
            "_k", ascending=False, kind="stable")
    size = max(1, min(200, _arg_int("kich_thuoc", 25)))
    total = len(mem)
    pages = max(1, -(-total // size))
    page = max(1, min(pages, _arg_int("trang", 1)))
    from core import user_profile as uprof
    params = st.get("params_dung") or eparams.get_params()
    pcache = st.setdefault("user_profile_cache", {})
    thanh_vien = []
    for r in mem.iloc[(page - 1) * size: page * size].to_dict("records"):
        n = r["node"]
        hp = pcache.get(n)
        if hp is None:
            hp = uprof.build_user_profile(n, st["df_annot"], st["graph"], st["partition"], udf, params,
                                          classification=st["classification"], code_map=_code_map(st),
                                          flow_index=_flow_index(st))
            _lru_put(pcache, n, hp, 500)
        thanh_vien.append({"node": n, "hien_thi": _display_code(st, n), "nhan": r["nhan"],
                           "diem_ca_nhan": r["diem_ca_nhan"], "vai_tro": hp["vai_tro"],
                           "chu_de_chinh": r.get("chu_de_chinh"),
                           **{x: (None if r.get(x) is None or r.get(x) != r.get(x) else round(float(r[x]), 4))
                              for x in ("P1", "P2", "P3", "P4", "P6")}, "P5": int(r.get("P5") or 0),
                           "dat_ca_nhan": (None if r.get("dat_ca_nhan") is None or r.get("dat_ca_nhan") != r.get("dat_ca_nhan")
                                           else bool(r["dat_ca_nhan"]))})
    if prof is None:
        c = st["classification"][cid]
        prof = {"community_id": cid, "hien_thi": f"Cộng đồng #{cid}", "loai_buong": "khong_phai_buong",
                "so_thanh_vien": c.get("so_thanh_vien"), "so_loi": c.get("so_loi", 0), "so_ria": c.get("so_ria", 0),
                "so_theo_cach_cu": c.get("so_thanh_vien"),
                "chu_de_chinh": [], **{k: v for k, v in (st.get("community_topics") or {}).get(cid, {}).items()}}
    c = st["classification"][cid]
    origin, _ = _chamber_origin(st)
    return jsonify(_json_safe({"ok": True, **prof, **{k: c.get(k) for k in STATUS_KEYS},
                               "hien_thi": prof.get("hien_thi") if c.get("la_echo_chamber") else f"Cộng đồng #{cid}",
                               "nguon_goc": origin.get(cid),
                               "thanh_vien": thanh_vien, "trang": page, "tong_so_trang": pages,
                               "tong_thanh_vien": total}))


@app.route("/api/echo_communities")
def api_echo_communities():
    st = _state()
    classification = st.get("classification")
    if classification is None:
        return _err("Chưa có kết quả phân loại. Hãy chạy phân tích trước.")
    return jsonify(_json_safe(classification))


@app.route("/api/echo_user")
def api_echo_user():
    st = _state()
    node_input = request.args.get("node")
    if not node_input:
        return _err("Thiếu tham số 'node'.")
    partition = st.get("partition")
    classification = st.get("classification")
    if partition is None or classification is None:
        return _err("Chưa chạy phân tích.")
    node = _resolve_node(st, node_input)
    if node is None:
        return _err(f"Không tìm thấy người dùng '{node_input}' (đã thử cả mã gốc lẫn mã ẩn danh) trong dữ liệu hiện tại.", 404)
    info = ed.find_echo_chamber_of_user(classification, partition, node)
    if info is None:
        return jsonify({
            "node": node, "tim_thay": True, "co_echo_chamber": False,
            "ghi_chu": "Người dùng thuộc cộng đồng quá nhỏ (<3 thành viên), không đủ để đánh giá.",
        })
    info["node"] = node
    info["tim_thay"] = True
    rec = _user_record(st, node)
    if rec is not None:
        info["nhan"] = rec.get("nhan")
        info["muc_nguy_co_ca_nhan"] = rec.get("muc_nguy_co")
        info["chi_so"] = _user_chi_so(st, rec)
    return jsonify(_json_safe(info))


BASELINE_STEPS = ["Lấy cách chia cộng đồng EchoScope đang dùng (Louvain)", "Label Propagation", "Girvan–Newman",
                  "Áp 5 điều kiện + điều kiện 6 lên từng cách chia", "Tính β₁ biến thể còn lại",
                  "So sánh các quy tắc kết luận buồng", "Lưu kết quả"]

DK_TEN = {"dieu_kien_1_density": "mật độ", "dieu_kien_2_external_thap": "khép kín",
          "dieu_kien_3_scc": "liên thông mạnh", "dieu_kien_4_betti1": "β₁", "dieu_kien_5": "đồng nhất nội dung"}

QUY_TAC = [
    ("B1", "Chỉ mật độ", "Điều kiện 1",
     lambda c, d: d.get("dieu_kien_1_density")),
    ("B2", "Mật độ + khép kín", "Điều kiện 1, 2",
     lambda c, d: d.get("dieu_kien_1_density") and d.get("dieu_kien_2_external_thap")),
    ("B3", "Mật độ + khép kín + đồng nhất nội dung", "Điều kiện 1, 2, 5",
     lambda c, d: d.get("dieu_kien_1_density") and d.get("dieu_kien_2_external_thap") and d.get("dieu_kien_5")),
    ("M2−β₁", "Như EchoScope nhưng bỏ điều kiện β₁", "Điều kiện 1, 2, 3, 5 + điều kiện 6",
     lambda c, d: all(v for k, v in d.items() if k != "dieu_kien_4_betti1") and c.get("dat_dieu_kien_6") is not False),
    ("M1", "Đủ 5 điều kiện nhóm (chưa xét người dùng)", "Điều kiện 1–5",
     lambda c, d: c.get("so_dieu_kien_dat", 0) == 5),
    ("M2", "EchoScope hiện tại", "Điều kiện 1–5 + điều kiện 6",
     lambda c, d: bool(c.get("la_echo_chamber"))),
]


def _partition_summary(cls: dict, partition: dict, min_size: int) -> dict:
    sizes: dict = {}
    for c in partition.values():
        sizes[c] = sizes.get(c, 0) + 1
    buong = sorted((cid for cid, c in cls.items() if c.get("la_echo_chamber")), key=lambda x: -cls[x]["so_thanh_vien"])
    b1 = [c.get("betti_1", 0) for c in cls.values()]
    return {
        "so_cong_dong_danh_gia": len(cls),
        "so_cong_dong_qua_nho": sum(1 for v in sizes.values() if v < min_size),
        "so_buong": len(buong),
        "so_dau_hieu": sum(1 for c in cls.values() if c.get("trang_thai_cong_dong") == "dau_hieu"),
        "so_loi": int(sum(c.get("so_loi", 0) for c in cls.values())),
        "so_nguoi_trong_buong": int(sum(cls[x]["so_thanh_vien"] for x in buong)),
        "buong": [{"id": x, "so_thanh_vien": cls[x]["so_thanh_vien"], "so_loi": cls[x].get("so_loi", 0),
                   "betti_1": cls[x].get("betti_1")} for x in buong[:12]],
        "betti_1_trung_binh": round(sum(b1) / len(b1), 3) if b1 else None,
    }


def _modularity(g, partition: dict):
    import networkx as nx
    groups: dict = {}
    for n, c in partition.items():
        groups.setdefault(c, set()).add(n)
    try:
        return round(nx.community.modularity(g.to_undirected(), list(groups.values())), 4)
    except Exception:
        return None


def _rules_compare(cls: dict) -> list:
    web = {cid for cid, c in cls.items() if c.get("la_echo_chamber")}
    out = []
    for ma, ten, dk, fn in QUY_TAC:
        chon = sorted((cid for cid, c in cls.items() if fn(c, c.get("chi_tiet_dieu_kien") or {})),
                      key=lambda x: -cls[x]["so_thanh_vien"])
        rows = []
        for cid in chon:
            c = cls[cid]
            d = c.get("chi_tiet_dieu_kien") or {}
            truot = [DK_TEN.get(k, k) for k, v in d.items() if not v]
            if c.get("dat_dieu_kien_6") is False:
                truot.append("điều kiện 6 (đa số thành viên tự đạt)")
            rows.append({"id": cid, "so_thanh_vien": c["so_thanh_vien"], "betti_1": c.get("betti_1"),
                         "la_buong_web": cid in web, "trang_thai_web": c.get("trang_thai_cong_dong"),
                         "web_truot": truot})
        out.append({"ma": ma, "ten": ten, "dieu_kien": dk, "so_cong_dong": len(chon),
                    "so_nguoi": int(sum(cls[x]["so_thanh_vien"] for x in chon)),
                    "so_trung_web": sum(1 for x in chon if x in web),
                    "so_them_so_voi_web": sum(1 for x in chon if x not in web),
                    "so_bo_sot_so_voi_web": sum(1 for x in web if x not in chon),
                    "cong_dong": rows[:30]})
    return out


def _baselines_compute(st: dict, on_step=None, on_detail=None) -> dict:
    """Trang So sánh thuật toán.
    (A) Đổi riêng bước 'Phân cụm cộng đồng': Louvain của web / Label Propagation / Girvan–Newman, giữ nguyên
        mọi bước còn lại (5 điều kiện có β₁, chỉ số người dùng, điều kiện 6).
    (B) Giữ cách chia của web, đổi quy tắc kết luận buồng (B1, B2, B3, M2−β₁, M1, M2)."""
    from core import pipeline_core as pcore
    step = on_step or (lambda i, t=None: None)
    detail = on_detail or (lambda t, f=None: None)
    g = st["graph"]
    params = st.get("params_dung") or eparams.get_params()
    min_size = int(params.get("kich_thuoc_toi_thieu_cong_dong", 3))
    n = g.number_of_nodes()
    bien_the = params.get("bien_the_homology", "chinh_quy")
    khac = "khong_chinh_quy" if bien_the == "chinh_quy" else "chinh_quy"

    step(0, f"{n:,} đỉnh · {g.number_of_edges():,} cạnh".replace(",", "."))
    lr = st.get("louvain_result") or {}
    rows = {"louvain": {"ten": "Louvain", "la_web": True, "partition": st["partition"],
                        "so_cong_dong": len(set(st["partition"].values())),
                        "modularity": lr.get("modularity") if lr.get("modularity") is not None else _modularity(g, st["partition"]),
                        "thoi_gian_giay": lr.get("thoi_gian_giay")}}
    step(1)
    rows["label_propagation"] = bm.run_label_propagation(g)
    cap = 400
    step(2, f"Bỏ qua: đồ thị có {n:,} đỉnh > {cap}".replace(",", ".") if n > cap else "Cắt dần cạnh có độ trung gian cao nhất…")
    rows["girvan_newman"] = bm.run_girvan_newman(g, node_cap=cap)

    step(3)
    for key, r in rows.items():
        part = r.get("partition") or {}
        if not part:
            r.update({"so_buong": None, "betti_1_trung_binh": None})
            continue
        if r.get("la_web"):
            cls = st["classification"]
        else:
            detail(f"{r['ten']}: tính 5 điều kiện và chỉ số người dùng", None)
            cls = pcore.detect_on_partition(st["df_annot"], g, part, params,
                                            on_detail=lambda t, f=None, nm=r["ten"]: detail(f"{nm}: {t}", f))["classification"]
        r.update(_partition_summary(cls, part, min_size))
        r["_cls_ids"] = set(cls)

    step(4)
    for key, r in rows.items():
        part = r.pop("partition", None) or {}
        ids = r.pop("_cls_ids", set())
        r["bien_the_homology"] = bien_the
        if not part:
            r["betti_1_bien_the_khac"] = None
            continue
        detail(f"{r['ten']} · biến thể {'không chính quy' if khac == 'khong_chinh_quy' else 'chính quy'}", None)
        hom = ph.compute_per_community_homology(g, part, max_two_paths_per_community=300_000, bien_the=khac)
        vals = [v["betti_1"] for cid, v in hom.items() if cid in ids]
        r["betti_1_bien_the_khac"] = round(sum(vals) / len(vals), 3) if vals else None

    step(5)
    quy_tac = _rules_compare(st["classification"])
    step(6)
    return {"thuat_toan": rows, "quy_tac": quy_tac,
            "meta": {"so_dinh": n, "so_canh": g.number_of_edges(), "bien_the_homology": bien_the,
                     "che_do_phat_hien": params.get("che_do_phat_hien", "M2"), "phan_vi": params.get("phan_vi"),
                     "so_buong_web": sum(1 for c in st["classification"].values() if c.get("la_echo_chamber")),
                     "thoi_diem": time.strftime("%H:%M %d/%m/%Y")}}


def _baselines_worker(job: dict, st: dict) -> dict:
    results = _baselines_compute(st, on_step=lambda i, t=None: _job_step(job, i, t),
                                 on_detail=lambda t, f=None: _job_detail(job, t, f))
    if job["cancel"] or st.get("classification") is None:
        raise JobCancelled()
    st["baselines_result"] = results
    _persist_state_now(job["sid"])
    return {"ket_qua": _json_safe(results)}


@app.route("/api/baselines_compare_start", methods=["POST"])
def api_baselines_compare_start():
    """Bản chạy nền (JOBS, loại "baselines") — trang theo dõi tiến độ từng bước qua /api/job_status."""
    st = _state()
    if st.get("graph") is None or st.get("classification") is None:
        return _err("Chưa có kết quả phát hiện buồng. Hãy chạy phân tích trước ở trang Sơ đồ mạng.")
    if st.get("df_annot") is None:
        return _err("Kết quả quy trình phân tích đã cũ (thiếu dữ liệu đã chuẩn hoá). Hãy chạy lại quy trình phân tích ở trang Sơ đồ mạng.")
    job, existed = _start_job("baselines", BASELINE_STEPS, _baselines_worker, st)
    return jsonify({"ok": True, "job_id": job["id"], "da_dang_chay": existed})


@app.route("/api/baselines_compare", methods=["POST"])
def api_baselines_compare():
    """So sánh Louvain / Label Propagation / Girvan-Newman với Directed Path Homology."""
    st = _state()
    g = st.get("graph")
    if g is None:
        return _err("Chưa dựng đồ thị. Hãy chạy phân tích trước ở trang Dữ liệu/Đồ thị.")
    try:
        results = _json_safe(_baselines_compute(st))
        st["baselines_result"] = results
        return jsonify({"ok": True, "ket_qua": results})
    except Exception as e:
        traceback.print_exc()
        return _err(f"Lỗi khi so sánh phương pháp đối chứng: {_de_hieu(e)}", 500)


@app.route("/api/baselines_last")
def api_baselines_last():
    """Trả kết quả so sánh thuật toán gần nhất của phiên, để mở lại trang không phải chạy lại."""
    st = _state()
    result = st.get("baselines_result")
    if result is not None and "thuat_toan" not in result:
        result = None
    return jsonify(_json_safe({"ok": True, "ket_qua": result}))


METHOD_COMPARE_STEPS = (["Chuẩn bị độ nghiêng nội dung"]
                        + [f"{ma} · {ecm.THONG_TIN[ma]['ten']}" for ma in ("CON", "MPR", "CIN", "RWC", "INF")]
                        + ["M2 · kết quả EchoScope", "So khớp với EchoScope", "Lưu kết quả"])
METHOD_BENCH_STEPS = ["Sinh kịch bản", "Chạy các phương pháp", "Tổng hợp chỉ số", "Lưu"]


def _bench_thresholds(st: dict, che_do_nguong: str) -> tuple[dict, str | None]:
    """Ngưỡng cho dataset hiện tại: theo bài báo, hoặc ngưỡng đã hiệu chỉnh ở lần đo gần nhất (hieu_chinh)."""
    if che_do_nguong != "hieu_chinh":
        return {}, None
    params = eparams.get_params()
    for che_do in ("day_du", "nhanh"):
        r = mbench.load(params, che_do, "hieu_chinh")
        if r and r.get("nguong_chon"):
            return r["nguong_chon"], f"ngưỡng hiệu chỉnh từ lần đo {r.get('thoi_diem')} ({che_do})"
    return {}, "chưa đo “Hiệu chỉnh công bằng” trên dữ liệu có đáp án — đang dùng ngưỡng theo bài báo"


def _method_compare_worker(job: dict, st: dict, che_do_nguong: str, chon: list) -> dict:
    params = st.get("params_dung") or eparams.get_params()
    _job_step(job, 0)
    ctx = ecm._ctx(st, params)
    nguong, ghi_chu = _bench_thresholds(st, che_do_nguong)
    _job_detail(job, f"Độ nghiêng theo {'nhãn tin' if ctx['lean']['che_do'] == 'label' else 'phe'}: "
                     f"{len(ctx['x']):,} người có độ nghiêng".replace(",", ".") if ctx["lean"]["che_do"] else
                "Bộ dữ liệu không có nhãn tin/phe")
    results = {}
    for i, ma in enumerate(("CON", "MPR", "CIN", "RWC", "INF")):
        _job_step(job, i + 1)
        if ma not in chon:
            results[ma] = ecm._not_applicable(ma, "Không chọn chạy lần này")
            continue
        results[ma] = ecm.run_method(ma, st, params, nguong=nguong.get(ma), ctx=ctx,
                                     on_detail=lambda t: _job_detail(job, t))
    _job_step(job, 6)
    results["M2"] = ecm.run_method("M2", st, params, ctx=ctx)
    _job_step(job, 7)
    summ = ecm.summarize(results, ctx, st.get("classification") or {}, st.get("community_topics"),
                         code=lambda n: _display_code(st, n))
    _job_step(job, 8)
    for r in results.values():
        b = r.pop("_built", None)
        if b and "xn" in b:
            r["_built"] = {"xn": b["xn"]}
    if job["cancel"] or st.get("classification") is None:
        raise JobCancelled()
    st["method_compare_raw"] = results
    out = {**summ, "che_do_nguong": che_do_nguong, "ghi_chu_nguong": ghi_chu,
           "phuong_phap": {ma: {"ma": ma, **{k: v for k, v in ecm.THONG_TIN[ma].items()},
                                "phong_theo": results[ma].get("phong_theo"), "ap_dung": results[ma]["ap_dung"],
                                "ly_do": results[ma].get("ly_do_khong_ap_dung"),
                                "nguong_dung": results[ma].get("nguong_dung")} for ma in ecm.MA},
           "meta": {"so_dinh": st["graph"].number_of_nodes(), "so_canh": st["graph"].number_of_edges(),
                    "thoi_diem": time.strftime("%H:%M %d/%m/%Y"), "params_hash": eparams.params_hash(params)}}
    st["method_compare"] = _json_safe(out)
    _persist_state_now(job["sid"])
    return {"ket_qua": st["method_compare"]}


@app.route("/api/method_compare_start", methods=["POST"])
def api_method_compare_start():
    st = _state()
    if st.get("graph") is None or st.get("classification") is None or st.get("df_annot") is None:
        return _err("Chưa có kết quả phát hiện buồng. Hãy chạy phân tích trước ở trang Sơ đồ mạng.")
    payload = request.get_json(force=True) or {}
    che_do_nguong = "hieu_chinh" if payload.get("che_do_nguong") == "hieu_chinh" else "bai_bao"
    chon = [m for m in (payload.get("phuong_phap") or ecm.MA) if m in ecm.MA]
    df0 = st.get("social_df")
    bad = _ram_guard(len(df0) if df0 is not None else 0, 4.7, "so sánh phương pháp", bool(payload.get("bo_qua_kiem_tra_ram")))
    if bad:
        return bad
    job, existed = _start_job("method_compare", METHOD_COMPARE_STEPS, _method_compare_worker, st, che_do_nguong, chon)
    return jsonify({"ok": True, "job_id": job["id"], "da_dang_chay": existed})


@app.route("/api/method_compare_last")
def api_method_compare_last():
    return jsonify(_json_safe({"ok": True, "ket_qua": _state().get("method_compare")}))


@app.route("/api/method_compare_user")
def api_method_compare_user():
    st = _state()
    raw = st.get("method_compare_raw")
    if not raw:
        return _err("Chưa chạy so sánh phương pháp trên bộ dữ liệu hiện tại.")
    node = _resolve_node(st, (request.args.get("node") or "").strip())
    if node is None:
        return _err("Không tìm thấy người dùng này trong kết quả hiện tại.", 404)
    params = st.get("params_dung") or eparams.get_params()
    ctx = ecm._ctx(st, params)
    return jsonify(_json_safe({"ok": True, "hien_thi": _display_code(st, node), "x": ctx["x"].get(node),
                               "phuong_phap": ecm.user_reasons(node, raw, ctx, st)}))


def _method_bench_worker(job: dict, che_do: str, che_do_nguong: str, params: dict) -> dict:
    _job_step(job, 0)
    _job_step(job, 1)
    res = mbench.run(che_do, che_do_nguong, params=params,
                     on_progress=lambda t, f=None: _job_detail(job, t, f), save=False)
    _job_step(job, 2)
    _job_step(job, 3)
    os.makedirs(mbench.OUT_DIR, exist_ok=True)
    with open(mbench.cache_path(params, che_do, che_do_nguong), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    return {"ket_qua": res}


@app.route("/api/method_bench_start", methods=["POST"])
def api_method_bench_start():
    payload = request.get_json(force=True) or {}
    che_do = "day_du" if payload.get("che_do") == "day_du" else "nhanh"
    che_do_nguong = "hieu_chinh" if payload.get("che_do_nguong") == "hieu_chinh" else "bai_bao"
    params = eparams.get_params()
    if not payload.get("chay_lai"):
        cached = mbench.load(params, che_do, che_do_nguong)
        if cached and not mbench.can_do_lai(cached):
            return jsonify(_json_safe({"ok": True, "job_id": None, "dung_lai": True, "ket_qua": cached}))
    job, existed = _start_job("method_bench", METHOD_BENCH_STEPS, _method_bench_worker, che_do, che_do_nguong, params)
    return jsonify({"ok": True, "job_id": job["id"], "da_dang_chay": existed})


@app.route("/api/method_bench_last")
def api_method_bench_last():
    che_do, ng = request.args.get("che_do"), request.args.get("che_do_nguong")
    r = mbench.load(eparams.get_params(), che_do, ng) if che_do and ng else mbench.latest()
    return jsonify(_json_safe({"ok": True, "ket_qua": r}))


@app.route("/api/reset_data", methods=["POST"])
def api_reset_data():
    st = _state()
    tep_goc = _file_ctx(st)
    payload = request.get_json(force=True) or {}
    dataset_type = "social"
    key = "social_df"
    st.pop(key, None)
    st.pop(f"{key}_auto_cols", None)
    st.pop(f"{key}_filename", None)
    st.pop("social_df_stored", None)
    st.pop("ma_bo", None)
    st.pop("social_df_confirmed", None)
    st.pop("social_df_da_loc", None)
    st.pop("ai_result_session", None)
    st.pop("ai_config_session", None)
    for k in ["graph", "partition", "community_metrics", "thresholds",
              "classification", "homology_global", "louvain_result", "layout", "graph_stats", "pipeline_summary",
              "account_table", *USER_CENTRIC_KEYS]:
        st.pop(k, None)
    _log("reset_data", {}, tep=tep_goc)
    return jsonify({"ok": True})


@app.route("/api/reduce_dataset/info")
def api_reduce_dataset_info():
    st = _state()
    df = st.get("social_df")
    if df is None:
        return jsonify({"ok": True, "co_du_lieu": False})
    n = int(len(df))
    c = st.get("_reduce_info_cache")
    if not (c and c[0] is df):
        c = (df, _social_summary(st)["so_nguoi_dung"], dred.phuong_phap_kha_dung(df))
        st["_reduce_info_cache"] = c
    return jsonify(_json_safe({
        "ok": True, "co_du_lieu": True, "so_dong": n, "ten_file": st.get("social_df_filename"),
        "so_nguoi_dung": c[1],
        "nguong": dred.NGUONG_CANH_BAO, "mac_dinh": min(dred.MAC_DINH_SO_DONG, max(dred.SO_DONG_TOI_THIEU, n // 2)),
        "toi_thieu": dred.SO_DONG_TOI_THIEU, "can_rut_gon": n > dred.NGUONG_CANH_BAO,
        "uoc_tinh": {**dred.uoc_tinh(n), **precheck.uoc_tinh(_dac_trung(st, df))}, "phuong_phap": c[2],
        "tu_rut_gon": st.get("social_df_rut_gon")}))


@app.route("/api/reduce_dataset", methods=["POST"])
def api_reduce_dataset():
    """Rút gọn dataset đang nạp thành 1 FILE mới (file gốc giữ nguyên) rồi nạp file mới vào phiên."""
    st = _state()
    df = st.get("social_df")
    if df is None:
        return _err("Chưa có dữ liệu để rút gọn.")
    payload = request.get_json(force=True) or {}
    try:
        so_dong = int(payload.get("so_dong") or dred.MAC_DINH_SO_DONG)
    except (TypeError, ValueError):
        return _err("Số dòng phải là số nguyên.")
    pp = str(payload.get("phuong_phap") or "")
    try:
        out, info = dred.rut_gon(df, pp, so_dong)
    except ValueError as e:
        return _err(_de_hieu(e))
    try:
        out = dl.load_dataframe(out, "social")
    except dl.DataValidationError as e:
        return _err(f"Bộ dữ liệu sau rút gọn không hợp lệ: {_de_hieu(e)}")
    ten_cu = st.get("social_df_filename") or "dataset"
    goc = re.sub(r"\.(csv|tsv|txt|json|jsonl|xlsx?|parquet)$", "", ten_cu, flags=re.I)
    goc = re.sub(r"[\s\-–—]*\d[\d.,]*\s*(dòng|rows?)\s*$", "", goc, flags=re.I).strip() or goc
    ten_moi = f"{goc} — rút gọn {dred._so(info['so_dong_sau'])} dòng"
    stored = f"{uuid.uuid4().hex}.csv"
    out.to_csv(os.path.join(UPLOAD_DIR, stored), index=False)
    freg.register(stored, ten_moi, "social", "rut_gon_dataset")
    freg.set_last_active(stored, "social")
    st["social_df"] = out
    st["social_df_auto_cols"] = list(st.get("social_df_auto_cols") or [])
    st["social_df_filename"] = ten_moi
    _mark_dataset_loaded(st, stored)
    st["social_df_rut_gon"] = {**info, "tu_file": ten_cu}
    for k in ("ai_result_session", "ai_config_session"):
        st.pop(k, None)
    _log("rut_gon_dataset", {"ten_goc": ten_cu, "nguon": info["ten_phuong_phap"],
                             "so_dong": info["so_dong_sau"], "tom_tat": info["mo_ta"]},
         tep={"stored_filename": stored, "ten_goc": ten_moi})
    return jsonify(_json_safe({"ok": True, "stored_filename": stored, "ten_file": ten_moi, "thong_tin": info,
                               "summary": dl.dataframe_summary(out, "social")}))


MUC_DO_TIEU_DE = {
    "trong_buong": "Trong buồng âm vang",
    "nguy_co": "Có nguy cơ",
    "khong": "Không thuộc buồng âm vang",
    "qua_nho": "Chưa đủ dữ liệu để đánh giá",
}
NHAN_TO_MUC_DO = {"loi": "trong_buong", "ria": "nguy_co", "bong_bong": "nguy_co", "canh_buong": "nguy_co",
                  "ngoai": "khong", "thieu_du_lieu": "qua_nho"}


def _account_table(st: dict):
    """1 dòng / người dùng; cache ở st["account_table"], bị xoá mỗi khi pipeline chạy lại."""
    import pandas as pd
    cached = st.get("account_table")
    if cached is not None:
        return cached
    g, partition, classification = st["graph"], st["partition"], st["classification"]
    sizes: dict = {}
    for c in partition.values():
        sizes[c] = sizes.get(c, 0) + 1
    echo = {c for c, v in classification.items() if v.get("la_echo_chamber")}
    code_map = _code_map(st)
    rows = []
    for n in g.nodes():
        cid = partition.get(n, -1)
        comm = classification.get(cid)
        nbrs = (set(g.predecessors(n)) | set(g.successors(n))) - {n}
        n_echo = sum(1 for v in nbrs if partition.get(v) in echo)
        tl = n_echo / len(nbrs) if nbrs else 0.0
        so_dk = comm.get("so_dieu_kien_dat") if comm else None
        la_echo = bool(comm and comm.get("la_echo_chamber"))
        if la_echo:
            muc = "trong_buong"
        elif so_dk == 4 or tl >= 0.5:
            muc = "nguy_co"
        elif sizes.get(cid, 0) < 3:
            muc = "qua_nho"
        else:
            muc = "khong"
        attrs = g.nodes[n]
        rows.append({
            "node": n, "ma_hoa": code_map.get(n, str(n)), "community_id": cid, "kich_thuoc_cd": sizes.get(cid, 0),
            "la_echo_chamber": la_echo, "so_dieu_kien_dat": so_dk,
            "in_degree": g.in_degree(n), "out_degree": g.out_degree(n),
            "n_interactions": attrs.get("n_interactions", 0), "fake_exposure_ratio": attrs.get("fake_exposure_ratio", 0.0),
            "so_hang_xom": len(nbrs), "so_hang_xom_trong_buong": n_echo,
            "ty_le_lang_gieng_trong_buong": round(tl, 4), "stance": attrs.get("stance"),
            "muc_do": muc,
        })
    table = pd.DataFrame(rows)
    udf = st.get("user_echo")
    if udf is not None and len(table):
        nhan = dict(zip(udf["node"], udf["nhan"]))
        diem = dict(zip(udf["node"], udf["diem_ca_nhan"]))
        table["nhan"] = table["node"].map(nhan)
        table["diem_ca_nhan"] = [None if (v is None or v != v) else float(v) for v in table["node"].map(diem)]
        table["muc_do"] = [NHAN_TO_MUC_DO.get(x, m) for x, m in zip(table["nhan"], table["muc_do"])]
    else:
        table["nhan"] = None
        table["diem_ca_nhan"] = None
    st["account_table"] = table
    return table


@app.route("/api/account_users")
def api_account_users():
    st = _state()
    if st.get("classification") is None or st.get("partition") is None or st.get("graph") is None:
        return jsonify({"loi": "Chưa chạy phân tích phát hiện buồng âm vang.", "can_chay_pipeline": True}), 409
    t = _account_table(st)
    q = (request.args.get("q") or "").strip().lower()
    if q:
        t = t[t["node"].astype(str).str.lower().str.contains(q, regex=False)
              | t["ma_hoa"].str.lower().str.contains(q, regex=False)]
    cid_raw = request.args.get("community_id")
    if cid_raw not in (None, ""):
        t = t[t["community_id"].astype(str) == str(cid_raw)]
    counts = t["muc_do"].value_counts().to_dict()
    dem = {"tat_ca": int(len(t)), **{k: int(counts.get(k, 0)) for k in ("trong_buong", "nguy_co", "khong", "qua_nho")}}
    nh = t["nhan"].value_counts().to_dict()
    if nh:
        loi, ria = int(nh.get("loi", 0)), int(nh.get("ria", 0))
        dem.update(trong_buong=loi + ria, loi=loi, ria=ria, nguy_co=int(nh.get("bong_bong", 0) + nh.get("canh_buong", 0)))
    dem["trong_buong_thieu"] = int(((t["la_echo_chamber"]) & (t["nhan"] == "thieu_du_lieu")).sum()) if nh else 0
    muc = request.args.get("muc_do") or "tat_ca"
    if muc != "tat_ca":
        chon_nhan = {"trong_buong": ("loi", "ria"), "nguy_co": ("bong_bong", "canh_buong"), "loi": ("loi",), "ria": ("ria",)}.get(muc)
        t = t[t["nhan"].isin(chon_nhan)] if (nh and chon_nhan) else t[t["muc_do"] == muc]
    nhan_q = request.args.get("nhan")
    if nhan_q:
        t = t[t["nhan"] == nhan_q]
    has_diem = t["diem_ca_nhan"].notna().any() if len(t) else False
    sap_xep = request.args.get("sap_xep") or ("diem" if has_diem else "fake")
    if sap_xep == "ma":
        t = t.assign(_k=t["ma_hoa"].str.extract(r"(\d+)$", expand=False).fillna("0").astype(int)).sort_values("_k")
    else:
        col = {"fake": "fake_exposure_ratio", "tuong_tac": "n_interactions",
               "diem": "diem_ca_nhan"}.get(sap_xep)
        if sap_xep == "bac":
            t = t.assign(_k=t["in_degree"] + t["out_degree"]).sort_values("_k", ascending=False)
        elif col:
            t = t.sort_values([col, "fake_exposure_ratio"], ascending=False, na_position="last")
    size = max(1, min(200, _arg_int("kich_thuoc", 50)))
    total = len(t)
    pages = max(1, -(-total // size))
    page = max(1, min(pages, _arg_int("trang", 1)))
    an_danh = request.args.get("an_danh", "1") != "0"
    chunk = t.iloc[(page - 1) * size: page * size]
    users = [{
        "node": str(r.node), "hien_thi": r.ma_hoa if an_danh else str(r.node), "community_id": r.community_id,
        "muc_do": r.muc_do, "so_dieu_kien_dat": r.so_dieu_kien_dat, "fake_exposure_ratio": r.fake_exposure_ratio,
        "in_degree": r.in_degree, "out_degree": r.out_degree,
        "ty_le_lang_gieng_trong_buong": r.ty_le_lang_gieng_trong_buong,
        "nhan": r.nhan, "diem_ca_nhan": None if r.diem_ca_nhan is None or r.diem_ca_nhan != r.diem_ca_nhan else r.diem_ca_nhan,
    } for r in chunk.itertuples(index=False)]
    return jsonify(_json_safe({"ok": True, "tong": total, "trang": page, "tong_so_trang": pages, "dem": dem,
                               "sap_xep": sap_xep, "nguoi_dung": users}))


def _fmt_num(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.3f}".rstrip("0").rstrip(".") if v else "0"
    return str(v)


def _account_reasons(row: dict, comm: dict | None, conds: list) -> list[str]:
    cid, muc = row["community_id"], row["muc_do"]
    out = []
    if muc == "qua_nho":
        out.append(f"Cộng đồng chỉ có {row['kich_thuoc_cd']} người, chưa đủ để đánh giá 5 điều kiện.")
    elif comm is not None:
        so = comm.get("so_dieu_kien_dat")
        if comm.get("la_echo_chamber"):
            out.append(f"Cộng đồng #{cid} đạt 5/5 điều kiện → được xác định là buồng âm vang.")
        else:
            out.append(f"Cộng đồng #{cid} đạt {so}/5 điều kiện (cần đủ 5/5 để là buồng âm vang).")
        for c in conds:
            if c["ten"] == "Liên kết ra ngoài" and c["dat"]:
                out.append(f"Liên kết ra ngoài {_fmt_num(c['gia_tri'])} < ngưỡng {_fmt_num(c['nguong'])}: nhóm gần như khép kín.")
            elif c["ten"] == "Betti₁" and c["dat"]:
                out.append(f"Betti₁ = {c['gia_tri']}: có {c['gia_tri']} vòng lan truyền khép kín không bị lấp.")
        for c in conds:
            if not c["dat"]:
                out.append(f"Trượt điều kiện {c['ten']}: {_fmt_num(c['gia_tri'])} (cần {c['so_sanh']} {_fmt_num(c['nguong'])}).")
    if row["so_hang_xom"] and (muc == "nguy_co" or row["so_hang_xom_trong_buong"]):
        out.append(f"{row['so_hang_xom_trong_buong']}/{row['so_hang_xom']} người tài khoản này tương tác nằm trong buồng âm vang.")
    return out


def _account_extra(st: dict, node) -> dict:
    """Các trường bổ sung cho /api/analyze_account, dùng ở ô chọn tài khoản."""
    g, partition, classification = st["graph"], st["partition"], st["classification"]
    t = _account_table(st)
    row = t[t["node"] == node].iloc[0].to_dict()
    cid = row["community_id"]
    comm = classification.get(cid)
    conds = ed.condition_rows(comm, st.get("thresholds"))
    code_map = _code_map(st)
    echo = {c for c, v in classification.items() if v.get("la_echo_chamber")}

    succ, pred = set(g.successors(node)) - {node}, set(g.predecessors(node)) - {node}
    nbrs = sorted(succ | pred, key=lambda v: (partition.get(v) != cid, -(g.in_degree(v) + g.out_degree(v))))
    hang_xom = [{
        "node": str(v), "hien_thi": code_map.get(v, str(v)),
        "huong": "hai_chieu" if (v in succ and v in pred) else ("ra" if v in succ else "vao"),
        "community_id": partition.get(v), "la_echo_chamber": partition.get(v) in echo,
        "fake_exposure_ratio": g.nodes[v].get("fake_exposure_ratio", 0.0),
    } for v in nbrs[:15]]

    su_kien = []
    df = st.get("social_df")
    if df is not None:
        sub = df[(df["source"] == node) | (df["target"] == node)]
        if len(sub):
            agg = sub.groupby("event_id").agg(so_tuong_tac=("label", "size"),
                                              ty_le_fake=("label", lambda s: float((s == "fake").mean())))
            if "chu_de" in sub.columns:
                agg["chu_de"] = sub.groupby("event_id")["chu_de"].first()
            agg = agg.sort_values("so_tuong_tac", ascending=False).head(10)
            su_kien = [{"event_id": str(ev), "so_tuong_tac": int(r["so_tuong_tac"]),
                        "ty_le_fake": round(float(r["ty_le_fake"]), 3), "chu_de": r.get("chu_de")}
                       for ev, r in agg.iterrows()]

    ego_nodes = [node] + nbrs[:59]
    idx = {n: i for i, n in enumerate(ego_nodes)}
    ego_edges = [[idx[u], idx[v]] for u in ego_nodes for v in g.successors(u) if v in idx and u != v]
    ego = {"nodes": [{"id": str(n), "hien_thi": code_map.get(n, str(n)), "g": partition.get(n),
                      "echo": partition.get(n) in echo, "center": n == node} for n in ego_nodes],
           "edges": ego_edges}

    ly_do = _account_reasons(row, comm, conds)
    if comm and comm.get("trang_thai_cong_dong") == "dau_hieu":
        thieu = [g["ten"] for g in comm.get("kiem_tra_dieu_kien") or [] if g["ap_dung"] and g["dat"] is False]
        ly_do = ly_do + [f"Thuộc cộng đồng #{cid} — có dấu hiệu buồng âm vang (thiếu: {', '.join(thieu)}). Chưa phải buồng."]
    return {
        "ket_luan": {"muc_do": row["muc_do"], "tieu_de": MUC_DO_TIEU_DE[row["muc_do"]],
                     "ly_do": ly_do},
        "dieu_kien": conds,
        "kiem_tra_dieu_kien": (comm or {}).get("kiem_tra_dieu_kien"),
        "trang_thai_cong_dong": (comm or {}).get("trang_thai_cong_dong"),
        "ghi_chu_trang_thai": (comm or {}).get("ghi_chu_trang_thai"),
        "hang_xom": hang_xom,
        "tom_tat_hang_xom": {"tong": row["so_hang_xom"], "trong_buong": row["so_hang_xom_trong_buong"],
                             "cung_cong_dong": sum(1 for v in succ | pred if partition.get(v) == cid)},
        "su_kien": su_kien,
        "cong_dong": {"community_id": cid, "kich_thuoc": row["kich_thuoc_cd"], "la_echo_chamber": row["la_echo_chamber"],
                      "betti_1": comm.get("betti_1") if comm else None, "tieu_chi_5": comm.get("tieu_chi_5") if comm else None},
        "ego": ego,
        "hien_thi": row["ma_hoa"],
    }


@app.route("/api/analyze_account")
def api_analyze_account():
    """Phân tích một tài khoản: người này có đang ở trong buồng âm vang hay không và dựa trên chỉ số nào.
    Tài khoản phải có trong cột source hoặc target của dữ liệu đang nạp.
    """
    st = _state()
    handle = (request.args.get("handle") or "").strip()
    if not handle:
        return _err("Vui lòng nhập tên tài khoản (username).")
    partition, classification, g = st.get("partition"), st.get("classification"), st.get("graph")
    if partition is None or classification is None:
        return _err("Chưa chạy phân tích phát hiện buồng âm vang.")
    resolved = _resolve_node(st, handle)
    if resolved is None:
        ten = " ".join(handle.split())
        ten = ten if len(ten) <= 40 else ten[:40] + "…"
        return _err(f"Không tìm thấy tài khoản '{ten}' trong dữ liệu hiện tại của hệ thống.", 404)
    handle = resolved

    info = ed.find_echo_chamber_of_user(classification, partition, handle)
    social_df = st.get("social_df")
    code_map = ucodec.build_code_map(social_df, "social") if social_df is not None else {}
    node_stats = {
        "in_degree": g.in_degree(handle), "out_degree": g.out_degree(handle),
        "fake_exposure_ratio": g.nodes[handle].get("fake_exposure_ratio", 0.0),
        "n_interactions": g.nodes[handle].get("n_interactions", 0),
        "ma_hoa": code_map.get(handle, "—"),
    }

    extra = _account_extra(st, handle)
    rec = _user_record(st, handle)
    if rec is not None and st.get("df_annot") is not None:
        b = _user_bundle(st, handle)
        origin, _ho_so = _chamber_origin(st)
        pl = (origin.get(partition.get(handle) if (partition := st.get("partition")) else None) or {}).get("phan_loai")
        if pl in ("nho_va", "tong_hop"):
            note = " (buồng trong bộ dữ liệu mô phỏng, " + ("nhờ vá" if pl == "nho_va" else "tổng hợp") + ")"
            cau = b["tom_tat"]["cau"]
            b = {**b, "tom_tat": {**b["tom_tat"], "cau": ([*cau[:-1], cau[-1] + note] if isinstance(cau, list) and cau
                                                           else (cau or "") + note)}}
        ly_do_nd = b["tom_tat"]["cau"]
        ly_do_nd = list(ly_do_nd) if isinstance(ly_do_nd, (list, tuple)) else ([ly_do_nd] if ly_do_nd else [])
        sig_note = next((x for x in extra["ket_luan"]["ly_do"] if "có dấu hiệu buồng âm vang" in x), None)
        if sig_note:
            ly_do_nd = [*ly_do_nd, sig_note]
        extra["ket_luan"] = {"muc_do": rec.get("muc_nguy_co"), "tieu_de": b["tom_tat"]["tieu_de"],
                             "ly_do": ly_do_nd, "nhan": rec.get("nhan"),
                             "ten_nhan": uecho.TEN_NHAN.get(rec.get("nhan")),
                             "muc_do_bang": extra["ket_luan"]["muc_do"],
                             "ly_do_nhom": extra["ket_luan"]["ly_do"]}
        extra.update(nhan=rec.get("nhan"), muc_nguy_co_ca_nhan=rec.get("muc_nguy_co"),
                     chi_so_ca_nhan=_user_chi_so(st, rec), ho_so=b["ho_so"], luong_thong_tin=b["luong"],
                     tom_tat=b["tom_tat"], muc_chinh_xac=rec.get("muc_chinh_xac"))
    return jsonify(_json_safe({
        "ok": True, "handle": handle, "node_stats": node_stats,
        "echo_chamber_info": info,
        **extra,
    }))



@app.route("/api/data_preview")
def api_data_preview():
    """
    Trả về bảng dữ liệu hiện tại (đã xử lý/chuẩn hoá) để hiển thị chi tiết:
    thông tin từng cột, vài trang dữ liệu (đã mã hoá ID người dùng thành
    U0001... nếu anonymize=1), và danh sách cột nào là tự sinh (nếu có, từ
    bước Điều chỉnh cột dữ liệu lúc tải tệp lên).
    """
    st = _state()
    dataset_type = "social"
    page = max(1, _arg_int("page", 1))
    page_size = min(200, max(5, _arg_int("page_size", 25)))
    anonymize = request.args.get("anonymize", "1") != "0"

    key = "social_df"
    df = st.get(key)
    if df is None:
        return _err("Chưa có dữ liệu. Hãy tải tệp lên hoặc sinh dữ liệu mẫu trước.")

    total_rows = len(df)
    start = (page - 1) * page_size
    end = start + page_size
    page_df = df.iloc[start:end]
    if anonymize:
        code_map = ucodec.build_code_map(df, dataset_type)
        page_df = ucodec.apply_code_map_to_dataframe(page_df, dataset_type, code_map)

    auto_cols = set(st.get(f"{key}_auto_cols", []))
    cache = st.get("_col_info_cache")
    if cache and cache[0] is df:
        base_info = cache[1]
    else:
        base_info = [{"ten_cot": col, "kieu_du_lieu": str(df[col].dtype),
                      "so_gia_tri_thieu": int(df[col].isna().sum()),
                      "so_gia_tri_duy_nhat": int(df[col].nunique())} for col in df.columns]
        st["_col_info_cache"] = (df, base_info)
    columns_info = [{**c, "la_tu_sinh": c["ten_cot"] in auto_cols} for c in base_info]

    return jsonify({
        "ok": True,
        "dataset_type": dataset_type,
        "tong_so_dong": total_rows,
        "trang": page,
        "kich_thuoc_trang": page_size,
        "tong_so_trang": max(1, (total_rows + page_size - 1) // page_size),
        "cot": columns_info,
        "cot_tu_sinh": sorted(auto_cols),
        "du_lieu": json.loads(page_df.to_json(orient="records", force_ascii=False)),
    })


@app.route("/api/user_code_map")
def api_user_code_map():
    """Bảng mã hoá đầy đủ: mã U0001... <-> ID thật, kèm bậc vào/ra nếu đã dựng đồ thị."""
    st = _state()
    dataset_type = "social"
    key = "social_df"
    df = st.get(key)
    if df is None:
        return _err("Chưa có dữ liệu.")

    code_map = ucodec.build_code_map(df, dataset_type)
    rows = ucodec.code_map_table(code_map)
    q = (request.args.get("q") or "").strip().lower()
    if q:
        rows = [r for r in rows if q in str(r["ma"]).lower() or q in str(r["id_that"]).lower()]
    tong = len(rows)
    size = max(10, min(500, _arg_int("kich_thuoc", 100)))
    pages = max(1, -(-tong // size))
    page = max(1, min(pages, _arg_int("trang", 1)))
    rows = rows[(page - 1) * size: page * size]

    g = st.get("graph") if dataset_type == "social" else None
    partition = st.get("partition") if dataset_type == "social" else None
    for r in rows:
        if g is not None and r["id_that"] in g.nodes:
            r["bac_vao"] = g.in_degree(r["id_that"])
            r["bac_ra"] = g.out_degree(r["id_that"])
            r["fake_exposure_ratio"] = g.nodes[r["id_that"]].get("fake_exposure_ratio", 0.0)
        if partition is not None:
            r["cong_dong"] = partition.get(r["id_that"])

    return jsonify(_json_safe({"ok": True, "dataset_type": dataset_type, "so_luong": tong, "trang": page,
                               "tong_so_trang": pages, "bang_ma_hoa": rows}))


SIM_REFS_PATH = os.path.join(_PROJECT_DIR, "data", "sim_references.json")


def _load_sim_refs() -> dict:
    try:
        with open(SIM_REFS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def _save_sim_refs(stored: str, refs: dict) -> None:
    data = _load_sim_refs()
    data[stored] = refs
    os.makedirs(os.path.dirname(SIM_REFS_PATH), exist_ok=True)
    with open(SIM_REFS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


@app.route("/mo-phong-dataset")
def page_sim_dataset():
    return render_template("sim_dataset.html")


@app.route("/api/sim_dataset/sources")
def api_sim_sources():
    from core import dataset_simulator as dsim
    root = (request.args.get("root") if la_may_nay() else None) or aps.dataset_root()
    st = _state()
    from core import sim_manifest as sman
    uploaded = dsim.uploaded_catalog(freg.load_registry(), UPLOAD_DIR)[:200]
    for u in uploaded:
        m = sman.load(u["stored_filename"]) if u.get("la_ban_mo_phong") else None
        u["co_ho_so"] = m is not None
        u["tom_tat_buong"] = sman.chamber_counts(m)
    return jsonify({"ok": True, "root": root, "root_ton_tai": os.path.isdir(root),
                    "sources": dsim.source_catalog(root), "external": dsim.EXTERNAL_REFERENCES,
                    "uploaded": uploaded, "last": st.get("sim_references"),
                    "tham_so_va": {k: eparams.get_params()[k] for k in ("muc_tieu_buong", "che_do_va", "ty_le_va_toi_da")}})


SIM_COPY_KEYS = ("graph", "partition", "community_metrics", "thresholds", "classification", "homology_global",
                 "louvain_result", "layout", "huong_canh", "df_chuan", "df_annot", "user_echo", "user_thresholds",
                 "params_dung", "topic_meta", "community_topics", "chamber_profiles", "signal_profiles", "graph_stats",
                 "pipeline_summary",
                 "topic_cache")


def _sim_worker(job: dict, st: dict, root: str, chosen: list, seed: int, sim_over: dict | None = None) -> dict:
    """Tạo dữ liệu mô phỏng theo 5 bước: gộp, chẩn đoán, vá theo bậc, kiểm chứng cuối, lưu hồ sơ."""
    from core import dataset_simulator as dsim, sim_builder as sbuild, sim_manifest as sman
    sim_over = sim_over or {}
    params = eparams.load_params(sim_over)["params"]
    parts, loi, extra_meta = [], [], {}
    _job_step(job, 0)
    for src in chosen:
        try:
            if src["key"] == "uploaded":
                path = os.path.join(UPLOAD_DIR, src["stored_filename"])
                _job_detail(job, ("Tệp lớn, đang đọc… " if os.path.getsize(path) > 200 * 1024 * 1024 else "Đọc ")
                            + src["ten_goc"][:50])
                d = dsim.load_uploaded(path, dsim.uploaded_key(src["stored_filename"]), src["ten_goc"],
                                       int(src["budget"]), src.get("opts") or {}, seed)
                extra_meta["Tải lên — " + src["ten_goc"]] = dsim.uploaded_meta(
                    src["ten_goc"], src.get("nguon_nhan") or "", src.get("them_luc"))
            else:
                _job_detail(job, "Đọc " + src["key"])
                d = dsim.LOADERS[src["key"]](root, int(src["budget"]), src.get("opts") or {}, seed)
            if len(d):
                parts.append(d)
        except Exception as e:
            traceback.print_exc()
            loi.append(f"{src.get('ten_goc') or src['key']}: {_de_hieu(e)}")
    if not parts:
        raise ValueError("Không đọc được nguồn nào. " + "; ".join(loi))
    df, da_bo_trung = sbuild.merge(parts)

    stored = f"{uuid.uuid4().hex}.csv"
    save_path = os.path.join(UPLOAD_DIR, stored)
    st_tmp = {"topic_cache": dict(st.get("topic_cache") or {})}

    def final_fn(d):
        _run_pipeline_core(st_tmp, d, int(params["phan_vi"]), params=sim_over, seed=seed,
                           on_detail=lambda text, frac=None: _job_detail(job, text, frac))
        return st_tmp

    res = sbuild.run_build(df, params, seed, root, save_path, final_fn,
                           on_step=lambda i: _job_step(job, i), on_detail=lambda t: _job_detail(job, t),
                           chosen=[{**c, "nguon_key": c["key"]} for c in chosen])
    df = res["df"]
    rows = dsim.summarize(df[df["loai_dong"].fillna("goc") != "va"], {**dsim.source_meta_by_label(), **extra_meta})
    names = {r["dataset"].split(" — ")[0] for r in rows if r.get("loai") != "tai_len"}
    names |= {"Tải lên " + c["ten_goc"][:30] for c in chosen if c["key"] == "uploaded"}
    ten = "Mô phỏng đa nguồn — " + ", ".join(sorted(names))
    manifest = {**res["manifest"], "stored_filename": stored, "ten_goc": ten[:180] + ".csv", "so_dong": int(len(df)),
                "params_hash": (st_tmp.get("pipeline_summary") or {}).get("params_hash")}
    sman.save(stored, manifest, res["extra"])
    freg.register(stored, ten[:180] + ".csv", "social", "mo_phong_dataset")
    freg.set_last_active(stored, "social")
    refs = {"tao_luc": datetime.now().isoformat(timespec="seconds"), "thu_muc_goc": root, "seed": seed,
            "stored_filename": stored,
            "cau_hinh": chosen, "bang": rows, "loi": loi, "da_bo_trung": da_bo_trung,
            "tong": {"so_dong": int(len(df)), "so_nguoi_dung": int(len(set(df["source"]) | set(df["target"]))),
                     "so_nguon": len(parts)}}
    _save_sim_refs(stored, refs)
    st["social_df"] = df
    st["social_df_auto_cols"] = []
    st["social_df_filename"] = ten
    _mark_dataset_loaded(st, stored)
    st["sim_references"] = refs
    for k in ("account_table", *USER_CENTRIC_KEYS):
        st.pop(k, None)
    for k in SIM_COPY_KEYS:
        if k in st_tmp:
            st[k] = st_tmp[k]
    try:
        _log("mo_phong_dataset", {"so_dong": len(df), "nguon": [c["key"] for c in chosen],
                                  "so_buong": manifest["ket_qua"]["so_buong"], "tom_tat": sbuild.one_line(manifest)},
             st=st, sid=job["sid"])
    except Exception:
        traceback.print_exc()
    _persist_state_now(job["sid"])
    return {"ok": True, "references": refs, "summary": dl.dataframe_summary(df, "social"), "stored_filename": stored,
            "ho_so": {**sman.summary(manifest), "mot_dong": sbuild.one_line(manifest)}}


@app.route("/api/sim_dataset/build", methods=["POST"])
def api_sim_build():
    from core import dataset_simulator as dsim
    st = _state()
    payload = request.get_json(force=True) or {}
    if not la_may_nay():
        payload.pop("root", None)
    root = (payload.get("root") or aps.dataset_root()).strip()
    if payload.get("root"):
        aps.save({"dataset_root": root})
    chosen, bad = [], []
    names = {s["key"]: s["ten"] for s in dsim.SOURCES}
    reg = None
    sources = payload.get("sources") or []
    if len(sources) > 20:
        return _err("Chỉ chọn tối đa 20 nguồn mỗi lần.")
    for src in sources:
        key = src.get("key")
        budget = max(30, min(20000, int(src.get("budget", 800))))
        if key in dsim.LOADERS:
            chosen.append({"key": key, "budget": budget, "opts": src.get("opts") or {}})
        elif key == "uploaded":
            reg = reg if reg is not None else freg.load_registry()
            stored = os.path.basename(str(src.get("stored_filename") or ""))
            path = os.path.join(UPLOAD_DIR, stored)
            meta = reg.get(stored)
            if (not stored or meta is None or not os.path.isfile(path)
                    or os.path.dirname(os.path.abspath(path)) != os.path.abspath(UPLOAD_DIR)):
                bad.append(stored or "(trống)")
                continue
            nguon = meta.get("nguon") or ""
            chosen.append({"key": "uploaded", "stored_filename": stored, "ten_goc": meta.get("ten_goc") or stored,
                           "nguon_nhan": dsim.NGUON_NHAN.get(nguon, nguon), "them_luc": meta.get("them_luc"),
                           "budget": budget, "opts": src.get("opts") or {}})
    if bad and not chosen:
        return _err("Không tìm thấy tệp đã thêm: " + ", ".join(bad))
    if not chosen:
        return _err("Chọn ít nhất 1 nguồn dữ liệu.")
    if not os.path.isdir(root) and any(c["key"] not in ("synthetic", "uploaded", "real_posts") for c in chosen):
        return _err(f"Không tìm thấy thư mục bộ dữ liệu: {root}")
    from core import sim_builder as sbuild
    sim_over = {k: payload[k] for k in ("muc_tieu_buong", "che_do_va", "ty_le_va_toi_da") if k in payload}
    try:
        eparams.load_params(sim_over)
    except ValueError as e:
        return _err(_de_hieu(e))
    job, existed = _start_job("sim_dataset", sbuild.STEPS, _sim_worker, st, root, chosen, _num(payload.get("seed"), 42),
                              sim_over)
    return jsonify({"ok": True, "job_id": job["id"], "da_dang_chay": existed})


def _rp_report_public(rep: dict) -> dict:
    return {k: v for k, v in rep.items() if k != "nut"}


def _rp_selected(payload: dict) -> tuple[list, list]:
    from core import real_post_sim as rps
    posts = rps.load_posts()
    ids = [str(x) for x in (payload.get("post_ids") or [])]
    chosen = [p for p in posts if p["id"] in set(ids)] if ids else posts
    return chosen, [p["id"] for p in chosen]


@app.route("/api/real_posts", methods=["GET"])
def api_real_posts():
    from core import real_post_sim as rps
    dong_bo = rps.sync_from_seed()
    return jsonify({"ok": True, "dong_bo": dong_bo, "posts": rps.load_posts(), "labels": rps.LABELS,
                    "params": rps.DEFAULT_PARAMS, "limits": rps.PARAM_LIMITS})


@app.route("/api/real_posts", methods=["POST"])
def api_real_posts_save():
    from core import real_post_sim as rps
    try:
        post = rps.upsert_post(request.get_json(force=True) or {})
    except ValueError as e:
        return _err(_de_hieu(e))
    return jsonify({"ok": True, "post": post, "posts": rps.load_posts()})


@app.route("/api/real_posts/<pid>", methods=["DELETE"])
@chi_may_nay
def api_real_posts_delete(pid):
    from core import real_post_sim as rps
    if not rps.delete_post(pid):
        return _err("Không tìm thấy bài viết.", 404)
    return jsonify({"ok": True, "posts": rps.load_posts()})


@app.route("/api/real_posts/reset", methods=["POST"])
@chi_may_nay
def api_real_posts_reset():
    from core import real_post_sim as rps
    return jsonify({"ok": True, "posts": rps.reset_posts()})


@app.route("/api/real_posts/preview", methods=["POST"])
def api_real_posts_preview():
    """Chạy riêng phần mô phỏng (nhanh, không nạp vào phiên): ai tiếp xúc, ai tin, đáp án buồng."""
    from core import real_post_sim as rps
    payload = request.get_json(force=True) or {}
    posts, _ids = _rp_selected(payload)
    if not posts:
        return _err("Chọn ít nhất 1 bài viết.")
    try:
        res = rps.simulate(posts, payload.get("params") or {}, _num(payload.get("seed"), 42))
    except ValueError as e:
        return _err(_de_hieu(e))
    return jsonify({"ok": True, "report": _rp_report_public(res["report"])})


def _real_post_worker(job: dict, st: dict, chosen: list, seed: int, sim_over: dict, posts: list, params: dict):
    from core import real_post_sim as rps
    out = _sim_worker(job, st, aps.dataset_root(), chosen, seed, sim_over)
    rep = rps.simulate(posts, params, seed)["report"]
    rps.save_report(out["stored_filename"], rep)
    out["bao_cao"] = _rp_report_public(rep)
    return out


@app.route("/api/real_posts/build", methods=["POST"])
def api_real_posts_build():
    """Mô phỏng → gộp → chẩn đoán → (vá nếu chọn) → kiểm chứng cuối → hồ sơ, rồi nạp vào phiên."""
    from core import real_post_sim as rps, sim_builder as sbuild
    st = _state()
    payload = request.get_json(force=True) or {}
    posts, ids = _rp_selected(payload)
    if not posts:
        return _err("Chọn ít nhất 1 bài viết.")
    params = rps.clean_params(payload.get("params") or {})
    chosen = [{"key": "real_posts", "budget": int(params["n_users"]),
               "opts": {"post_ids": ids, "params": {k: v for k, v in params.items() if k != "n_users"}}}]
    sim_over = {k: payload[k] for k in ("muc_tieu_buong", "che_do_va", "ty_le_va_toi_da") if k in payload}
    sim_over.setdefault("che_do_va", "khong_va")
    try:
        eparams.load_params(sim_over)
    except ValueError as e:
        return _err(_de_hieu(e))
    job, existed = _start_job("real_post_sim", sbuild.STEPS, _real_post_worker, st, chosen,
                              _num(payload.get("seed"), 42), sim_over, posts, params)
    return jsonify({"ok": True, "job_id": job["id"], "da_dang_chay": existed})


@app.route("/api/real_posts/report")
def api_real_posts_report():
    from core import real_post_sim as rps
    stored = os.path.basename(request.args.get("stored_filename") or "")
    rep = rps.load_report(stored) if stored else None
    if rep is None:
        return _err("Chưa có báo cáo mô phỏng cho tệp này.", 404)
    if request.args.get("format") == "nodes_csv":
        from flask import Response
        return Response("\ufeff" + rps.nodes_csv(rep), mimetype="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f"attachment; filename=dap_an_nut_{stored}"})
    if request.args.get("format") == "json":
        from flask import Response
        return Response(json.dumps(rep, ensure_ascii=False, indent=2), mimetype="application/json; charset=utf-8",
                        headers={"Content-Disposition": f"attachment; filename=bao_cao_mo_phong_{stored}.json"})
    return jsonify({"ok": True, "report": _rp_report_public(rep)})


@app.route("/api/social_world", methods=["GET"])
def api_social_world():
    from core import real_post_sim as rps, social_world_sim as sw, post_pool as pp, external_corpus as ec
    posts = rps.load_posts()
    pool = pp.build_pool(posts, n_junk=sw.DEFAULT_PARAMS["junk_posts"], n_external=sw.DEFAULT_PARAMS["external_posts"])
    topics = ec.load_topics() or {}
    return jsonify({"ok": True, "params": sw.DEFAULT_PARAMS, "limits": sw.PARAM_LIMITS, "presets": sw.PRESETS,
                    "so_bai_that": len(posts), "kho_bai": pp.summary(pool),
                    "so_chu_de": len({sw.macro_topic(x) for x in pool}),
                    "chu_de_mo_phong": sw.topic_catalog(posts),
                    "gioi_han_chu_de": {"so_chu_de_toi_thieu": sw.MIN_TOPICS, "so_bai_toi_thieu": sw.MIN_POSTS_PER_TOPIC,
                                        "ty_trong": list(sw.WEIGHT_LIMITS)},
                    "kho_ngoai": {"so_bai": topics.get("so_bai", 0), "so_chu_de": topics.get("so_chu_de", 0),
                                  "cach_lam": topics.get("cach_lam", ""),
                                  "chu_de": [{k: t[k] for k in ("ten", "so_bai", "ty_le_gia", "do_thong_nhat", "diem_buong",
                                                                 "ung_vien_buong", "vi_du", "tu_khoa")}
                                             for t in topics.get("chu_de", [])]}})


@app.route("/api/social_world/preview", methods=["POST"])
def api_social_world_preview():
    """Chỉ chạy mô phỏng (không nạp vào phiên): thống kê, đáp án buồng, bài nhiều tương tác, bình luận mẫu."""
    from core import real_post_sim as rps, social_world_sim as sw
    payload = request.get_json(force=True) or {}
    try:
        res = sw.simulate(rps.load_posts(), payload.get("params") or {}, _num(payload.get("seed"), 42))
    except ValueError as e:
        return _err(_de_hieu(e))
    return jsonify({"ok": True, "report": sw.public_report(res["report"])})


def _social_world_worker(job: dict, st: dict, chosen: list, seed: int, sim_over: dict, params: dict):
    from core import real_post_sim as rps, social_world_sim as sw
    out = _sim_worker(job, st, aps.dataset_root(), chosen, seed, sim_over)
    rep = sw.simulate(rps.load_posts(), params, seed)["report"]
    sw.save_report(out["stored_filename"], rep)
    out["bao_cao"] = sw.public_report(rep)
    return out


@app.route("/api/social_world/build", methods=["POST"])
def api_social_world_build():
    """Mô phỏng → gộp → chẩn đoán → (vá nếu chọn) → kiểm chứng cuối → hồ sơ, rồi nạp vào phiên."""
    from core import social_world_sim as sw, sim_builder as sbuild
    st = _state()
    payload = request.get_json(force=True) or {}
    try:
        from core import real_post_sim as rps
        params = sw.clean_params(payload.get("params") or {})
        sw.check_topic_choice(params, sw.make_pool(rps.load_posts(), params, _num(payload.get("seed"), 42)))
    except ValueError as e:
        return _err(_de_hieu(e))
    chosen = [{"key": "social_world", "budget": int(params["n_users"]),
               "opts": {"params": {k: v for k, v in params.items() if k != "n_users"}}}]
    sim_over = {k: payload[k] for k in ("muc_tieu_buong", "che_do_va", "ty_le_va_toi_da") if k in payload}
    sim_over.setdefault("che_do_va", "khong_va")
    try:
        eparams.load_params(sim_over)
    except ValueError as e:
        return _err(_de_hieu(e))
    job, existed = _start_job("social_world_sim", sbuild.STEPS, _social_world_worker, st, chosen,
                              _num(payload.get("seed"), 42), sim_over, params)
    return jsonify({"ok": True, "job_id": job["id"], "da_dang_chay": existed})


@app.route("/api/social_world/report")
def api_social_world_report():
    from core import social_world_sim as sw
    from flask import Response, send_file
    stored = os.path.basename(request.args.get("stored_filename") or "")
    rep = sw.load_report(stored) if stored else None
    if rep is None:
        return _err("Chưa có báo cáo mô phỏng cho tệp này.", 404)
    if request.args.get("format") == "nodes_csv":
        path = sw.nodes_csv_path(stored)
        if not path:
            return _err("Không còn bảng nút đáp án cho tệp này.", 404)
        return send_file(path, mimetype="text/csv", as_attachment=True, download_name=f"dap_an_nut_{stored}")
    if request.args.get("format") == "json":
        return Response(json.dumps(rep, ensure_ascii=False, indent=2), mimetype="application/json; charset=utf-8",
                        headers={"Content-Disposition": f"attachment; filename=bao_cao_mxh_{stored}.json"})
    return jsonify({"ok": True, "report": rep})


def _sim_manifest_current(st: dict) -> tuple[dict | None, str | None]:
    """(hồ sơ, lý do không khớp) của dataset đang nạp. Khớp = cùng file + hash file + số dòng phiên."""
    from core import sim_manifest as sman
    stored = st.get("social_df_stored")
    if not stored:
        return None, None
    m = sman.load(stored)
    if m is None:
        return None, None
    path = os.path.join(UPLOAD_DIR, stored)
    if not os.path.isfile(path) or sman.file_hash(path) != m.get("hash_du_lieu"):
        return m, "Hồ sơ không còn khớp dữ liệu hiện tại (tệp đã bị lọc hoặc thay đổi)."
    df = st.get("social_df")
    if df is not None and m.get("so_dong") is not None and len(df) != int(m["so_dong"]):
        return m, "Hồ sơ không còn khớp dữ liệu hiện tại (dữ liệu trong phiên đã bị lọc)."
    return m, None


def _chamber_origin(st: dict) -> tuple[dict, dict | None]:
    """{community_id hiện tại: khối "Nguồn gốc buồng"} + thông tin hồ sơ (cho trang Buồng/Đồ thị/Phân tích)."""
    from core import sim_evidence as sev
    m, why = _sim_manifest_current(st)
    if m is None:
        return {}, None
    info = {"stored_filename": m.get("stored_filename"), "khop": why is None, "ly_do": why,
            "tom_tat": (m.get("ket_qua") or {}).get("so_buong")}
    if why or st.get("partition") is None:
        return {}, info
    by_hash = {b.get("thanh_vien_hash"): b for b in (m.get("ket_qua") or {}).get("buong", [])}
    groups: dict = {}
    for n, c in st["partition"].items():
        groups.setdefault(c, []).append(n)
    out = {}
    origin_live = None
    for cid, c in (st.get("classification") or {}).items():
        if c.get("trang_thai_cong_dong") == "dau_hieu":
            if origin_live is None:
                origin_live = sev.node_origin(st["social_df"]) if st.get("social_df") is not None else {}
            mem = groups.get(cid, [])
            n = len(mem) or 1
            cnt: dict = {}
            for x in mem:
                k = (origin_live.get(x) or {}).get("nguon_key") or "khong_ro"
                cnt[k] = cnt.get(k, 0) + 1
            g_ = st.get("graph")
            kinds = [sev.edge_kind(d) for _, _, d in g_.subgraph(mem).edges(data=True)] if g_ is not None else []
            out[cid] = {"phan_loai": None, "la_cong_dong": True,
                        "nguon_thanh_vien": {k: round(v / n, 4) for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])},
                        "ty_le_canh_va": round(kinds.count("va") / len(kinds), 4) if kinds else 0.0, "dieu_kien_nho_va": []}
            continue
        if not c.get("la_echo_chamber"):
            continue
        b = by_hash.get(sev.member_hash(groups.get(cid, [])))
        out[cid] = ({"phan_loai": b["phan_loai"], "nguon_thanh_vien": b["nguon_thanh_vien"],
                     "ty_le_canh_va": b["ty_le_canh_va"], "dieu_kien_nho_va": b["dieu_kien_nho_va"],
                     "community_id_ho_so": b["community_id"]} if b else {"phan_loai": None, "khong_khop": True})
    return out, info


@app.route("/api/sim_manifest")
def api_sim_manifest():
    from core import sim_manifest as sman
    stored = os.path.basename(request.args.get("stored_filename") or "")
    m = sman.load(stored) if stored else None
    if m is None:
        return _err("Không có hồ sơ cho tệp này.", 404)
    return jsonify(_json_safe({"ok": True, "ho_so": m}))


@app.route("/api/sim_manifest/rows_va")
def api_sim_manifest_rows_va():
    from flask import send_file
    from core import sim_manifest as sman
    stored = os.path.basename(request.args.get("stored_filename") or "")
    path = sman.rows_path(stored) if stored else None
    if not path or not os.path.isfile(path):
        return _err("Không có danh sách dòng vá cho tệp này.", 404)
    return send_file(path, mimetype="text/csv", as_attachment=True, download_name=os.path.basename(path))


@app.route("/api/sim_manifest/current")
def api_sim_manifest_current():
    st = _state()
    m, why = _sim_manifest_current(st)
    if m is None:
        return jsonify({"ok": True, "co_ho_so": False})
    origin, _ = _chamber_origin(st)
    return jsonify(_json_safe({"ok": True, "co_ho_so": True, "khop": why is None, "ly_do": why,
                               "ho_so": m if why is None else {k: m.get(k) for k in ("stored_filename", "ten_goc", "tao_luc")},
                               "nguon_goc_buong": origin}))


def _latest_validation():
    from core.validation import runner as vrun
    d = vrun.latest_run()
    if d is None:
        return None, None
    with open(os.path.join(d, "results.json"), encoding="utf-8") as f:
        res = json.load(f)
    try:
        with open(os.path.join(d, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, ValueError):
        cfg = {}
    return d, {"res": res, "cfg": cfg}


@app.route("/api/validation/summary")
def api_validation_summary():
    d, data = _latest_validation()
    if d is None:
        return jsonify({"ok": True, "co_ket_qua": False,
                        "thong_bao": "Chưa chạy kiểm chứng. Chạy: python scripts/run_validation.py"})
    res, cfg = data["res"], data["cfg"]
    return jsonify(_json_safe({
        "ok": True, "co_ket_qua": True, "run_id": res.get("run_id"), "thoi_diem": cfg.get("thoi_diem"),
        "tham_so": cfg.get("tham_so"), "params_hash": cfg.get("params_hash"), "nhanh": cfg.get("nhanh"),
        "e1": res.get("e1"), "e2": (res.get("e2") or {}).get("bang", []),
        "e2_tom_tat": {k: v for k, v in (res.get("e2") or {}).items() if k != "bang"},
        "e3": (res.get("e3") or {}).get("bang", []), "e9": (res.get("e9") or {}).get("tong", []),
        "bao_cao_dataset": res.get("bao_cao_dataset", []),
        "co_report": os.path.isfile(os.path.join(d, "report.md")),
    }))


@app.route("/api/validation/report")
def api_validation_report():
    from flask import Response
    d, _ = _latest_validation()
    path = os.path.join(d, "report.md") if d else None
    if not path or not os.path.isfile(path):
        return _err("Chưa có báo cáo kiểm chứng.", 404)
    with open(path, encoding="utf-8") as f:
        text = f.read()
    return Response(text, mimetype="text/markdown; charset=utf-8",
                    headers={"Content-Disposition": f"attachment; filename=kiem_chung_{os.path.basename(d)}.md"})


@app.route("/api/settings", methods=["GET", "POST"])
@chi_chu_may
def api_settings():
    from core import app_settings as aps, gemini_translator as gt
    if request.method == "POST":
        payload = request.get_json(force=True) or {}
        upd = {}
        if "gemini_api_key" in payload:
            key = (payload.get("gemini_api_key") or "").strip()
            upd["gemini_api_key"] = key or None
        if "gemini_model" in payload:
            upd["gemini_model"] = (payload.get("gemini_model") or "").strip() or None
        if "dataset_root" in payload:
            upd["dataset_root"] = (payload.get("dataset_root") or "").strip() or None
        aps.save(upd)
    nguon = aps.key_source("gemini_api_key")
    return jsonify({"ok": True, "co_key": bool(aps.gemini_api_key()), "nguon_key": nguon,
                    "key_tu_bien_moi_truong": nguon == "bien_moi_truong",
                    "file_key": os.path.relpath(sstore.SECRETS_PATH, os.path.dirname(BASE_DIR)) if nguon == "file_ma_hoa" else None,
                    "gemini_model": aps.get("gemini_model") or "", "cac_model": aps.gemini_models(),
                    "gemini_san_sang": gt.is_available(), "dataset_root": aps.dataset_root()})


@app.route("/api/term_suggestions")
def api_term_suggestions():
    from core import term_miner as tm
    df = _state().get("social_df")
    if df is None:
        return jsonify({"ok": True, "de_xuat": [], "ly_do": "Chưa nạp bộ dữ liệu."})
    if "content" not in df.columns:
        return jsonify({"ok": True, "de_xuat": [], "ly_do": "Bộ dữ liệu đang nạp không có cột nội dung (content) để tìm thuật ngữ."})
    texts = df["content"].dropna().astype(str).drop_duplicates().head(20000).tolist()
    return jsonify({"ok": True, "de_xuat": tm.suggest_terms(texts), "so_van_ban": len(texts)})


@app.route("/api/term_lookup", methods=["POST"])
def api_term_lookup():
    from core import term_lookup as tl
    term = ((request.get_json(force=True) or {}).get("term") or "").strip()
    if not term:
        return _err("Thiếu thuật ngữ.")
    return jsonify(_json_safe({"ok": True, **tl.define(term)}))


@app.route("/api/glossary_user", methods=["GET", "POST"])
def api_glossary_user():
    if request.method == "POST":
        p = request.get_json(force=True) or {}
        try:
            entry = glos.add_user_term(p.get("en") or "", p.get("vi") or "", p.get("giai_thich") or "", p.get("nguon"))
        except ValueError as e:
            return _err(_de_hieu(e))
        _log("glossary_add", {"en": entry["en"]})
        return jsonify({"ok": True, "thuat_ngu": entry})
    return jsonify({"ok": True, "thuat_ngu": glos.user_terms()})


@app.route("/api/term_ignore", methods=["POST"])
def api_term_ignore():
    term = ((request.get_json(force=True) or {}).get("term") or "").strip()
    if not term:
        return _err("Thiếu thuật ngữ.")
    glos.ignore_term(term)
    return jsonify({"ok": True})


@app.route("/api/settings/test_gemini", methods=["POST"])
@chi_chu_may
def api_settings_test_gemini():
    from core import gemini_translator as gt
    try:
        client = gt.get_client()
        resp = gt.generate(client, "Trả lời đúng 1 từ: OK")
        return jsonify({"ok": True, "model": gt.current_model(), "tra_loi": (resp.text or "").strip()[:50]})
    except Exception as e:
        return _err(_de_hieu(e))


def _dong_bo_khoi_dong() -> None:
    """Chạy 1 lần trong tiến trình phục vụ: bộ dữ liệu dùng chung + mô hình (máy chủ xuất bản, máy khác nhận)."""
    try:
        r = sds.sync(UPLOAD_DIR)
        if any(r.values()):
            print(f"[đồng bộ] Bộ dữ liệu dùng chung: +{r['them']} bộ, gỡ {r['go']} bộ (từ app/seed/datasets).")
    except Exception:
        traceback.print_exc()
    env = os.environ.get("ECHOSCOPE_CHU_MAY")
    if env == "1" or (env != "0" and os.path.isfile(OWNER_FLAG)):
        mseed.bat_may_chu()

        def _xuat_ban():
            done = mseed.publish_all()
            if done:
                print(f"[đồng bộ] Đã ghi bản mới nhất của {', '.join(done)} vào app/seed/models (đưa lên kho GitHub để máy khác nhận).")
        threading.Thread(target=_xuat_ban, daemon=True).start()
    else:
        done = mseed.bat_che_do_nhan()
        if done:
            print(f"[đồng bộ] Đã nhận mô hình mới nhất từ máy chủ: {', '.join(done)}.")


if __name__ == "__main__":
    from core import app_settings as _aps, real_post_sim as _rps
    host = os.environ.get("HOST", "127.0.0.1")
    go_loi = os.environ.get("ECHOSCOPE_DEBUG") == "1" and host in _TEN_MAY_NAY
    if not go_loi or os.environ.get("WERKZEUG_RUN_MAIN") == "true":
        _dong_bo_khoi_dong()
    _db = _rps.sync_from_seed()
    if any(_db.values()):
        print(f"[đồng bộ] Kho bài viết: +{_db['them']} bài mới, {_db['sua']} bài sửa, {_db['xoa']} bài xoá (từ app/seed/real_posts.json).")
    _moved = _aps.migrate_secrets()
    if _moved:
        print(f"[bảo mật] Đã chuyển {', '.join(_moved)} sang tệp mã hoá data/secrets.enc (xoá khỏi app_settings.json).")
    if not _aps.gemini_api_key():
        print("[cảnh báo] Chưa có GEMINI_API_KEY — dịch máy và trợ lý trò chuyện Gemini sẽ chạy chế độ ngoại tuyến. "
              "Nhập khoá ở trang Thông tin (thẻ Cài đặt) hoặc đặt biến môi trường GEMINI_API_KEY.")
    port = int(os.environ.get("PORT", 5000))
    app.run(host=host, port=port, debug=go_loi, threaded=True)