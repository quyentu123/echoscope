"""
model_seed.py
=============
Đồng bộ mô hình đã học giữa các máy qua thư mục app/seed/models/.

- Máy chủ (máy có data/chu_may.flag): mỗi khi phiên bản đang dùng của một mô hình thay đổi, bản đó được nén (lzma) và ghi
  vào app/seed/models/<tên>/.
- Máy khác: khi khởi động hoặc mở trang Thông tin AI, bản trong app/seed/models mới hơn bản đang dùng thì được nhận và dùng
  ngay. Máy này không tự học lại (learning_store.CHI_NHAN), chỉ máy chủ được chuyển về phiên bản trước.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import traceback
from datetime import datetime

from . import learning_store as ls

_CORE_DIR = os.path.dirname(os.path.abspath(__file__))
SEED_DIR = os.path.join(os.path.dirname(_CORE_DIR), "seed", "models")
TOPIC_NAME = "topic_best"
DEBOUNCE_S = 2.0

CHE_DO = None
_timers: dict = {}
_lock = threading.Lock()
_install_lock = threading.Lock()


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: str, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return default


def _write_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def _dir(name: str) -> str:
    return os.path.join(SEED_DIR, name)


def _write_model(src: str, dst: str) -> None:
    """Nén mô hình bằng lzma để vừa giới hạn kích thước file của GitHub."""
    import joblib
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    joblib.dump(joblib.load(src), tmp, compress=("lzma", 6))
    os.replace(tmp, dst)


def publish_learned(m: "ls.LearnedModel") -> bool:
    v = m.active_version()
    if v is None:
        return False
    src = m.model_path(v)
    sha = _sha(src)
    meta_path = os.path.join(_dir(m.name), "meta.json")
    if (_read_json(meta_path, {}) or {}).get("sha") == sha:
        return False
    entry = next((h for h in reversed(m.history()) if h.get("phien_ban") == v and "diem" in h), {})
    entry = {k: val for k, val in entry.items() if k not in ("phien_ban", "tu_may_chu", "thoi_gian_nhan")}
    st = m._state()
    extra = {k: st[k] for k in ("dang_bat", "so_sanh", "so_sanh_mac_dinh") if k in st}
    _write_model(src, os.path.join(_dir(m.name), "model.joblib"))
    _write_json(meta_path, {"sha": sha, "phien_ban_may_chu": v, "lan_hoc": entry, "trang_thai": extra,
                            "xuat_ban_luc": _now()})
    return True


def publish_topic() -> bool:
    from . import topic_benchmark as tb
    if not os.path.isfile(tb.BEST_MODEL_PATH):
        return False
    sha = _sha(tb.BEST_MODEL_PATH)
    meta_path = os.path.join(_dir(TOPIC_NAME), "meta.json")
    if (_read_json(meta_path, {}) or {}).get("sha") == sha:
        return False
    _write_model(tb.BEST_MODEL_PATH, os.path.join(_dir(TOPIC_NAME), "model.joblib"))
    choice = tb.load_choice()
    _write_json(os.path.join(_dir(TOPIC_NAME), "choice.json"), choice)
    local = tb._read_meta()
    _write_json(meta_path, {"sha": sha, "model": local.get("model") or choice.get("key"), "so_mau": local.get("so_mau"),
                            "xuat_ban_luc": _now()})
    return True


def _schedule(key: str, fn) -> None:
    """Gộp nhiều lần đổi liền nhau (vd bộ kết hợp: lưu mô hình rồi mới ghi trạng thái bật/tắt) thành 1 lần ghi."""
    def run():
        try:
            fn()
        except Exception:
            traceback.print_exc()
    with _lock:
        old = _timers.get(key)
        if old is not None:
            old.cancel()
        t = threading.Timer(DEBOUNCE_S, run)
        t.daemon = True
        _timers[key] = t
        t.start()


def _on_learned_change(m) -> None:
    _schedule(m.name, lambda: publish_learned(m))


def _on_topic_saved() -> None:
    _schedule(TOPIC_NAME, publish_topic)


def publish_all() -> list[str]:
    done = []
    for m in list(ls.REGISTRY.values()):
        try:
            if publish_learned(m):
                done.append(m.name)
        except Exception:
            traceback.print_exc()
    try:
        if publish_topic():
            done.append(TOPIC_NAME)
    except Exception:
        traceback.print_exc()
    return done


def install_learned(m: "ls.LearnedModel") -> bool:
    d = _dir(m.name)
    meta = _read_json(os.path.join(d, "meta.json"))
    src = os.path.join(d, "model.joblib")
    if not meta or not os.path.isfile(src) or m._state().get("seed_sha") == meta.get("sha"):
        return False
    extra = json.loads(json.dumps(meta.get("trang_thai") or {}))
    extra["seed_sha"] = meta["sha"]
    entry = {**(meta.get("lan_hoc") or {}), "phien_ban_may_chu": meta.get("phien_ban_may_chu")}
    entry.setdefault("thoi_gian", meta.get("xuat_ban_luc"))
    m.adopt(src, entry, extra)
    return True


def install_topic() -> bool:
    from . import topic_benchmark as tb
    d = _dir(TOPIC_NAME)
    meta = _read_json(os.path.join(d, "meta.json"))
    src = os.path.join(d, "model.joblib")
    if not meta or not os.path.isfile(src) or tb._read_meta().get("seed_sha") == meta.get("sha"):
        return False
    os.makedirs(tb.MODEL_DIR, exist_ok=True)
    tmp = tb.BEST_MODEL_PATH + ".tmp"
    shutil.copyfile(src, tmp)
    os.replace(tmp, tb.BEST_MODEL_PATH)
    choice = _read_json(os.path.join(d, "choice.json"))
    if choice:
        _write_json(tb.CHOICE_PATH, {**choice, "tu_may_chu": True})
    _write_json(tb.MODEL_SIG_PATH, {"pool_sig": tb.pool_signature(), "model": meta.get("model"),
                                    "so_mau": meta.get("so_mau"), "seed_sha": meta["sha"], "luc": _now()})
    tb._clear_cache()
    return True


def install_all() -> list[str]:
    if not _install_lock.acquire(blocking=False):
        return []
    try:
        done = []
        for m in list(ls.REGISTRY.values()):
            try:
                if install_learned(m):
                    done.append(m.name)
            except Exception:
                traceback.print_exc()
        try:
            if install_topic():
                done.append(TOPIC_NAME)
        except Exception:
            traceback.print_exc()
        return done
    finally:
        _install_lock.release()


def kiem_tra() -> list[str]:
    """Gọi ở các trang mô hình: máy người khác nhận bản mới (nếu vừa git pull); máy chủ thì không làm gì."""
    return install_all() if CHE_DO == "nhan" else []


def bat_may_chu() -> None:
    global CHE_DO
    from . import topic_benchmark as tb
    CHE_DO = "may_chu"
    ls.CHI_NHAN = False
    ls.ON_CHANGE = _on_learned_change
    tb.ON_SAVED = _on_topic_saved


def bat_che_do_nhan() -> list[str]:
    global CHE_DO
    from . import topic_benchmark as tb
    CHE_DO = "nhan"
    ls.CHI_NHAN = True
    ls.ON_CHANGE = None
    tb.ON_SAVED = None
    return install_all()
