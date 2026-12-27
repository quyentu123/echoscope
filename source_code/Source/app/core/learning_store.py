"""
learning_store.py
=================
Khung học dần dùng chung cho các mô hình của EchoScope.

Mỗi mô hình có thư mục data/learning/<name>/:
  corpus.jsonl       kho mẫu, mỗi dòng {x, y, dataset_id, nguon, them_luc}
  model_v<k>.joblib  các phiên bản mô hình (giữ 5 bản gần nhất)
  history.json       lịch sử các lần học lại
  state.json         phiên bản đang dùng, số mẫu ở lần học gần nhất

Quy tắc:
- Kho chỉ nhận nhãn thật (nhãn gốc của bộ dữ liệu hoặc do người dùng xác nhận), không nhận dự đoán của mô hình.
- Học lại từ đầu trên toàn kho, đánh giá trên tập giữ lại chia theo dataset_id (GroupShuffleSplit).
- Mô hình mới được dùng khi điểm ≥ điểm mô hình hiện tại − 0.01 trên cùng tập giữ lại, ngược lại ghi "bi_tu_choi": true.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import traceback
from datetime import datetime
from typing import Callable, Optional

_CORE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(os.path.dirname(_CORE_DIR))
LEARNING_DIR = os.path.join(_PROJECT_DIR, "data", "learning")

KEEP_VERSIONS = 5
ACCEPT_TOLERANCE = 0.01

_file_locks: dict = {}
_train_locks: dict = {}
_registry_lock = threading.Lock()
REGISTRY: dict = {}

CHI_NHAN = False
ON_CHANGE: Optional[Callable] = None


def _notify(model) -> None:
    if ON_CHANGE is not None:
        try:
            ON_CHANGE(model)
        except Exception:
            traceback.print_exc()


def _lock_for(store: dict, name: str) -> threading.Lock:
    with _registry_lock:
        if name not in store:
            store[name] = threading.Lock()
        return store[name]


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _key(x) -> str:
    return hashlib.md5(json.dumps(x, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()


class LearnedModel:
    """Quản lý 1 model học dần: kho mẫu (JSONL), model (joblib), lịch sử (JSON)."""

    def __init__(self, name: str, min_samples: int = 30, retrain_every: int = 20, max_corpus: int = 20000,
                 ten: str | None = None, cach_hoc: str | None = None, ten_diem: str = "Độ chính xác",
                 corpus_from: "LearnedModel | None" = None, split_mode: str = "theo_dataset",
                 fair_compare: bool = False):
        self.name = name
        self.split_mode = split_mode
        self.fair_compare = fair_compare
        self.corpus_from = corpus_from
        self.min_samples = min_samples
        self.retrain_every = retrain_every
        self.max_corpus = max_corpus
        self.ten = ten or name
        self.cach_hoc = cach_hoc or ""
        self.ten_diem = ten_diem
        self.dir = os.path.join(LEARNING_DIR, name)
        self.corpus_path = os.path.join(self.dir, "corpus.jsonl")
        self.history_path = os.path.join(self.dir, "history.json")
        self.state_path = os.path.join(self.dir, "state.json")
        self._lock = _lock_for(_file_locks, name)
        self._train_lock = _lock_for(_train_locks, name)
        self._cache = (None, None)
        REGISTRY[name] = self

    def _read_json(self, path: str, default):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return default

    def _write_json(self, path: str, data) -> None:
        os.makedirs(self.dir, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)

    def _state(self) -> dict:
        return self._read_json(self.state_path, {})

    def history(self) -> list:
        return self._read_json(self.history_path, [])

    def model_path(self, version: int) -> str:
        return os.path.join(self.dir, f"model_v{version}.joblib")

    def load_corpus(self) -> list[dict]:
        if self.corpus_from is not None:
            return self.corpus_from.load_corpus()
        if not os.path.exists(self.corpus_path):
            return []
        rows = []
        with open(self.corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
        return rows

    def add_samples(self, rows: list[dict], nguon: str) -> int:
        """Ghi mẫu có nhãn thật. Mẫu trùng x thì mẫu mới thay mẫu cũ (người dùng sửa nhãn). Trả số mẫu mới/đổi."""
        clean = [r for r in rows if r.get("x") is not None and r.get("y") is not None]
        if not clean:
            return 0
        with self._lock:
            existing = self.load_corpus()
            index = {(r.get("khoa") or _key(r["x"])): i for i, r in enumerate(existing)}
            changed = 0
            stamp = _now()
            for r in clean:
                item = {"x": r["x"], "y": r["y"], "dataset_id": r.get("dataset_id") or "khong_ro",
                        "nguon": r.get("nguon") or nguon, "them_luc": r.get("them_luc") or stamp}
                if r.get("khoa"):
                    item["khoa"] = r["khoa"]
                k = r.get("khoa") or _key(r["x"])
                if k in index:
                    old = existing[index[k]]
                    if old.get("y") != item["y"]:
                        existing[index[k]] = item
                        changed += 1
                else:
                    index[k] = len(existing)
                    existing.append(item)
                    changed += 1
            if not changed:
                return 0
            existing = existing[-self.max_corpus:]
            os.makedirs(self.dir, exist_ok=True)
            tmp = self.corpus_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                for r in existing:
                    f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            os.replace(tmp, self.corpus_path)
            st = self._state()
            st["so_mau_moi_cho_hoc"] = st.get("so_mau_moi_cho_hoc", 0) + changed
            self._write_json(self.state_path, st)
            return changed

    @staticmethod
    def split(rows: list[dict], test_size: float = 0.2, seed: int = 42, mode: str = "theo_dataset") -> tuple[list, list, str]:
        bucket = max(2, int(round(1 / test_size)))
        if mode == "trong_dataset":
            by: dict = {}
            for r in rows:
                by.setdefault(r.get("dataset_id") or "khong_ro", []).append(r)
            tr, te = [], []
            for g in by.values():
                if len(g) < bucket:
                    tr += g
                    continue
                for r in g:
                    (te if int(_key(r["x"])[:8], 16) % bucket == 0 else tr).append(r)
            if tr and te:
                return tr, te, "trong_dataset"
        groups = [r.get("dataset_id") or "khong_ro" for r in rows]
        if len(set(groups)) >= 2:
            from sklearn.model_selection import GroupShuffleSplit
            gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
            tr, te = next(gss.split(rows, groups=groups))
            if len(tr) and len(te):
                return [rows[i] for i in tr], [rows[i] for i in te], "theo_dataset"
        tr, te = [], []
        for r in rows:
            (te if int(_key(r["x"])[:8], 16) % bucket == 0 else tr).append(r)
        if not te or not tr:
            cut = max(1, int(len(rows) * test_size))
            tr, te = rows[cut:], rows[:cut]
        return tr, te, "theo_mau"

    def active_version(self) -> Optional[int]:
        v = self._state().get("phien_ban_dang_dung")
        return v if v is not None and os.path.exists(self.model_path(v)) else None

    def load_active(self):
        v = self.active_version()
        if v is None:
            return None
        if self._cache[0] == v:
            return self._cache[1]
        import joblib
        model = joblib.load(self.model_path(v))
        self._cache = (v, model)
        return model

    def predict(self, X) -> Optional[list]:
        model = self.load_active()
        if model is None:
            return None
        return list(model.predict(X))

    def maybe_retrain(self, train_fn: Callable[[list], object], eval_fn: Callable[[object, list], float],
                      force: bool = False) -> Optional[dict]:
        """train_fn(rows) -> model; eval_fn(model, rows) -> điểm (càng cao càng tốt)."""
        if CHI_NHAN:
            return None
        with self._train_lock:
            rows = self.load_corpus()
            st = self._state()
            if len(rows) < self.min_samples:
                return None
            if not force and self.active_version() is not None and st.get("so_mau_moi_cho_hoc", 0) < self.retrain_every:
                return None
            train, test, cach_chia = self.split(rows, mode=self.split_mode)
            cand = train_fn(train)
            if cand is None:
                return None
            new_score = float(eval_fn(cand, test))
            current = self.load_active()
            old_score = None
            if current is not None:
                old_score = float(eval_fn(self._refit_on(current, train), test))
            return self._commit(lambda: train_fn(rows), new_score, old_score, len(rows), len(test), cach_chia,
                                st.get("so_mau_moi_cho_hoc", 0))

    def _refit_on(self, model, train: list):
        """Mô hình cũ để so sánh: nếu fair_compare thì học lại công thức cũ trên tập học hiện tại (không thấy tập kiểm tra)."""
        if not self.fair_compare:
            return model
        try:
            from sklearn.base import clone
            return clone(model).fit([r["x"] for r in train], [r["y"] for r in train])
        except Exception:
            return model

    def commit(self, model, new_score: float, old_score: Optional[float], so_mau: int, so_mau_kiem_tra: int,
               cach_chia: str, extra: dict | None = None) -> dict:
        """Đưa 1 model đã huấn luyện sẵn qua quy tắc chấp nhận (≥ điểm cũ − 0.01 trên cùng tập giữ lại)."""
        with self._train_lock:
            consumed = self._state().get("so_mau_moi_cho_hoc", 0)
            return self._commit(lambda: model, new_score, old_score, so_mau, so_mau_kiem_tra, cach_chia, consumed, extra)

    def _commit(self, final_fn, new_score, old_score, so_mau, so_mau_kiem_tra, cach_chia, consumed, extra=None) -> dict:
        accept = old_score is None or new_score >= old_score - ACCEPT_TOLERANCE
        hist = self.history()
        st = self._state()
        entry = {"thoi_gian": _now(), "so_mau": so_mau, "so_mau_kiem_tra": so_mau_kiem_tra, "cach_chia": cach_chia,
                 "diem": round(float(new_score), 4), "diem_cu": None if old_score is None else round(float(old_score), 4),
                 "bi_tu_choi": not accept, "phien_ban": None, **(extra or {})}
        if accept:
            final = final_fn()
            version = max([h.get("phien_ban") or 0 for h in hist] + [st.get("phien_ban_dang_dung") or 0]
                          + self.available_versions()) + 1
            import joblib
            os.makedirs(self.dir, exist_ok=True)
            joblib.dump(final, self.model_path(version))
            entry["phien_ban"] = version
            self._prune_versions(version)
        with self._lock:
            fresh = self._state()
            if accept:
                fresh["phien_ban_dang_dung"] = entry["phien_ban"]
            fresh["so_mau_moi_cho_hoc"] = max(0, fresh.get("so_mau_moi_cho_hoc", 0) - consumed)
            fresh["so_mau_lan_hoc_truoc"] = so_mau
            self._write_json(self.state_path, fresh)
            hist.append(entry)
            self._write_json(self.history_path, hist[-100:])
        self._cache = (None, None)
        if accept:
            _notify(self)
        return entry

    def adopt(self, src_path: str, entry: dict, extra_state: dict | None = None) -> int:
        """Nhận 1 model đã học sẵn (bản của máy chủ) thành phiên bản mới và dùng ngay."""
        import shutil
        with self._train_lock:
            hist = self.history()
            st = self._state()
            version = max([h.get("phien_ban") or 0 for h in hist] + [st.get("phien_ban_dang_dung") or 0]
                          + self.available_versions()) + 1
            os.makedirs(self.dir, exist_ok=True)
            shutil.copyfile(src_path, self.model_path(version))
            self._prune_versions(version)
            with self._lock:
                fresh = self._state()
                fresh.update(extra_state or {})
                for k in (extra_state or {}):
                    if isinstance(fresh[k], dict) and "phien_ban" in fresh[k]:
                        fresh[k]["phien_ban"] = version
                fresh["phien_ban_dang_dung"] = version
                self._write_json(self.state_path, fresh)
                hist.append({**entry, "phien_ban": version, "bi_tu_choi": False, "tu_may_chu": True,
                             "thoi_gian_nhan": _now()})
                self._write_json(self.history_path, hist[-100:])
            self._cache = (None, None)
            return version

    def retrain_async(self, train_fn, eval_fn, force: bool = False) -> bool:
        """Học lại trên thread nền; bỏ qua nếu model này đang học. Trả True nếu đã khởi động."""
        if self._train_lock.locked():
            return False

        def run():
            try:
                self.maybe_retrain(train_fn, eval_fn, force)
            except Exception:
                traceback.print_exc()

        threading.Thread(target=run, daemon=True).start()
        return True

    def _prune_versions(self, keep_latest: int) -> None:
        versions = sorted(int(f[7:-7]) for f in os.listdir(self.dir) if f.startswith("model_v") and f.endswith(".joblib"))
        for v in versions[:-KEEP_VERSIONS]:
            if v != keep_latest:
                try:
                    os.remove(self.model_path(v))
                except OSError:
                    pass

    def rollback(self, version: int) -> bool:
        if not os.path.exists(self.model_path(version)):
            return False
        with self._lock:
            st = self._state()
            st["phien_ban_dang_dung"] = version
            self._write_json(self.state_path, st)
            hist = self.history()
            hist.append({"thoi_gian": _now(), "quay_ve": version, "so_mau": len(self.load_corpus())})
            self._write_json(self.history_path, hist[-100:])
        self._cache = (None, None)
        _notify(self)
        return True

    def available_versions(self) -> list[int]:
        if not os.path.isdir(self.dir):
            return []
        return sorted(int(f[7:-7]) for f in os.listdir(self.dir) if f.startswith("model_v") and f.endswith(".joblib"))

    def status(self) -> dict:
        hist = self.history()
        st = self._state()
        trained = [h for h in hist if "diem" in h]
        accepted = [h for h in trained if not h.get("bi_tu_choi")]
        active = self.active_version()
        cur = next((h for h in reversed(accepted) if h.get("phien_ban") == active), None)
        corpus = self.load_corpus()
        nguon = {}
        for r in corpus:
            nguon[r.get("nguon") or "khac"] = nguon.get(r.get("nguon") or "khac", 0) + 1
        return {
            "name": self.name, "ten": self.ten, "cach_hoc": self.cach_hoc, "ten_diem": self.ten_diem,
            "so_mau": len(corpus), "so_dataset": len({r.get("dataset_id") for r in corpus}),
            "theo_nguon": nguon, "so_mau_toi_thieu": self.min_samples,
            "so_mau_moi_cho_hoc": st.get("so_mau_moi_cho_hoc", 0), "hoc_lai_moi": self.retrain_every,
            "so_lan_huan_luyen": len(trained), "so_lan_bi_tu_choi": len(trained) - len(accepted),
            "diem_moi_nhat": cur["diem"] if cur else None,
            "lan_hoc_gan_nhat": trained[-1]["thoi_gian"] if trained else None,
            "model_dang_dung": active, "cac_phien_ban": self.available_versions(),
            "dang_hoc": self._train_lock.locked(), "tu_may_chu": bool(cur and cur.get("tu_may_chu")),
            "lich_su": hist[-50:],
        }


def all_status() -> list[dict]:
    return [m.status() for m in REGISTRY.values()]
