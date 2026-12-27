"""Môi trường Flask cô lập (mọi file dữ liệu ghi ra nằm trong tmp_path) cho test luồng tải/dùng lại file."""
import io
import os

import pandas as pd
import pytest

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "doc01_example.csv")


def make_csv_bytes(extra_rows: int = 0) -> bytes:
    df = pd.read_csv(FIX, dtype=str)
    df["content"] = [f"post {i} about vaccines and the election" for i in range(len(df))]
    if extra_rows:
        df = pd.concat([df, df.head(extra_rows)], ignore_index=True)
    return df.to_csv(index=False).encode("utf-8")


def fake_result(df, text_col, **kw):
    """Kết quả giống topic_analyzer.analyze_dataset (2 chủ đề, mọi dòng đều có idx)."""
    n = len(df)
    topics = ["Sức khoẻ", "Chính trị"]
    rows = [{"idx": i, "chu_de": topics[i % 2], "ngon_ngu": "en", "ai_verdict": "đúng" if i % 3 else "sai",
             "do_tin_cay": 0.9, "trich_doan": str(df[text_col].iloc[i])[:50]} for i in range(n)]
    theo = []
    for t in topics:
        idxs = [r["idx"] for r in rows if r["chu_de"] == t]
        theo.append({"chu_de": t, "so_luong": len(idxs), "so_luong_da_cham": len(idxs), "ty_le_dung": 60.0,
                     "ty_le_sai": 40.0, "do_de_xac_dinh": 90.0, "ngon_ngu_chinh": "en",
                     "chi_tiet": [{"idx": i, "stt": k + 1, "tieu_de": "t", "noi_dung": str(df[text_col].iloc[i]),
                                   "ngon_ngu": "en", "tags": [], "du_doan_ai": "real", "ai_verdict": "đúng",
                                   "ban_dich": None, "thuat_ngu": []} for k, i in enumerate(idxs[:5])]})
    return {"ok": True, "co_nhan_goc": False, "tong_so_dong_nguon": n, "tong_so_dong_phan_tich": n,
            "tong_so_dong_da_cham_ai": n, "ty_le_chu_de_khac": 0.0, "ty_le_khong_khop_tu_khoa": 0.0,
            "noi_dung_giong_id_khong_phai_van_ban": False, "canh_bao_ai_topic": None,
            "mo_hinh_chu_de": "Model thử", "theo_chu_de": theo, "ket_qua_dong": rows}


@pytest.fixture
def app_env(tmp_path, monkeypatch):
    import app as A
    from core import (action_log, app_settings, backup_store, dataset_simulator, file_checker, file_registry,
                      history_store, learning_store, model_seed, real_post_sim, shared_datasets,
                      topic_analysis_store, topic_analyzer, topic_benchmark)
    d = tmp_path
    (d / "uploads").mkdir()
    (d / "sess").mkdir()
    for mod, attr, val in [
        (A, "UPLOAD_DIR", str(d / "uploads")), (A, "SESSION_CACHE_DIR", str(d / "sess")),
        (A, "SIM_REFS_PATH", str(d / "sim_refs.json")),
        (file_checker, "CACHE_PATH", str(d / "file_check.json")),
        (file_registry, "REGISTRY_PATH", str(d / "registry.json")),
        (file_registry, "LAST_ACTIVE_PATH", str(d / "last_active.json")),
        (history_store, "HISTORY_PATH", str(d / "history.json")),
        (learning_store, "LEARNING_DIR", str(d / "learning")),
        (dataset_simulator, "INSPECT_CACHE_PATH", str(d / "inspect.json")),
        (backup_store, "DB_PATH", str(d / "backup.db")), (backup_store, "DATA_DIR", str(d)),
        (action_log, "LOG_PATH", str(d / "log.json")), (action_log, "ACTIVITY_PATH", str(d / "file_activity.json")),
        (action_log, "DATA_DIR", str(d)),
        (topic_analysis_store, "STORE_DIR", str(d / "topic_analysis")),
        (app_settings, "SETTINGS_PATH", str(d / "settings.json")), (app_settings, "DATA_DIR", str(d)),
        (real_post_sim, "POSTS_PATH", str(d / "real_posts.json")), (real_post_sim, "SEED_PATH", str(d / "seed_posts.json")),
        (real_post_sim, "SEEN_PATH", str(d / "seed_seen.json")), (real_post_sim, "REPORT_DIR", str(d / "rp_sims")),
        (shared_datasets, "SEED_DIR", str(d / "seed_datasets")), (model_seed, "SEED_DIR", str(d / "seed_models")),
        (model_seed, "CHE_DO", None), (learning_store, "CHI_NHAN", False), (learning_store, "ON_CHANGE", None),
        (topic_benchmark, "ON_SAVED", None),
    ]:
        monkeypatch.setattr(mod, attr, val)
    (d / "chu_may.flag").write_text("1")
    monkeypatch.setattr(A, "OWNER_FLAG", str(d / "chu_may.flag"))
    monkeypatch.delenv("ECHOSCOPE_CHU_MAY", raising=False)
    calls = {"n": 0}

    def counting(df, text_col, **kw):
        calls["n"] += 1
        return fake_result(df, text_col, **kw)

    monkeypatch.setattr(topic_analyzer, "analyze_dataset", counting)
    A.SESSION_STORE.clear()
    monkeypatch.setattr(app_settings, "dataset_root", lambda: str(d / "khong_co_dataset"))
    client = A.app.test_client()

    def upload(name="data.csv", data=None):
        r = client.post("/api/upload", data={"file": (io.BytesIO(data or make_csv_bytes()), name)},
                        content_type="multipart/form-data")
        return r.get_json()

    yield {"A": A, "client": client, "calls": calls, "upload": upload, "dir": d}
    A.SESSION_STORE.clear()
