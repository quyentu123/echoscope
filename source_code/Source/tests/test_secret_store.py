"""Kho key mã hoá (secret_store + app_settings): không bao giờ lưu/trả key dạng chữ thường."""
import json

import pytest

from core import app_settings as aps
from core import secret_store as ss

FAKE = "AIzaFAKE_test_key_1234567890"


@pytest.fixture
def store(tmp_path, monkeypatch):
    for e in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_FACTCHECK_API_KEY"):
        monkeypatch.delenv(e, raising=False)
    monkeypatch.setattr(ss, "SECRETS_PATH", str(tmp_path / "secrets.enc"))
    monkeypatch.setattr(ss, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(ss, "_cache", None)
    monkeypatch.setattr(aps, "SETTINGS_PATH", str(tmp_path / "app_settings.json"))
    monkeypatch.setattr(aps, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(aps, "_migrated", False)
    return tmp_path


def test_migrate_plaintext_then_reload(store):
    (store / "app_settings.json").write_text(json.dumps({"gemini_api_key": FAKE, "dataset_root": "C:/d"}), encoding="utf-8")
    assert aps.migrate_secrets() == ["gemini_api_key"]
    settings = (store / "app_settings.json").read_text(encoding="utf-8")
    assert FAKE not in settings and "dataset_root" in settings
    assert FAKE not in (store / "secrets.enc").read_text(encoding="utf-8")
    ss._cache = None
    assert aps.gemini_api_key() == FAKE
    assert aps.key_source("gemini_api_key") == "file_ma_hoa"


def test_save_replace_delete(store):
    aps.save({"gemini_api_key": FAKE, "gemini_model": "m"})
    assert aps.gemini_api_key() == FAKE
    assert "gemini_api_key" not in aps.load()
    assert FAKE not in (store / "app_settings.json").read_text(encoding="utf-8")
    aps.save({"gemini_api_key": None})
    assert aps.gemini_api_key() == "" and aps.key_source("gemini_api_key") is None


def test_env_takes_priority(store, monkeypatch):
    aps.save({"gemini_api_key": FAKE})
    monkeypatch.setenv("GEMINI_API_KEY", "ENVKEY")
    assert aps.gemini_api_key() == "ENVKEY" and aps.key_source("gemini_api_key") == "bien_moi_truong"


def test_corrupt_file_does_not_crash(store):
    aps.save({"gemini_api_key": FAKE})
    d = json.loads((store / "secrets.enc").read_text(encoding="utf-8"))
    d["muc"]["gemini_api_key"] = "AAAAAAAA"
    (store / "secrets.enc").write_text(json.dumps(d), encoding="utf-8")
    ss._cache = None
    assert aps.gemini_api_key() == ""


def test_settings_api_never_returns_key(store, monkeypatch):
    import app as A
    monkeypatch.setenv("ECHOSCOPE_CHU_MAY", "1")
    aps.save({"gemini_api_key": FAKE})
    r = A.app.test_client().get("/api/settings")
    body = r.get_data(as_text=True)
    assert r.status_code == 200 and r.get_json()["co_key"] is True
    assert FAKE not in body and FAKE[:4] + "…" not in body and FAKE[-4:] not in body
