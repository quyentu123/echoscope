"""Phần C.3: kho snapshot kết quả "AI phân tích chủ đề"."""
import gzip
import json

import pytest

from core import topic_analysis_store as tas

CFG = {"text_col": "content", "user_col": "source", "label_col": None, "sample_size": 40, "phuong_phap": "m"}


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(tas, "STORE_DIR", str(tmp_path / "ta"))
    f = tmp_path / "data.csv"
    f.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    return tmp_path, str(f)


def _result(n=2):
    return {"ok": True, "tong_so_dong_nguon": n, "tong_so_dong_phan_tich": n, "mo_hinh_chu_de": "m",
            "theo_chu_de": [{"chu_de": "X", "chi_tiet": [{"idx": 0, "noi_dung": "hi", "ban_dich": None}]}],
            "ket_qua_dong": [{"idx": 0, "chu_de": "X"}]}


def test_save_load_roundtrip(store):
    _, path = store
    aid = tas.save("f.csv", "goc.csv", _result(), {"text_col": "content"}, CFG, path=path, so_dong=2)
    result, ai_config, meta = tas.load(aid)
    assert result["analysis_id"] == aid and ai_config["analysis_id"] == aid
    assert {k: v for k, v in result.items() if k != "analysis_id"} == _result()
    assert meta["stored_filename"] == "f.csv" and meta["trang_thai"] == "con_hieu_luc"
    assert meta["cau_hinh"]["text_col"] == "content" and meta["dau_van_tay"]["so_dong"] == 2


def test_validate_detects_changed_file(store):
    _, path = store
    aid = tas.save("f.csv", "g", _result(), {}, CFG, path=path, so_dong=2)
    assert tas.validate(tas.get_meta(aid), path) == "con_hieu_luc"
    with open(path, "a", encoding="utf-8") as f:
        f.write("5,6\n")
    assert tas.validate(tas.get_meta(aid), path) == "file_doi"
    assert tas.get_meta(aid)["trang_thai"] == "file_doi"


def test_mark_filtered(store):
    _, path = store
    aid = tas.save("f.csv", "g", _result(), {}, CFG, path=path)
    tas.mark_filtered(aid, {"Giải trí"}, True, 300)
    m = tas.get_meta(aid)
    assert m["trang_thai"] == "da_loc" and m["da_loc"]["chu_de_da_chon"] == ["Giải trí"]
    assert m["da_loc"]["so_dong_sau_loc"] == 300
    assert tas.validate(m, path) == "da_loc"


def test_keep_three_per_file(store):
    _, path = store
    ids = [tas.save("f.csv", "g", _result(), {}, CFG, path=path) for _ in range(4)]
    left = [m["analysis_id"] for m in tas.list_for("f.csv")]
    assert len(left) == 3 and ids[0] not in left


def test_purge_keeps_one_per_file(store, monkeypatch):
    _, path = store
    a1 = tas.save("f.csv", "g", _result(), {}, CFG, path=path)
    a2 = tas.save("f.csv", "g", _result(), {}, CFG, path=path)
    b1 = tas.save("h.csv", "g", _result(), {}, CFG, path=path)
    monkeypatch.setattr(tas, "MAX_TOTAL_BYTES", 1)
    tas.purge()
    assert [m["analysis_id"] for m in tas.list_for("f.csv")] == [a2]
    assert [m["analysis_id"] for m in tas.list_for("h.csv")] == [b1]
    assert tas.load(a1) is None


def test_find_reusable(store):
    _, path = store
    aid = tas.save("f.csv", "g", _result(), {}, CFG, path=path, so_dong=2)
    assert tas.find_reusable("f.csv", CFG, path, 2)["analysis_id"] == aid
    assert tas.find_reusable("f.csv", {**CFG, "text_col": "title"}, path, 2) is None
    assert tas.find_reusable("f.csv", {**CFG, "phuong_phap": "khac"}, path, 2) is None
    assert tas.find_reusable("f.csv", CFG, path, 3) is None


def test_update_translations(store):
    _, path = store
    aid = tas.save("f.csv", "g", _result(), {}, CFG, path=path)
    r, _, _ = tas.load(aid)
    r["theo_chu_de"][0]["chi_tiet"][0]["ban_dich"] = "xin chào"
    tas.update_translations(aid, r)
    r2, _, meta = tas.load(aid)
    assert r2["theo_chu_de"][0]["chi_tiet"][0]["ban_dich"] == "xin chào" and meta["so_ban_dich"] == 1


def test_delete_for_file(store):
    _, path = store
    tas.save("f.csv", "g", _result(), {}, CFG, path=path)
    keep = tas.save("h.csv", "g", _result(), {}, CFG, path=path)
    assert tas.delete_for_file("f.csv") == 1
    idx = json.load(open(tas._index_path(), encoding="utf-8"))
    assert list(idx["muc"]) == [keep]


def test_corrupt_snapshot_is_skipped(store):
    _, path = store
    aid = tas.save("f.csv", "g", _result(), {}, CFG, path=path)
    raw = open(tas._blob_path(aid), "rb").read()
    open(tas._blob_path(aid), "wb").write(raw[: len(raw) // 2])
    assert tas.load(aid) is None
    assert tas.list_for("f.csv") == []
