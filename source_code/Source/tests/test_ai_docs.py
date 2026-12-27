"""Trang Thông tin AI: mục Thuật ngữ (gộp một) và mục Các thuật toán (cách hoạt động, phép tính, trích dẫn)."""
from core import ai_docs as d
from core import glossary as g

from app_env import app_env


def test_thuat_ngu_gop_mot_va_co_loi_buong():
    terms = d.glossary_payload(g.GLOSSARY, [{"en": "x", "vi": "y", "giai_thich": "z"}])
    names = {t["vi"] for t in terms}
    assert {"Lõi buồng", "Rìa buồng", "Bong bóng cá nhân", "Đứng cạnh buồng"} <= names
    nhom = {n["id"] for n in d.NHOM_THUAT_NGU}
    assert all(t["nhom"] in nhom and t["giai_thich"] for t in terms)
    assert all(t["giai_thich_en"] for t in terms if t["goc"] != "nguoi_dung")
    assert [t for t in terms if t["goc"] == "nguoi_dung"][0]["nhom"] == "nguoi_dung"
    assert not {"mlp", "susceptibility"} & {t["en"] for t in g.GLOSSARY}


def test_thuat_toan_co_du_phan_va_trich_dan_hop_le():
    p = d.docs_payload()
    so = [r["so"] for r in p["tai_lieu"]]
    assert so == list(range(1, len(so) + 1)) and all(r["text"] and r["url"].startswith("http") for r in p["tai_lieu"])
    nhom = {n["id"] for n in p["nhom"]}
    ids = [a["id"] for a in p["thuat_toan"]]
    assert len(ids) == len(set(ids))
    for a in p["thuat_toan"]:
        assert a["nhom"] in nhom
        assert a["ten"]["vi"] and a["ten"]["en"] and a["dung_o"]["vi"] and a["dung_o"]["en"]
        assert a["cach"]["vi"] and len(a["cach"]["vi"]) == len(a["cach"]["en"])
        assert all(c["f"] for c in a["cong_thuc"]) and all(n in so for n in a["nguon"])
    assert set(d.REFERENCES) == {r["ma"] for r in p["tai_lieu"]}
    blob = str(p) + str(d.APP_TERMS)
    assert "kéo-thả" not in blob and "what-if" not in blob.lower()


def test_api(app_env):
    c = app_env["client"]
    r = c.get("/api/glossary").get_json()
    assert r["ok"] and any(t["vi"] == "Lõi buồng" for t in r["thuat_ngu"]) and r["nhom"]
    r = c.get("/api/ai_docs").get_json()
    assert r["ok"] and len(r["thuat_toan"]) >= 25 and r["tai_lieu"]
    assert c.post("/api/simulate_node_move", json={"node_id": "U0001"}).status_code == 404
    assert c.post("/api/whatif_rank", json={"node_id": "U0001"}).status_code == 404
    html = c.get("/thong-tin-ai").get_data(as_text=True)
    assert 'id="glossary-card"' in html and 'id="algo-card"' in html and "kéo-thả" not in html
    for page in ("/graph", "/analyze"):
        html = c.get(page).get_data(as_text=True)
        assert "whatif" not in html and "sang buồng khác" not in html
