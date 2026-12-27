"""Tra nghĩa thuật ngữ trên Wikipedia, dùng phản hồi HTTP giả lập nên không cần mạng."""
import io
import json
import urllib.error

from core import term_lookup as tl


def _fake_urlopen(responses):
    def fake(req, timeout=None):
        url = req.full_url
        for key, body in responses.items():
            if key in url:
                if isinstance(body, Exception):
                    raise body
                return io.BytesIO(json.dumps(body).encode("utf-8"))
        return io.BytesIO(b'{"query": {"search": []}}')
    return fake


def test_define_uses_vietnamese_wikipedia(monkeypatch):
    tl._define_cached.cache_clear()
    monkeypatch.setattr(tl.urllib.request, "urlopen", _fake_urlopen({
        "vi.wikipedia.org/w/api.php": {"query": {"search": [{"title": "Buồng vang"}]}},
        "vi.wikipedia.org/api/rest_v1": {"extract": "Buồng vang là hiện tượng...",
                                          "content_urls": {"desktop": {"page": "https://vi.wikipedia.org/wiki/B"}}},
    }))
    r = tl.define("echo chamber U0012 1234567890")
    assert r["tom_tat"].startswith("Buồng vang") and r["nguon"][0]["url"].endswith("/B")
    assert "U0012" not in r["truy_van"] and "1234567890" not in r["truy_van"]


def test_define_falls_back_to_english_and_reports_missing(monkeypatch):
    tl._define_cached.cache_clear()
    monkeypatch.setattr(tl.urllib.request, "urlopen", _fake_urlopen({
        "en.wikipedia.org/w/api.php": {"query": {"search": [{"title": "Filter bubble"}]}},
        "en.wikipedia.org/api/rest_v1": {"extract": "A filter bubble is..."},
    }))
    assert tl.define("filter bubble")["provider"] == "wikipedia"
    tl._define_cached.cache_clear()
    monkeypatch.setattr(tl.urllib.request, "urlopen", _fake_urlopen({}))
    r = tl.define("không có gì")
    assert r["khong_co_ket_qua"] is True


def test_network_error_is_friendly(monkeypatch):
    tl._define_cached.cache_clear()
    monkeypatch.setattr(tl.urllib.request, "urlopen", _fake_urlopen({"wikipedia.org": urllib.error.URLError("offline")}))
    r = tl.define("homology")
    assert r["khong_co_ket_qua"] is True and "Không kết nối được Wikipedia" in r["thong_bao"]
