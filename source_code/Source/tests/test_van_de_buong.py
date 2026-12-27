"""Tách vấn đề cụ thể mà buồng đang bàn (core/chamber_profile.tach_van_de)."""
import numpy as np
import pandas as pd

from core import chamber_profile as cp


def _bai(mau: list, n: int, rng) -> list:
    them = ["today", "really", "people", "share this", "wake up", "please read", "new report", "so true"]
    return [f"{mau[rng.integers(len(mau))]} {them[rng.integers(len(them))]} {k}" for k in range(n)]


def _du_lieu():
    rng = np.random.default_rng(3)
    vac = ["vaccine causes autism in children", "the vaccine autism link is hidden", "doctors hide vaccine autism data"]
    bau = ["election fraud stolen ballots", "mail ballots election fraud everywhere", "stolen election fraud proof"]
    the_thao = ["great football match tonight", "the team won the league", "new coach for the football team"]
    trong = pd.DataFrame({"content": _bai(vac, 120, rng) + _bai(bau, 80, rng)})
    ngoai = pd.DataFrame({"content": _bai(the_thao, 300, rng)})
    return trong, ngoai


def test_tach_hai_van_de_va_bai_tieu_bieu():
    trong, ngoai = _du_lieu()
    vd = cp.tach_van_de(trong, ngoai)
    assert len(vd) >= 2
    ten = " | ".join(v["ten"] for v in vd)
    assert "autism" in ten or "vaccine" in ten
    assert "election" in ten or "fraud" in ten or "ballots" in ten
    assert vd[0]["ty_le"] >= vd[-1]["ty_le"]
    for v in vd:
        assert 0 < v["ty_le"] <= 1 and 1 <= len(v["bai_tieu_bieu"]) <= 3
        assert all(b["noi_dung"] for b in v["bai_tieu_bieu"])
    assert "football" not in ten


def test_bai_dang_lai_tinh_theo_so_lan():
    trong, ngoai = _du_lieu()
    trong = pd.concat([trong, pd.DataFrame({"content": ["election fraud stolen ballots in the county"] * 300})])
    vd = cp.tach_van_de(trong, ngoai)
    bau = [v for v in vd if "election" in v["ten"] or "fraud" in v["ten"] or "ballots" in v["ten"]]
    assert bau and bau[0]["bai_tieu_bieu"][0]["so_lan"] == 300 and vd[0] is bau[0]


def test_khong_du_noi_dung_thi_rong():
    assert cp.tach_van_de(pd.DataFrame({"source": ["a"] * 50}), pd.DataFrame()) == []
    assert cp.tach_van_de(pd.DataFrame({"content": ["ít bài"] * 10}), pd.DataFrame()) == []
    ma = pd.DataFrame({"content": [f"e{k}" for k in range(200)]})
    assert cp.tach_van_de(ma, pd.DataFrame()) == []


def test_tieng_viet_giu_tron_cum_tu():
    rng = np.random.default_rng(5)
    giap = ["4 con giáp đón vận may tháng này", "con giáp nào giàu sang nhất năm", "3 con giáp gặp quý nhân"]
    cung = ["cung hoàng đạo nào may mắn nhất tuần", "5 cung hoàng đạo hay u sầu", "cung hoàng đạo dễ rơi vào lưới tình"]
    them = ["hôm nay", "mọi người ơi", "xem ngay", "đọc đi"]
    tao = lambda mau, n: [f"{mau[rng.integers(3)]} {them[rng.integers(4)]} {k}" for k in range(n)]
    vd = cp.tach_van_de(pd.DataFrame({"content": tao(giap, 100) + tao(cung, 60)}),
                        pd.DataFrame({"content": [f"giá xăng hôm nay tăng mạnh {k}" for k in range(200)]}))
    ten = [v["ten"] for v in vd]
    assert any("con giáp" in t for t in ten) and any("cung hoàng đạo" in t for t in ten)
    assert all(len(c.split()) >= 2 for t in ten for c in t.split(" – "))
