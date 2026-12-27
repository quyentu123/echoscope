"""
explain_text.py
===============
Tạo câu giải thích cho người dùng và buồng từ các mẫu cố định.

Câu chỉ nêu điều dữ liệu cho thấy, có số và mẫu số đi kèm, tránh từ gây lo sợ.
"""

from __future__ import annotations


def fmt_ty_le(x) -> str:
    """0.8 → "0,80"."""
    return f"{float(x):.2f}".replace(".", ",")


def fmt_phan_tram(x) -> str:
    """0.873 → "87%"."""
    return f"{int(round(float(x) * 100))}%"


def _phe_text(loai_phe, phe) -> str | None:
    if phe is None:
        return None
    if loai_phe == "label":
        return {"fake": "tin giả", "real": "tin thật"}.get(str(phe), str(phe))
    if loai_phe == "stance":
        return f"lập trường {phe}"
    return str(phe)


def _s1(c: dict) -> str:
    h, cid, nhan = c.get("hien_thi"), c.get("community_id"), c.get("nhan")
    if nhan == "loi":
        return f"{h} là lõi của buồng #{cid} (mức nguy cơ cao)."
    if nhan == "ria":
        return f"{h} ở rìa buồng #{cid} (mức nguy cơ trung bình)."
    if nhan == "bong_bong":
        return f"{h} tự cô lập dù nhóm #{cid} không khép kín (mức nguy cơ trung bình)."
    if nhan == "canh_buong":
        return (f"{h} đứng cạnh buồng (mức nguy cơ trung bình): {c.get('n_hang_xom_loi', 0)}/"
                f"{c.get('n_hang_xom', 0)} người họ tương tác thuộc lõi buồng.")
    if nhan == "ngoai":
        return f"{h} không thuộc buồng (mức nguy cơ thấp)."
    return f"Chưa đủ dữ liệu để đánh giá {h}: chỉ có {c.get('n_tuong_tac', 0)} tương tác trong bộ dữ liệu."


def _s2(c: dict) -> str | None:
    n = c.get("n_tuong_tac")
    phe = _phe_text(c.get("loai_phe"), c.get("phe_chu")) if c.get("n_phe_chu") else None
    cd = c.get("chu_de_chinh") if c.get("n_chu_de_chinh") else None
    if phe and cd:
        return f"Trong {n} tương tác quan sát được, {c['n_chu_de_chinh']} là về {cd} và {c['n_phe_chu']} thuộc {phe}."
    if phe:
        return f"Trong {n} tương tác quan sát được, {c['n_phe_chu']} thuộc {phe}."
    if cd:
        return f"Trong {n} tương tác quan sát được, {c['n_chu_de_chinh']} là về {cd}."
    return None


def _s3(c: dict) -> str | None:
    cands = [(k, c.get(k)) for k in ("P2", "P3", "P4") if c.get(k) is not None]
    if not cands:
        return None
    best = max(v for _, v in cands)
    if best < 0.7:
        return None
    key = next(k for k, v in cands if v == best)
    if key == "P2":
        if c.get("P2_co_lap_cau_truc"):
            return (f"Người này không có đường nào tới cộng đồng khác trong {c.get('ban_kinh', 2)} bước "
                    f"(cô lập do cấu trúc mạng).")
        return (f"Người này không lấy tin từ {c.get('P2_n_bo_qua', 0)} cộng đồng lân cận dù có đường tới họ "
                f"(cô lập cộng đồng khác {fmt_ty_le(c['P2'])}).")
    if key == "P3":
        return (f"Chỉ {c.get('n_trai', 0)}/{c.get('n_phe_tong', 0)} tương tác thuộc phe trái chiều "
                f"(cô lập tin trái chiều {fmt_ty_le(c['P3'])}).")
    return f"Các tương tác chỉ xoay quanh {c.get('n_chu_de', 0)} chủ đề (cô lập chủ đề {fmt_ty_le(c['P4'])})."


def _s3_ngoai(c: dict) -> str | None:
    n_cd = c.get("n_cd_thuc_te")
    if n_cd is None:
        return None
    tl = c.get("ty_le_trai")
    if tl is None:
        return f"Người này nhận tin từ {n_cd} cộng đồng khác nhau."
    return f"Người này nhận tin từ {n_cd} cộng đồng khác nhau, {fmt_phan_tram(tl)} tương tác thuộc phe trái chiều."


def _s4(c: dict) -> str | None:
    h, chuoi, n_vong = c.get("hien_thi"), c.get("chuoi"), c.get("n_vong") or 0
    if chuoi and n_vong > 0:
        return (f"Tin tới {h} theo đường {chuoi}, và quay vòng qua {n_vong} vòng khép kín, "
                f"lặp lại tối thiểu {c.get('min_lap')} lần.")
    if chuoi:
        return f"Tin tới {h} theo đường {chuoi}."
    if n_vong > 0:
        return f"{h} nằm trên {n_vong} vòng khép kín, lặp lại tối thiểu {c.get('min_lap')} lần."
    if c.get("nhan") == "ngoai":
        return "Người này không nằm trên vòng thông tin nào."
    return None


def compose_user_summary(ctx: dict) -> dict:
    """{"tieu_de": S1, "cau": [S2..S4], "van_ban": nối bằng dấu cách}."""
    s1 = _s1(ctx)
    cau = []
    if ctx.get("nhan") != "thieu_du_lieu":
        s3 = _s3_ngoai(ctx) if ctx.get("nhan") == "ngoai" else _s3(ctx)
        cau = [x for x in (_s2(ctx), s3, _s4(ctx)) if x]
    return {"tieu_de": s1, "cau": cau, "van_ban": " ".join([s1] + cau)}


def compose_chamber_summary(profile: dict) -> str:
    loai = profile.get("loai_buong")
    phe = (profile.get("phe_chi_phoi") or {}).get("phe")
    phe_text = {"buong_tin_gia": "tin giả", "buong_tin_that": "tin thật"}.get(loai)
    if loai == "buong_quan_diem":
        phe_text = f"quan điểm {phe}"
    phe_text = phe_text or "nội dung"
    cds = profile.get("chu_de_chinh") or []
    ve = f" về {cds[0]['ten']} ({fmt_phan_tram(cds[0]['ty_le'])})" if cds else ""
    tk = profile.get("tu_khoa") or []
    vd = profile.get("van_de") or []
    tk_text = f", xoay quanh “{vd[0]['ten']}”" if vd else (f", xoay quanh {', '.join(tk[:3])}" if tk else "")
    ten = "buồng" if profile.get("la_echo_chamber", True) else "cộng đồng"
    return (f"Trong các tương tác quan sát được, {ten} #{profile.get('community_id')} chủ yếu lan truyền "
            f"{phe_text}{ve}{tk_text}.")
