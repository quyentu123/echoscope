"""
sim_builder.py
==============
Tạo dữ liệu mô phỏng theo 5 bước:

  1. Gộp các nguồn đã chọn
  2. Chẩn đoán ban đầu (dataset_simulator.diagnose)
  3. Vá theo bậc (sim_patcher.run_patch_ladder)
  4. Kiểm chứng cuối: lưu file, nạp lại từ đĩa, chạy phân tích, lập minh chứng và phản chứng (sim_evidence)
  5. Lưu hồ sơ (sim_manifest)

Không phụ thuộc Flask: app.py truyền vào `final_fn(df) -> out` và đường dẫn lưu.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone

import pandas as pd

from . import column_mapper as cm
from . import data_loader as dl
from . import dataset_simulator as dsim
from . import pipeline_core as pcore
from . import sim_evidence as sev
from . import sim_manifest as sman
from . import sim_patcher as spat
from . import user_codec as ucodec

STEPS = ["Gộp nguồn đã chọn", "Chẩn đoán ban đầu", "Vá theo bậc", "Kiểm chứng cuối", "Lưu hồ sơ"]
SIM_PARAM_KEYS = ("muc_tieu_buong", "che_do_va", "ty_le_va_toi_da", "so_ung_vien",
                  "kich_thuoc_ung_vien_min", "kich_thuoc_ung_vien_max")
DEDUP_KEYS = ["source", "target", "relation", "event_id"]


def merge(parts: list) -> tuple[pd.DataFrame, int]:
    df = pd.concat(parts, ignore_index=True)
    for c in dsim.PROVENANCE_COLS:
        if c not in df.columns:
            df[c] = None
    df["loai_dong"] = df["loai_dong"].fillna("goc")
    df = dl.load_dataframe(df, "social")
    n0 = len(df)
    df = df.drop_duplicates(subset=DEDUP_KEYS).reset_index(drop=True)
    return df, int(n0 - len(df))


SYNTH_VARIANTS = [("planted", 33, None, 7), ("s1", 25, 0.10, 7), ("planted", 25, None, 11), ("s1", 25, 0.15, 11),
                  ("planted", 40, None, 13), ("s1", 30, 0.12, 13)]


def synth_rows(n_buong: int, seed: int, ma: str, variant: int = 0) -> pd.DataFrame | None:
    """B5: buồng tổng hợp (người dùng tiền tố syn:) — dữ liệu sinh hoàn toàn. None khi hết cấu hình để thử."""
    if variant >= len(SYNTH_VARIANTS):
        return None
    kind, size, dens, ds = SYNTH_VARIANTS[variant]
    n = max(1, int(n_buong))
    if kind == "planted":
        d = dsim.generate_planted(n_communities=2 * n + 1, users_per_community=size, echo_ratio=n / (2 * n + 1),
                                  seed=seed + ds)
    else:
        from .validation import scenarios as scen
        try:
            d = scen.generate("S1", seed + ds, n_buong=n, kich_thuoc=size, mat_do_trong=dens, n_nen=150).df
        except scen.ScenarioInvariantError:
            return synth_rows(n_buong, seed, ma, variant + 1)
        d = d[[c for c in ("source", "target", "relation", "event_id", "label") if c in d.columns]]
    out = dsim._finish(d.copy(), "syn", "Dữ liệu tổng hợp có buồng cấy sẵn", "Buồng cấy mô phỏng", "synthetic",
                       f"(sinh tự động — B5, cấu hình {variant + 1})", loai_dong="tong_hop")
    out["ma_thao_tac"] = ma
    return out


def composition(df: pd.DataFrame) -> list[dict]:
    """Bảng thành phần: mỗi (nguồn, loại dòng) bao nhiêu dòng / người / sự kiện / % tin giả, file gốc."""
    rows = []
    for (key, loai), g in df.groupby([df["nguon_key"].fillna("khong_ro"), df["loai_dong"].fillna("goc")], sort=True):
        files = sorted({str(f) for f in g["nguon_file"].dropna().unique()})[:5]
        rows.append({"nguon_key": key, "loai_dong": loai, "so_dong": int(len(g)),
                     "so_nguoi": int(len(set(g["source"]) | set(g["target"]))),
                     "so_su_kien": int(g["event_id"].nunique()),
                     "ty_le_fake": round(float((g["label"] == "fake").mean()) * 100, 1), "nguon_file": files})
    return rows


def run_build(df: pd.DataFrame, params: dict, seed: int, root: str, save_path: str, final_fn,
              on_step=None, on_detail=None, chosen: list | None = None, allow_borrow: bool = True) -> dict:
    """-> {"df": df_nap_lai, "manifest": hồ sơ, "extra": các dòng muon/va/tong_hop, "out": kết quả pipeline cuối}."""
    step = on_step or (lambda i: None)
    detail = on_detail or (lambda t: None)
    p_headless = {k: v for k, v in params.items()}

    first = {}

    def run(d):
        if "out" in first and first.get("df") is d:
            return first.pop("out")
        return pcore.run_headless(d, p_headless, seed=seed, profiles=False)

    step(1)
    out0 = pcore.run_headless(df, p_headless, seed=seed, profiles=False)
    chan_doan = dsim.diagnose(df, out0)
    first.update(out=out0, df=df)

    step(2)
    borrow = (lambda d, o: dsim.borrow_real_data(root, d, p_headless, seed, on_detail=detail)) if allow_borrow else None
    synth = lambda n, s, k=0: synth_rows(n, s, "B5-001", variant=k)
    df_final, cac_buoc, canh_bao, bien_dong, them, _ = spat.run_patch_ladder(
        df, params, seed, run, on_detail=detail, borrow_fn=borrow, synth_fn=synth)
    for c in dsim.PROVENANCE_COLS:
        if c not in df_final.columns:
            df_final[c] = None
    df_final["loai_dong"] = df_final["loai_dong"].fillna("goc")

    step(3)
    df_final.to_csv(save_path, index=False)
    df_reload = dl.load_dataframe(cm.read_raw(save_path), "social")
    detail("Chạy phân tích trên tệp vừa lưu…")
    out = final_fn(df_reload)
    code_map = ucodec.build_code_map(df_reload, "social")
    detail("Tính minh chứng & phản chứng bỏ vá…")
    buong = sev.chamber_records(out, df_reload, code_map, params)

    step(4)
    loai = df_reload["loai_dong"].fillna("goc") if "loai_dong" in df_reload.columns else pd.Series(["goc"] * len(df_reload))
    so_dong_them = {k: int((loai == k).sum()) for k in ("muon", "va", "tong_hop")}
    target = int(params.get("muc_tieu_buong", 1))
    n_buong = len(buong)
    th = out["thresholds"]
    if target and n_buong < target and not any("Chưa đạt mục tiêu" in c for c in canh_bao):
        canh_bao.append(f"Chưa đạt mục tiêu {target} buồng (có {n_buong}) sau kiểm chứng cuối.")
    if not n_buong:
        canh_bao.append("Bộ dữ liệu kết quả không có buồng âm vang nào: "
                        + ("; ".join(x.rstrip(". ") for x in chan_doan["ly_do_chinh"]) or "không cộng đồng nào đạt đủ điều kiện") + ".")
    nguon_chon = []
    goc = df_reload[loai == "goc"] if len(df_reload) else df_reload
    for key, g in goc.groupby(goc["nguon_key"].fillna("khong_ro"), sort=True):
        c = next((x for x in (chosen or []) if (x.get("nguon_key") or x.get("key")) == key), {})
        nguon_chon.append({"nguon_key": key, "ten": str(g["nguon_dataset"].iloc[0]),
                           "nguon_file": sorted({str(f) for f in g["nguon_file"].dropna().unique()})[:5],
                           "so_dong": int(len(g)), "so_nguoi": int(len(set(g["source"]) | set(g["target"]))),
                           "chu_de_con": ((c.get("opts") or {}).get("topics") or [])})
    manifest = {
        "phien_ban": 1, "tao_luc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seed": seed,
        "tham_so": {**{k: params.get(k) for k in SIM_PARAM_KEYS}, "phan_vi": params.get("phan_vi"),
                    "bien_the_homology": params.get("bien_the_homology"),
                    "che_do_phat_hien": params.get("che_do_phat_hien")},
        "nguon_chon": nguon_chon, "nguon_tu_them": them, "thanh_phan": composition(df_reload),
        "chan_doan_ban_dau": chan_doan, "cac_buoc": cac_buoc, "bien_dong_nguong": bien_dong,
        "ket_qua": {"so_buong": n_buong, "dat_muc_tieu": n_buong >= target if target else True,
                    "nguong_cuoi": {k: th.get(k) for k in ("alpha", "beta", "gamma_scc", "gamma", "delta", "delta_stance",
                                                         "tieu_chi_5") if k in th},
                    "buong": buong},
        "canh_bao": canh_bao, "so_dong_them": so_dong_them,
        "so_canh_va": so_dong_them["va"],
        "ty_le_canh_va_dataset": round(so_dong_them["va"] / len(df_reload), 4) if len(df_reload) else 0.0,
        "hash_du_lieu": sman.file_hash(save_path),
    }
    extra = df_reload[loai != "goc"].copy()
    return {"df": df_reload, "manifest": manifest, "extra": extra, "out": out}


def one_line(manifest: dict) -> str:
    """"Tạo 1 buồng: 0 tự nhiên · 1 nhờ vá · 0 tổng hợp. Đã vá 18 cạnh (0,9% dataset).\""""
    c = Counter(b["phan_loai"] for b in manifest["ket_qua"]["buong"])
    pct = str(round(manifest.get("ty_le_canh_va_dataset", 0) * 100, 1)).replace(".", ",")
    return (f"Tạo {manifest['ket_qua']['so_buong']} buồng: {c['tu_nhien']} tự nhiên · {c['nho_va']} nhờ vá · "
            f"{c['tong_hop']} tổng hợp. Đã vá {manifest.get('so_canh_va', 0)} cạnh ({pct}% bộ dữ liệu).")
