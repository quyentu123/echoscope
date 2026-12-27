"""Chấm bộ phát hiện buồng trên "Mạng xã hội mô phỏng".

Cách dùng (từ thư mục gốc dự án):
    python scripts/eval_social_world.py                       # cấu hình chuẩn, seed 42
    python scripts/eval_social_world.py '{"n_users":5000,"n_communities":30,"n_chambers":3,"junk_posts":600}'
    python scripts/eval_social_world.py '{"_seed":7}' M2,M2_bo_P5 ket_qua

Tham số 1: JSON tham số mô phỏng (khoá "_seed" = seed). Tham số 2: các chế độ phát hiện, ngăn bởi dấu phẩy.
Tham số 3: tên file kết quả (ghi ra eval_<ten>.json trong thư mục hiện tại).
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app"))
import pandas as pd

from core import pipeline_core as pc, real_post_sim as r, social_world_sim as sw

params = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
SEED = int(params.pop("_seed", 42))
modes = (sys.argv[2] if len(sys.argv) > 2 else "M2,M2_bo_P5").split(",")
name = sys.argv[3] if len(sys.argv) > 3 else "social_world"

t = time.time()
res = sw.simulate(r.load_posts(), params, seed=SEED)
rep, df = res["report"], res["df"]
o = {"params": params, "seed": SEED, "sim_s": round(time.time() - t, 1), "rows": len(df), "events": rep["so_su_kien"],
     "follow": rep["so_canh_theo_doi"], "actions": rep["theo_hanh_dong"], "gt_chambers": rep["so_buong_dap_an"],
     "modes": {}}
truth = {x["cong_dong"]: x for x in rep["dap_an_buong"]}
nodes = pd.DataFrame(rep["nut"])
for mode in modes:
    t = time.time()
    out = pc.run_headless(df, {"che_do_phat_hien": mode}, seed=SEED)
    nodes["lv"] = nodes.id.map(out["partition"])
    cls = out["classification"]
    members = {c: set(nodes[nodes.lv == c].id) for c in cls}
    per = []
    for g in sorted(k for k, x in truth.items() if x["la_buong"]):
        mem = set(nodes[nodes.cong_dong == g].id)
        best, jac = max(((c, len(mem & m) / len(mem | m)) for c, m in members.items()), key=lambda x: x[1])
        cl = cls[best]
        per.append({"buong": g, "chu_de": truth[g]["chu_de_loi"], "so_nguoi": len(mem), "louvain": best,
                    "thiet_ke": bool(truth[g]["buong_thiet_ke"]), "kieu": truth[g].get("kieu"),
                    "jaccard": round(jac, 2), "tim_thay": bool(cl["la_echo_chamber"]),
                    "dieu_kien": {k: bool(v) for k, v in cl["chi_tiet_dieu_kien"].items()},
                    "betti_1": cl["betti_1"], "betti_1_xap_xi": cl["betti_1_xap_xi"],
                    "ty_le_thanh_vien_dat": cl.get("ty_le_thanh_vien_dat")})
    matched = {p["louvain"] for p in per if p["jaccard"] >= 0.3}
    echo = [c for c, v in cls.items() if v["la_echo_chamber"]]
    o["modes"][mode] = {"pipe_s": round(time.time() - t, 1), "so_cong_dong": len(cls),
                        "so_buong_phat_hien": len(echo), "buong_dap_an_tim_thay": sum(p["tim_thay"] for p in per),
                        "bao_nham": len(set(echo) - matched),
                        "tu_hinh_thanh": sum(1 for p in per if not p["thiet_ke"]),
                        "tu_hinh_thanh_tim_thay": sum(1 for p in per if not p["thiet_ke"] and p["tim_thay"]),
                        "nguong": out["thresholds"], "chi_tiet": per}
    print(mode, {k: v for k, v in o["modes"][mode].items() if k not in ("chi_tiet", "nguong")})
with open(f"eval_{name}.json", "w", encoding="utf-8") as f:
    json.dump(o, f, ensure_ascii=False, indent=1, default=str)
print("Đã ghi", f"eval_{name}.json")
