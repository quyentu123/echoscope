"""Chạy bộ kiểm chứng.

Ví dụ:
    python scripts/run_validation.py --exp E1,E2 --seed 7
    python scripts/run_validation.py --exp E1,E2,E3,E4,E5 --seed 7 --nhanh
    python scripts/run_validation.py --exp E4,E5,E6,E7,E8 --khong-dong-bang
    python scripts/run_validation.py --exp E9 --nhanh      # so sánh với phương pháp trong nghiên cứu

E1 đóng băng tham số đã chọn vào data/echo_params.json (dùng --khong-dong-bang để bỏ qua).
Kết quả: data/validation/<run_id>/.
"""

import argparse
import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app"))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Bộ kiểm chứng phát hiện buồng âm vang")
    ap.add_argument("--exp", default="E1,E2,E3,E4,E5", help="Danh sách thí nghiệm, vd E1,E2")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--nhanh", action="store_true", help="Ít seed / ít mẫu null (cho CI)")
    ap.add_argument("--root", default=r"C:\dataset_echochamber", help="Thư mục dữ liệu thật")
    ap.add_argument("--out", default=None, help="Thư mục đầu ra (mặc định data/validation)")
    ap.add_argument("--khong-dong-bang", action="store_true", help="Không ghi tham số E1 vào data/echo_params.json")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    from core.validation import runner
    exps = [e.strip().upper() for e in a.exp.split(",") if e.strip()]
    return runner.run(exps, seed=a.seed, nhanh=a.nhanh, root=a.root, out_root=a.out,
                      dong_bang=not a.khong_dong_bang, workers=a.workers)


if __name__ == "__main__":
    main()
