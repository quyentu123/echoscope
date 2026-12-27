"""Chạy thử E1 chế độ nhanh: tạo đủ file đầu ra; cùng seed ra cùng số."""

import json
import os

from core.validation import runner


def test_e1_quick(tmp_path):
    out = runner.run(["E1"], seed=3, nhanh=True, out_root=str(tmp_path), dong_bang=False, workers=1,
                     log=lambda *_: None)
    for f in ("config.json", "results.json", "report.md", os.path.join("tables", "e1_grid.csv")):
        assert os.path.isfile(os.path.join(out, f)), f
    res = json.load(open(os.path.join(out, "results.json"), encoding="utf-8"))
    assert "chon" in res["e1"]
    out2 = runner.run(["E1"], seed=3, nhanh=True, out_root=str(tmp_path / "b"), dong_bang=False, workers=1,
                      log=lambda *_: None)
    res2 = json.load(open(os.path.join(out2, "results.json"), encoding="utf-8"))
    assert res["e1"] == res2["e1"]
    assert runner.latest_run(str(tmp_path)) is not None
