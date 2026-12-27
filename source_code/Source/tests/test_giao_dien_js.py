"""Mã JavaScript trong mọi trang phải hợp lệ cú pháp (một chuỗi xuống dòng sai từng làm hỏng toàn bộ trang Nạp dữ liệu),
và bộ dịch tiếng Anh xử lý đúng vài trường hợp dễ sai (số kiểu Việt, không dịch từng chữ rời)."""
import glob
import json
import os
import re
import shutil
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="cần Node.js để kiểm tra cú pháp JavaScript")


@pytest.mark.parametrize("path", sorted(glob.glob(os.path.join(ROOT, "app", "templates", "*.html"))),
                         ids=os.path.basename)
def test_template_inline_js_parses(path, tmp_path):
    html = open(path, encoding="utf-8").read()
    js = "\n".join(re.findall(r"<script>(.*?)</script>", html, re.S))
    js = re.sub(r"\{\{.*?\}\}", "0", js)
    js = re.sub(r"\{%.*?%\}", "", js)
    f = tmp_path / "page.js"
    f.write_text(js, encoding="utf-8")
    r = subprocess.run([NODE, "--check", str(f)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[:800]


@pytest.mark.parametrize("name", ["app.js", "i18n.js", "i18n_en.js"])
def test_static_js_parses(name):
    r = subprocess.run([NODE, "--check", os.path.join(ROOT, "app", "static", "js", name)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[:800]


def _translate(strings):
    js_dir = os.path.join(ROOT, "app", "static", "js").replace("\\", "/")
    script = f"""
const fs = require("fs");
global.window = global;
global.document = {{ documentElement: {{ dataset: {{ lang: "en" }} }}, addEventListener() {{}}, createTreeWalker() {{}} }};
global.MutationObserver = class {{ observe() {{}} }};
global.alert = global.confirm = global.prompt = () => {{}};
eval(fs.readFileSync("{js_dir}/i18n_en.js", "utf8"));
eval(fs.readFileSync("{js_dir}/i18n.js", "utf8"));
const inp = JSON.parse(fs.readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(inp.map(s => window.t(s))));
"""
    r = subprocess.run([NODE, "-e", script], input=json.dumps(strings), capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr[:800]
    return json.loads(r.stdout)


def test_english_numbers_and_no_word_salad():
    out = _translate([
        "Ở S1, M2 có F1 0,998 thấp hơn CIN (1), MPR (1).",
        "Mô phỏng 20,000 người dùng thường mất vài giây; bước dựng bộ dữ liệu chạy cả quy trình phân tích phát hiện nên mất khoảng 1 phút. x",
        "Có thật.",
    ])
    assert out[0] == "In S1, M2's F1 0.998 is lower than CIN (1), MPR (1)."
    assert "20,000 users" in out[1]
    assert out[2] == "Có thật."
