"""Sinh app/static/js/i18n_en.js từ app/i18n/en.tsv (tiếng Việt<TAB>English).

    python scripts/build_i18n.py

Chuỗi không có {n} → tra trọn câu. Chuỗi có {n} (giá trị chèn vào lúc chạy) → mẫu regex neo đầu/cuối;
{n} ở đầu/cuối chuỗi là tuỳ chọn (thường đứng sát một thẻ HTML/biểu tượng nên có thể rỗng).
Mẫu có quá ít chữ cố định (< 4 chữ cái) bị bỏ để không dịch nhầm dữ liệu.
"""
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TSV = os.path.join(ROOT, "app", "i18n", "en.tsv")
OUT = os.path.join(ROOT, "app", "static", "js", "i18n_en.js")
PH = re.compile(r"\{(\d+)\}")


def js_escape(s: str) -> str:
    return re.sub(r"[.*+?^${}()|\[\]\\/]", lambda m: "\\" + m.group(0), s)


VI_CHARS = "àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
NON_VI = "[^" + VI_CHARS + VI_CHARS.upper() + "]"
EDGE_L = re.compile(r"^[\s·•|,;:—–)\-]+")
EDGE_R = re.compile(r"[\s·•|,;—–(\-]+$")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def norm_key(s: str) -> str:
    return EDGE_R.sub("", EDGE_L.sub("", norm(s)))


def merge_adjacent(vi: str, en: str):
    """{2}{3}{4} liền nhau không tách được bằng regex → gộp thành một nhóm (nếu bản dịch cũng để liền, cùng thứ tự)."""
    for run in re.findall(r"(?:\{\d+\}){2,}", vi):
        if run not in en:
            return None
        first = PH.search(run).group(0)
        vi, en = vi.replace(run, first), en.replace(run, first)
    return vi, en


def build_pattern(vi: str, en: str, curated: bool = False):
    m = merge_adjacent(vi, en)
    if m is None:
        return None
    vi, en = m
    parts = PH.split(vi)
    fixed = [norm(p) if i % 2 == 0 else None for i, p in enumerate(parts)]
    letters = sum(len(re.findall(r"[^\W\d_]", p)) for p in fixed if p)
    symbols = sum(len(re.findall(r"[^\w\s]", p)) for p in fixed if p)
    short_vi = curated and letters < 4 and any(p and re.search("[" + VI_CHARS + "]", p, re.I) for p in fixed)
    if letters < 4 and not (letters >= 1 and symbols >= 2) and symbols < 3 and not short_vi:
        return None
    names = parts[1::2]
    order = {n: k for k, n in enumerate(names)}
    paren = any(p and ("(" in p or ")" in p) for p in fixed)
    any_ch = "[^()]" if paren else "."
    src = ""
    n_ph = len(names)
    for i, p in enumerate(parts):
        if i % 2 == 0:
            src += js_escape(p)
        else:
            k = order[p]
            first, last = (i == 1 and not parts[0].strip()), (i == len(parts) - 2 and not parts[-1].strip())
            src += "(.*?)" if (first or last) else f"({any_ch}+?)"
    src = re.sub(r"\s+", " ", src).strip()
    edge = NON_VI if short_vi else "." if (letters >= 8 or curated or symbols >= 2) else NON_VI
    if paren:
        edge = "[^()]" if edge == "." else NON_VI[:-1] + "()]"
    if n_ph and not parts[0].strip():
        src = re.sub(r"^\(\.\*\?\) ?", "(" + edge + "*? ?)", src)
    if n_ph and not parts[-1].strip():
        src = re.sub(r" ?\(\.\*\?\)$", "( ?" + edge + "*?)", src)
    en_out = PH.sub(lambda m: "{%d}" % order[m.group(1)] if m.group(1) in order else m.group(0), en)
    anchor = max((p for p in fixed if p), key=len, default="")
    return [src, en_out, anchor], letters


def main():
    exact, pats, ascii_keys = {}, [], {}
    lines = [(l, False) for l in open(TSV, encoding="utf-8")]
    manual = os.path.join(os.path.dirname(TSV), "en_manual.tsv")
    if os.path.exists(manual):
        lines += [(l, True) for l in open(manual, encoding="utf-8")]
    for line, curated in lines:
        line = line.rstrip("\n")
        if not line or line.startswith("#") or "\t" not in line:
            continue
        vi, en = line.split("\t", 1)
        vi, en = vi.strip(), en.strip()
        if not vi or not en:
            continue
        if PH.search(vi):
            r = build_pattern(norm_key(vi), EDGE_L.sub("", en).strip(), curated)
            if r:
                pats = [x for x in pats if x[0][0] != r[0][0]]
                pats.append(r)
        else:
            k = norm_key(vi)
            if k and (re.search("[" + VI_CHARS + "]", k, re.I) or curated) and k != en.strip():
                (exact if re.search("[" + VI_CHARS + "]", k, re.I) else ascii_keys)[k] = \
                    EDGE_R.sub("", EDGE_L.sub("", en.strip())) or en.strip()
    pats.sort(key=lambda r: -r[1])
    data = {"exact": exact, "pat": [p for p, _ in pats], "ascii": ascii_keys}
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("// Sinh tự động bởi scripts/build_i18n.py từ app/i18n/en.tsv — đừng sửa tay.\n")
        f.write("window.I18N_EN = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n")
    print(f"exact {len(exact)} | patterns {len(pats)} -> {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
