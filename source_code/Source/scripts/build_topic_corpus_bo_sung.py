"""
Tạo kho nhãn chủ đề bổ sung (data/ml_topic_corpus_bo_sung.jsonl) từ các bộ có sẵn trong thư mục dataset.

Kho gốc là tin báo chí nên mô hình nhận kém với tweet, tin đồn COVID-19 và phát ngôn chính trị. Các bộ dưới đây có chủ đề
biết trước theo nguồn, dùng làm nhãn thật.

Chỉ lấy một nửa mỗi nguồn (chia theo mã băm nội dung), nửa còn lại dành cho kiểm thử.

Chạy: python scripts/build_topic_corpus_bo_sung.py [thư_mục_dataset]
Sau đó mô hình chủ đề tự huấn luyện lại ở lần phân loại kế tiếp (xem topic_benchmark.get_supervised_model).
"""
from __future__ import annotations
import csv, hashlib, json, os, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "data", "ml_topic_corpus_bo_sung.jsonl")
CT, KT, GT, SK, KH, GD, TT, PL, MT = ("Chính trị - Xã hội", "Kinh tế", "Giải trí", "Sức khoẻ - Y tế", "Khoa học - Công nghệ",
                                      "Giáo dục", "Thể thao", "Pháp luật - An ninh", "Môi trường - Thiên tai")
MAX_MOI_NGUON = 2500

LIAR_MAP = {
    **{k: KT for k in ("economy", "taxes", "jobs", "federal-budget", "state-budget", "budget", "deficit", "income", "debt", "trade", "wealth", "small-business", "corporations", "financial-regulation", "housing", "stimulus", "bankruptcy", "gas-prices", "labor", "workers", "unions", "pensions", "retirement", "social-security", "poverty", "state-finances", "county-budget", "city-budget", "tourism", "transportation", "infrastructure")},
    **{k: SK for k in ("health-care", "medicare", "medicaid", "public-health", "abortion", "drugs", "ebola", "disability", "autism", "food-safety", "nutrition", "obesity", "smoking")},
    **{k: GD for k in ("education",)},
    **{k: PL for k in ("crime", "criminal-justice", "guns", "legal-issues", "terrorism", "homeland-security", "supreme-court", "public-safety", "marijuana", "ethics", "death-penalty", "weapons")},
    **{k: MT for k in ("environment", "energy", "climate-change", "natural-disasters", "water", "weather", "cap-and-trade", "oil-spill", "animals", "agriculture")},
    **{k: CT for k in ("elections", "candidates-biography", "immigration", "foreign-policy", "military", "congress", "campaign-finance", "voting-record", "history", "government-regulation", "civil-rights", "gays-and-lesbians", "religion", "women", "families", "children", "message-machine", "message-machine-2012", "message-machine-2014", "bipartisanship", "congressional-rules", "redistricting", "veterans", "iraq", "afghanistan", "israel", "china", "nuclear", "patriotism", "polls", "public-service", "debates", "states", "legislature", "government-efficiency", "transparency", "privacy", "diversity", "welfare", "city-government", "county-government", "florida", "census", "population", "human-rights", "marriage", "sexuality", "hunger", "homeless", "pundits", "campaign-advertising", "occupy-wall-street", "tea-party")},
    **{k: KH for k in ("science", "technology", "space", "medical-technology")},
    **{k: TT for k in ("sports", "recreation")},
}


def nua_huan_luyen(text: str) -> bool:
    """True = thuộc nửa dùng để huấn luyện (băm nội dung, ổn định giữa các lần chạy)."""
    return int(hashlib.md5(str(text).strip().lower().encode("utf-8")).hexdigest(), 16) % 2 == 0


def _rows(texts, label, nguon, split=True):
    s = pd.Series(texts).dropna().astype(str).str.strip()
    s = s[s.str.len() >= 15].drop_duplicates()
    if split:
        s = s[s.map(nua_huan_luyen)]
    s = s.sample(min(MAX_MOI_NGUON, len(s)), random_state=42)
    return [{"text": t[:500], "label": label, "lang": "en", "nguon": nguon} for t in s]


def build(root: str) -> list[dict]:
    p = lambda name: os.path.join(root, name)
    rows, thieu = [], []

    def add(name, fn):
        if not os.path.exists(p(name)):
            thieu.append(name)
            return
        try:
            rows.extend(fn(p(name)))
        except Exception as e:
            thieu.append(f"{name} ({e})")

    for f in ("COVID_Fake_News_Constraint2021__Constraint_Val.csv", "COVID_Fake_News_Constraint2021__english_test_with_labels.csv"):
        add(f, lambda x: _rows(pd.read_csv(x)["tweet"], SK, "constraint2021", split=False))
    for f in ("CoAID__07-01-2020__NewsRealCOVID-19.csv", "CoAID__07-01-2020__NewsFakeCOVID-19.csv",
              "CoAID__09-01-2020__NewsRealCOVID-19.csv", "CoAID__11-01-2020__NewsRealCOVID-19.csv"):
        add(f, lambda x: _rows(pd.read_csv(x)["title"], SK, "coaid"))
    for f in ("politifact_fake.csv", "politifact_real.csv"):
        add(f, lambda x: _rows(pd.read_csv(x, usecols=["title"])["title"], CT, "politifact"))
    for f in ("gossipcop_fake.csv", "gossipcop_real.csv"):
        add(f, lambda x: _rows(pd.read_csv(x, usecols=["title"])["title"], GT, "gossipcop"))

    def liar(x):
        d = pd.read_csv(x, sep="\t", header=None, quoting=csv.QUOTE_NONE)
        d["lab"] = d[4].astype(str).str.split(",").str[0].map(LIAR_MAP)
        d = d.dropna(subset=["lab"]).drop_duplicates(3)
        out = []
        for lab, g in d.groupby("lab"):
            out += _rows(g[3], lab, "liar", split=False)
        return out
    add("LIAR-PLUS__train.tsv", liar)
    if thieu:
        print("Bỏ qua (không có trong thư mục dataset):", "; ".join(thieu))
    seen, uniq = set(), []
    for r in rows:
        if r["text"] not in seen:
            seen.add(r["text"])
            uniq.append(r)
    return uniq


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else None
    if not root:
        sys.path.insert(0, os.path.join(os.path.dirname(HERE), "app"))
        from core import app_settings as aps
        root = aps.dataset_root()
    if not root or not os.path.isdir(root):
        raise SystemExit(f"Không thấy thư mục dataset: {root!r}. Truyền đường dẫn làm tham số.")
    rows = build(root)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    dem = pd.Series([r["label"] for r in rows]).value_counts().to_dict()
    print(f"Đã ghi {len(rows)} mẫu vào {OUT}")
    for k, v in dem.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
