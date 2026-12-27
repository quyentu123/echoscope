"""
Chuyển hai bộ dữ liệu quan điểm sang định dạng của EchoScope (source, target, relation, event_id, label, timestamp).

Cả hai bộ không có nhãn fake/real nên cột label ghi "real" cho mọi dòng, không phải nhãn kiểm chứng. Thông tin thay thế nằm ở
cột phụ:
  - bầu cử Mỹ 2024: lập trường của source/target (pro_harris / pro_trump / trung_lap)
  - controversy_detection: cộng đồng có sẵn của source/target

Lấy mẫu theo tập người dùng rồi giữ mọi cạnh giữa họ, vì lấy cạnh ngẫu nhiên sẽ làm vỡ cấu trúc cộng đồng.
"""
from pathlib import Path
import pandas as pd

SRC = Path(r"C:\dataset_echochamber\DATASET MỚI\extracted_for_app")
OUT = Path(r"C:\dataset_echochamber\DA_CHUYEN_DOI_CHO_APP")
MAX_ROWS = 30_000
MIN_ROWS = 2_000

CONTROVERSY_TOPICS = ["ukraine", "netanyahu", "nemtsov", "indiana",
                      "baltimore", "beefban", "indiasdaughter"]


def top_degree_subgraph(df: pd.DataFrame, max_rows: int, random_order: bool = False) -> pd.DataFrame:
    """Giữ đồ thị con cảm sinh trên K node đầu tiên (theo bậc giảm dần, hoặc thứ tự
    ngẫu nhiên khi đồ thị quá dày), K lớn nhất sao cho số cạnh <= max_rows."""
    deg = pd.concat([df["source"], df["target"]]).value_counts()
    order = list(deg.sample(frac=1, random_state=42).index if random_order else deg.index)
    lo, hi, best = 2, len(order), None
    while lo <= hi:
        k = (lo + hi) // 2
        keep = set(order[:k])
        sub = df[df["source"].isin(keep) & df["target"].isin(keep)]
        if len(sub) <= max_rows:
            best, lo = sub, k + 1
        else:
            hi = k - 1
    return best if best is not None else df.iloc[:0]


def stance_group(row) -> str:
    score = {"Favor": 1, "Against": -1}.get(row.get("Harris"), 0) \
        - {"Favor": 1, "Against": -1}.get(row.get("Trump"), 0)
    return "pro_harris" if score > 0 else "pro_trump" if score < 0 else "trung_lap"


def convert_election():
    net = pd.read_csv(SRC / "user_network.csv")
    net = net[net["SourceUserId"] != net["TargetUserId"]]

    st = pd.read_csv(SRC / "llm_user_stance_full.csv",
                     usecols=["UserId", "TargetEntity", "StanceLabel"])
    st = st.pivot_table(index="UserId", columns="TargetEntity",
                        values="StanceLabel", aggfunc="first").reset_index()
    st["nhom_quan_diem"] = st.apply(stance_group, axis=1)
    labeled = set(st["UserId"])

    net = net[net["SourceUserId"].isin(labeled) & net["TargetUserId"].isin(labeled)]
    edges = pd.DataFrame({
        "source": net["SourceUserId"].astype(str),
        "target": net["TargetUserId"].astype(str),
        "relation": net["InteractionType"].str.lower(),
        "count": net["Count"],
    })
    edges = top_degree_subgraph(edges, MAX_ROWS, random_order=True)

    st["UserId"] = st["UserId"].astype(str)
    grp = st.set_index("UserId")["nhom_quan_diem"]
    edges = edges.assign(
        event_id="us_election_2024",
        label="real",
        timestamp=0,
        source_stance=edges["source"].map(grp),
        target_stance=edges["target"].map(grp),
    )[["source", "target", "relation", "event_id", "label", "timestamp",
       "count", "source_stance", "target_stance"]]

    edges.to_csv(OUT / "us_election_2024_network.csv", index=False)
    users = set(edges["source"]) | set(edges["target"])
    st[st["UserId"].isin(users)].rename(columns={
        "Harris": "stance_harris", "Trump": "stance_trump"}).to_csv(
        OUT / "us_election_2024_user_stance.csv", index=False)
    print(f"us_election_2024: {len(edges)} dòng, {len(users)} user")


def convert_controversy():
    base = SRC / "controversy_detection"
    for topic in CONTROVERSY_TOPICS:
        net = pd.read_csv(base / "retweet_networks" / f"{topic}_largest_CC.csv")
        comm = pd.read_csv(base / "communities_retweet_networks" / f"{topic}.csv")
        comm["node"] = comm["node"].astype(str)
        cmap = comm.set_index("node")["community"]

        net["source"] = net["source"].astype(str)
        net["target"] = net["target"].astype(str)
        net = net[(net["source"] != net["target"])
                  & net["source"].isin(cmap.index) & net["target"].isin(cmap.index)]
        net = top_degree_subgraph(net, MAX_ROWS)
        if len(net) < MIN_ROWS:
            print(f"{topic}: bỏ qua, chỉ {len(net)} dòng")
            continue

        out = pd.DataFrame({
            "source": net["source"],
            "target": net["target"],
            "relation": "retweet",
            "event_id": topic,
            "label": "real",
            "timestamp": 0,
            "weight": net["weight"],
            "source_community": net["source"].map(cmap),
            "target_community": net["target"].map(cmap),
        })
        out.to_csv(OUT / f"controversy_{topic}.csv", index=False)
        n_users = len(set(out["source"]) | set(out["target"]))
        print(f"{topic}: {len(out)} dòng, {n_users} user, "
              f"{out['source_community'].nunique()} cộng đồng gốc")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    convert_election()
    convert_controversy()
