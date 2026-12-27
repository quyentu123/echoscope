import os
import csv
import pandas as pd

mc_dataset_path = r"C:\dataset_echochamber\MC_Fake_dataset.csv"
input_csv = r"C:\dataset_echochamber\mc_fake_rumor_propagation.csv"
output_dir = r"C:\dataset_echochamber\mc_fake_by_topic"
os.makedirs(output_dir, exist_ok=True)

print("1. Loading news_id -> data_name from MC_Fake_dataset.csv...")
df_meta = pd.read_csv(mc_dataset_path, usecols=["news_id", "data_name"])
news_to_data = dict(zip(df_meta["news_id"].astype(str), df_meta["data_name"].astype(str)))

TOPIC_RULES = {
    "RealCovid": "covid19",
    "FakeCovid": "covid19",
    "FakeCovidClaimFiltered": "covid19",
    "RealPolitics": "politics",
    "politifact": "politics",
    "gossipcop": "entertainment",
    "RealHealth": "health",
    "HealthStory": "health",
    "HealthRelease": "health",
    "RealSyria": "syria_conflict",
    "FA-KES": "syria_conflict",
}

event_to_topic = {}
for nid, dname in news_to_data.items():
    topic = TOPIC_RULES.get(dname)
    if topic:
        event_to_topic[nid] = topic

print(f"Mapped {len(event_to_topic):,} news events to 5 major topics.")

def get_topic(event_id: str) -> str:
    if event_id in event_to_topic:
        return event_to_topic[event_id]
    ev_lower = event_id.lower()
    if ev_lower.startswith("gossipcop"):
        return "entertainment"
    if ev_lower.startswith("realpolitics") or ev_lower.startswith("politifact"):
        return "politics"
    if ev_lower.startswith("realcovid") or ev_lower.startswith("claim") or "covid" in ev_lower:
        return "covid19"
    if ev_lower.startswith("realhealth") or ev_lower.startswith("story") or ev_lower.startswith("news"):
        return "health"
    if "syria" in ev_lower or ev_lower.startswith("fa"):
        return "syria_conflict"
    return "other"

topic_files = {
    "covid19": os.path.join(output_dir, "mc_fake_covid19.csv"),
    "politics": os.path.join(output_dir, "mc_fake_politics.csv"),
    "entertainment": os.path.join(output_dir, "mc_fake_entertainment.csv"),
    "health": os.path.join(output_dir, "mc_fake_health.csv"),
    "syria_conflict": os.path.join(output_dir, "mc_fake_syria_conflict.csv"),
    "other": os.path.join(output_dir, "mc_fake_other.csv"),
}

topic_writers = {}
topic_handles = {}

try:
    with open(input_csv, "r", encoding="utf-8", errors="replace") as fin:
        reader = csv.reader(fin)
        header = next(reader)
        print("Header:", header)

        for topic, fpath in topic_files.items():
            f = open(fpath, "w", newline="", encoding="utf-8")
            topic_handles[topic] = f
            writer = csv.writer(f)
            writer.writerow(header)
            topic_writers[topic] = writer

        counts = {t: 0 for t in topic_files}
        total_rows = 0

        print("2. Splitting mc_fake_rumor_propagation.csv into topic files...")
        event_idx = header.index("event_id")

        for row in reader:
            if not row:
                continue
            total_rows += 1
            ev_id = row[event_idx]
            topic = get_topic(ev_id)
            topic_writers[topic].writerow(row)
            counts[topic] += 1

            if total_rows % 500_000 == 0:
                print(f"Processed {total_rows:,} rows...")

        print(f"Finished processing all {total_rows:,} rows!")
        print("\n--- Rows per Topic File ---")
        for topic, cnt in counts.items():
            fpath = topic_files[topic]
            size_mb = os.path.getsize(fpath) / (1024 * 1024) if os.path.exists(fpath) else 0
            print(f"  {topic}: {cnt:,} rows ({size_mb:.2f} MB) -> {fpath}")

finally:
    for f in topic_handles.values():
        f.close()

if counts.get("other", 0) == 0 and os.path.exists(topic_files["other"]):
    os.remove(topic_files["other"])

print("\nAll topic CSV files successfully generated in:", output_dir)
