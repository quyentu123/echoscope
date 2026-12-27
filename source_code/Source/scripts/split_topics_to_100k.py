import os
import csv

source_dir = r"C:\dataset_echochamber\mc_fake_by_topic"
output_dir = r"C:\dataset_echochamber\mc_fake_100k"
os.makedirs(output_dir, exist_ok=True)

CHUNK_SIZE = 100_000

topics = [
    ("mc_fake_covid19.csv", "covid19"),
    ("mc_fake_politics.csv", "politics"),
    ("mc_fake_entertainment.csv", "entertainment"),
    ("mc_fake_health.csv", "health"),
    ("mc_fake_syria_conflict.csv", "syria_conflict"),
]

summary = []

for filename, topic_name in topics:
    filepath = os.path.join(source_dir, filename)
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        continue

    print(f"\nSplitting {filename} (Topic: {topic_name}) into chunks of {CHUNK_SIZE:,} rows...")
    with open(filepath, "r", encoding="utf-8", errors="replace") as fin:
        reader = csv.reader(fin)
        header = next(reader)

        part_num = 1
        current_rows = []

        for row in reader:
            if not row:
                continue
            current_rows.append(row)
            if len(current_rows) == CHUNK_SIZE:
                out_filename = f"mc_fake_{topic_name}_part{part_num:02d}.csv"
                out_path = os.path.join(output_dir, out_filename)
                with open(out_path, "w", newline="", encoding="utf-8") as fout:
                    writer = csv.writer(fout)
                    writer.writerow(header)
                    writer.writerows(current_rows)
                size_mb = os.path.getsize(out_path) / (1024 * 1024)
                print(f"  Saved {out_filename} ({len(current_rows):,} rows, {size_mb:.2f} MB)")
                summary.append((out_filename, topic_name, len(current_rows), size_mb, out_path))
                part_num += 1
                current_rows = []

        if current_rows:
            out_filename = f"mc_fake_{topic_name}_part{part_num:02d}.csv"
            out_path = os.path.join(output_dir, out_filename)
            with open(out_path, "w", newline="", encoding="utf-8") as fout:
                writer = csv.writer(fout)
                writer.writerow(header)
                writer.writerows(current_rows)
            size_mb = os.path.getsize(out_path) / (1024 * 1024)
            print(f"  Saved {out_filename} ({len(current_rows):,} rows, {size_mb:.2f} MB)")
            summary.append((out_filename, topic_name, len(current_rows), size_mb, out_path))

print("\n=== SUMMARY OF 100K-ROW FILES CREATED ===")
print(f"Total parts generated: {len(summary)}")
for name, topic, rows, size, path in summary:
    print(f"{name:<35} | Topic: {topic:<15} | Rows: {rows:>7,} | Size: {size:>5.2f} MB")
