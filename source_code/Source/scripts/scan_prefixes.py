import os
import pandas as pd
from collections import Counter

input_csv = r"C:\dataset_echochamber\mc_fake_rumor_propagation.csv"

prefix_counter = Counter()
total_rows = 0

print(f"Scanning {input_csv} in chunks...")
for chunk in pd.read_csv(input_csv, usecols=["event_id"], chunksize=500_000):
    total_rows += len(chunk)
    prefixes = chunk["event_id"].astype(str).apply(lambda x: x.split("-")[0].split("_")[0])
    prefix_counter.update(prefixes)
    print(f"Processed {total_rows:,} rows...")

print("\n--- Summary of Prefixes ---")
for pfx, count in prefix_counter.most_common():
    print(f"  {pfx}: {count:,} rows ({count/total_rows*100:.2f}%)")
