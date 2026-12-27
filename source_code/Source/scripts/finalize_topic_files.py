import os
import shutil
import pandas as pd

src_dir = r"C:\dataset_echochamber\mc_fake_by_topic"
dst_dir = r"C:\dataset_echochamber"

topics = [
    "mc_fake_covid19.csv",
    "mc_fake_politics.csv",
    "mc_fake_entertainment.csv",
    "mc_fake_health.csv",
    "mc_fake_syria_conflict.csv"
]

print("Copying full topic files to top-level C:\\dataset_echochamber...")
for f in topics:
    src = os.path.join(src_dir, f)
    dst = os.path.join(dst_dir, f)
    if not os.path.exists(dst):
        shutil.copy2(src, dst)
        print(f"Copied {f} to top-level.")

for f in ["mc_fake_covid19.csv", "mc_fake_politics.csv"]:
    src = os.path.join(src_dir, f)
    slice_name = f.replace(".csv", "_sample10k.csv")
    dst_slice = os.path.join(dst_dir, slice_name)
    if not os.path.exists(dst_slice):
        df_slice = pd.read_csv(src, nrows=10000)
        df_slice.to_csv(dst_slice, index=False)
        print(f"Created lightweight sample: {slice_name} (10,000 rows).")

print("Done!")
