import pandas as pd

p = r"C:\dataset_echochamber\MC_Fake_dataset.csv"
print("Reading news_id and data_name from MC_Fake_dataset.csv...")
df = pd.read_csv(p, usecols=["news_id", "data_name"])
print("Value counts of data_name:")
print(df["data_name"].value_counts())
