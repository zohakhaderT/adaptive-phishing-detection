import os
import pandas as pd

RAW_FILE = "data/raw/urls.csv"
OUTPUT_FOLDER = "data/processed"
OUTPUT_FILE = os.path.join(OUTPUT_FOLDER, "urls_processed.csv")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

df = pd.read_csv(RAW_FILE)

# Keep only the URL and label columns.
df = df[["URL", "label"]].copy()

# Remove missing and duplicate records.
df = df.dropna(subset=["URL", "label"])
df["URL"] = df["URL"].astype(str).str.strip()
df = df[df["URL"] != ""]
df = df.drop_duplicates(subset=["URL"])

# Preserve the original dataset labels:
# 0 = phishing, 1 = legitimate.
df.to_csv(OUTPUT_FILE, index=False)

print("Preprocessing complete.")
print("Rows and columns:", df.shape)
print("Label counts:")
print(df["label"].value_counts())
print("Saved to:", OUTPUT_FILE)
