"""Experiment C: diversity-aware hostname-grouped augmentation."""

from pathlib import Path
from urllib.parse import urlsplit

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report

from features.feature_extractor import FEATURE_COLUMNS, extract_features

ROOT = Path(__file__).resolve().parents[1]
CAP = 5000
SEED = 42

data = pd.read_csv(ROOT / "data/processed/features.csv")
split = pd.read_csv(ROOT / "evaluation/split_indices.csv")

is_train = split["grouped_split"].eq("train").to_numpy()
y = 1 - data["label"]

urls = (
    pd.read_csv(ROOT / "data/external/legit_urls.csv")["url"]
    .dropna()
    .drop_duplicates()
    .reset_index(drop=True)
)

def parse_url(url):
    raw = str(url).strip()
    if "://" not in raw:
        raw = "http://" + raw
    return urlsplit(raw)

parsed = urls.map(parse_url)
hosts = parsed.map(lambda p: (p.hostname or "").lower())

if (hosts == "").any():
    raise ValueError("Empty hostname found.")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=SEED
)

train_idx, holdout_idx = next(
    splitter.split(urls, groups=hosts)
)

train_urls = urls.iloc[train_idx].reset_index(drop=True)
train_hosts = hosts.iloc[train_idx].reset_index(drop=True)

holdout_urls = urls.iloc[holdout_idx].reset_index(drop=True)
holdout_hosts = hosts.iloc[holdout_idx].reset_index(drop=True)

assert set(train_hosts).isdisjoint(set(holdout_hosts))

def structure(url):
    p = parse_url(url)
    host = (p.hostname or "").lower()
    return (
        int(p.scheme.lower() == "https"),
        int(host.startswith("www.")),
        int(p.path not in ("", "/")),
        int(bool(p.query)),
        max(0, len(host.split(".")) - 2) if host else 0
    )

groups = pd.Series(
    [structure(u) for u in train_urls],
    index=train_urls.index
)

counts = groups.value_counts()

selected = []
for combination, count in counts.items():
    indices = groups.index[groups.map(lambda value: value == combination)]
    if count > CAP:
        indices = indices.to_series().sample(
            n=CAP, random_state=SEED
        ).to_list()
    selected.extend(indices)

selected = sorted(selected)
selected_urls = train_urls.iloc[selected].reset_index(drop=True)

print("\nDIVERSITY-AWARE EXPERIMENT")
print("Original grouped augmentation training URLs:", len(train_urls))
print("Selected augmentation training URLs:", len(selected_urls))
print("Grouped holdout URLs:", len(holdout_urls))
print("Structural combinations:", len(counts))
print("Maximum selected per combination:", CAP)
print("Shared hostnames:", len(set(train_hosts).intersection(set(holdout_hosts))))

print("\nSelected combination counts:")
print(
    pd.Series([structure(u) for u in selected_urls])
    .value_counts()
    .sort_values(ascending=False)
    .to_string()
)

extra_train = pd.DataFrame(
    [extract_features(u) for u in selected_urls]
)[FEATURE_COLUMNS]

extra_holdout = pd.DataFrame(
    [extract_features(u) for u in holdout_urls]
)[FEATURE_COLUMNS]

X_train = pd.concat([
    data.loc[is_train, FEATURE_COLUMNS],
    extra_train
], ignore_index=True)

y_train = pd.concat([
    y[is_train].reset_index(drop=True),
    pd.Series(0, index=range(len(extra_train)))
], ignore_index=True)

model = clone(
    joblib.load(ROOT / "models/xgboost_grouped.joblib")
)
model.fit(X_train, y_train)

pred = model.predict(extra_holdout)

print("\nGrouped legitimate holdout results:")
print("False positives:", int(pred.sum()))
print("False-positive rate:", f"{pred.mean():.4%}")

print(classification_report(
    [0] * len(pred),
    pred,
    labels=[0, 1],
    target_names=["legitimate", "phishing"],
    digits=4,
    zero_division=0
))

out = ROOT / "models/candidate/xgboost_augmented_diversity_aware.joblib"
joblib.dump(model, out)

print("Experimental model saved:", out)
print("Existing models and production inference remain unchanged.")
