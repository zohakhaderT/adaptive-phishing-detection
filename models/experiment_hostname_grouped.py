"""Experiment B: hostname-grouped legitimate URL augmentation."""

from pathlib import Path
from urllib.parse import urlsplit

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import GroupShuffleSplit

from features.feature_extractor import FEATURE_COLUMNS, extract_features

ROOT = Path(__file__).resolve().parents[1]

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

def get_hostname(url):
    raw = str(url).strip()
    if "://" not in raw:
        raw = "http://" + raw
    return (urlsplit(raw).hostname or "").lower()

hosts = urls.map(get_hostname)

if (hosts == "").any():
    raise ValueError("Some URLs have empty hostnames.")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, holdout_idx = next(
    splitter.split(urls, groups=hosts)
)

train_hosts = set(hosts.iloc[train_idx])
holdout_hosts = set(hosts.iloc[holdout_idx])

assert train_hosts.isdisjoint(holdout_hosts)

extra_train = pd.DataFrame(
    [extract_features(urls.iloc[i]) for i in train_idx]
)[FEATURE_COLUMNS]

extra_holdout = pd.DataFrame(
    [extract_features(urls.iloc[i]) for i in holdout_idx]
)[FEATURE_COLUMNS]

X_train = pd.concat([
    data.loc[is_train, FEATURE_COLUMNS],
    extra_train
], ignore_index=True)

y_train = pd.concat([
    y[is_train].reset_index(drop=True),
    pd.Series(0, index=range(len(extra_train)))
], ignore_index=True)

model = clone(joblib.load(ROOT / "models/xgboost_grouped.joblib"))
model.fit(X_train, y_train)

holdout_pred = model.predict(extra_holdout)

print("\nHOSTNAME-GROUPED EXPERIMENT")
print("Training augmentation URLs:", len(train_idx))
print("Holdout augmentation URLs:", len(holdout_idx))
print("Shared hostnames:", len(train_hosts.intersection(holdout_hosts)))
print(
    "Legitimate holdout false positives:",
    int(holdout_pred.sum())
)
print(
    "Legitimate holdout false-positive rate:",
    f"{holdout_pred.mean():.4%}"
)

print("\nHoldout classification report:")
print(classification_report(
    [0] * len(holdout_pred),
    holdout_pred,
    labels=[0, 1],
    target_names=["legitimate", "phishing"],
    digits=4,
    zero_division=0
))

out = ROOT / "models/candidate/xgboost_augmented_hostname_grouped.joblib"
out.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, out)

print("\nExperimental model saved:", out)
print("Existing models were not modified.")
