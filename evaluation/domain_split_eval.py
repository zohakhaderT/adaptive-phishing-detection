"""Train a temporary model with whole hostnames kept on one side of the split.
Does not overwrite any committed model.
    python evaluation/domain_split_eval.py"""
import sys
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupShuffleSplit

from features.feature_extractor import FEATURE_COLUMNS

data = pd.read_csv("data/processed/features.csv")


def host(url):
    try:
        name = urlparse(url if "://" in url else "http://" + url).hostname or url
    except ValueError:
        name = url
    return name[4:] if name.startswith("www.") else name


groups = data["url"].map(host)
y = 1 - data["label"]  # dataset 0 = phishing; model 1 = phishing
train, test = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                   .split(data, y, groups))
model = clone(joblib.load("models/xgboost_grouped.joblib"))
model.fit(data[FEATURE_COLUMNS].iloc[train], y.iloc[train])
print(classification_report(y.iloc[test], model.predict(data[FEATURE_COLUMNS].iloc[test]),
                            target_names=["legitimate", "phishing"], digits=4))
