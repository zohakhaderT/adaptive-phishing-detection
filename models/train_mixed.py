"""Experiment: train on PhiUSIIL + LegitPhish + part of URL-Phish.

    python -m models.train_mixed

Saves models/candidate/xgboost_mixed.json. It does NOT replace any model.
URL-Phish is split by domain: 60% of domains train, 40% are held out.
URLs are analysed as text only. Never open them."""
import hashlib
import re
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier

from features.feature_extractor import FEATURE_COLUMNS, extract_features
from models.train import MODEL_PARAMS


def domain(url):
    rest = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", "", str(url).strip())
    rest = re.sub(r"^www\d?\.", "", rest, flags=re.I)
    host = re.split(r"[/?#]", rest, maxsplit=1)[0].split("@")[-1].split(":")[0].lower()
    parts = host.split(".")
    if len(parts) >= 3 and parts[-2] in {"co", "com", "edu", "ac", "gov", "org", "net"}:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def bucket(name):
    return int(hashlib.md5(name.encode()).hexdigest(), 16) % 10


def features(urls):
    return pd.DataFrame([extract_features(u) for u in urls], columns=FEATURE_COLUMNS)


def main():
    data = pd.read_csv("data/processed/features.csv", usecols=["url", "label"])
    split = pd.read_csv("evaluation/split_indices.csv")
    is_train = split["grouped_split"].eq("train").to_numpy()
    phi = pd.DataFrame({"url": data["url"], "y": 1 - data["label"]})  # 1 = phishing
    phi_train, phi_test = phi[is_train], phi[~is_train]

    extra = pd.read_csv("data/external/legit_urls.csv")["url"].dropna().unique()
    extra = pd.DataFrame({"url": extra, "y": 0})

    other = pd.read_csv("data/external/test_urls.csv").rename(columns={"label": "y"})
    other = other.drop_duplicates("url")
    other = other[~other["url"].isin(set(phi["url"]) | set(extra["url"]))]
    names = other["url"].map(domain)
    seen = set(phi_train["url"].map(domain)) | set(extra["url"].map(domain))
    keep = ~names.isin(seen)
    other, buckets = other[keep], names[keep].map(bucket)
    other_train, held_out = other[buckets < 6], other[buckets >= 6]

    train = pd.concat([phi_train, extra, other_train[["url", "y"]]])
    candidate = XGBClassifier(**MODEL_PARAMS)
    candidate.fit(features(train["url"]), train["y"])

    current = XGBClassifier()
    current.load_model("models/xgboost_grouped.json")

    print(f"train rows {len(train)} | held-out URL-Phish rows {len(held_out)}")
    for set_name, test in (("held-out URL-Phish domains", held_out),
                           ("PhiUSIIL grouped test", phi_test)):
        x, y = features(test["url"]), test["y"].to_numpy()
        for model_name, model in (("current", current), ("candidate", candidate)):
            flagged = model.predict_proba(x)[:, 1] >= 0.5
            print(f"{set_name:28s} {model_name:10s} "
                  f"legit flagged {flagged[y == 0].mean():6.1%}   "
                  f"phishing caught {flagged[y == 1].mean():6.1%}")

    Path("models/candidate").mkdir(parents=True, exist_ok=True)
    candidate.save_model("models/candidate/xgboost_mixed.json")
    print("saved models/candidate/xgboost_mixed.json")


if __name__ == "__main__":
    main()
