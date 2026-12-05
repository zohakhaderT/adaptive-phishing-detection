"""Retrain with extra legitimate URLs that have paths and queries.
    python -m models.train_augmented data/external/legit_urls.csv
CSV column: url. Saves to models/candidate/ and does NOT replace any model."""
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from features.feature_extractor import FEATURE_COLUMNS, extract_features

if len(sys.argv) < 2:
    raise SystemExit(__doc__)
data = pd.read_csv("data/processed/features.csv")
split = pd.read_csv("evaluation/split_indices.csv")
is_train = split["grouped_split"].eq("train").to_numpy()
y = 1 - data["label"]  # model convention: 1 = phishing

urls = pd.read_csv(sys.argv[1])["url"].dropna().drop_duplicates()
extra = pd.DataFrame([extract_features(u) for u in urls])[FEATURE_COLUMNS]
extra_train, extra_test = train_test_split(extra, test_size=0.2, random_state=42)

X_train = pd.concat([data.loc[is_train, FEATURE_COLUMNS], extra_train])
y_train = pd.concat([y[is_train], pd.Series(0, index=extra_train.index)])
model = clone(joblib.load("models/xgboost_grouped.joblib"))
model.fit(X_train, y_train)

print("Original grouped test split:")
print(classification_report(y[~is_train], model.predict(data.loc[~is_train, FEATURE_COLUMNS]),
                            digits=4))
print(f"Held-back new legitimate URLs flagged as phishing: "
      f"{float(model.predict(extra_test).mean()):.1%} of {len(extra_test)}")
Path("models/candidate").mkdir(exist_ok=True)
joblib.dump(model, "models/candidate/xgboost_augmented.joblib")
print("saved models/candidate/xgboost_augmented.joblib")
