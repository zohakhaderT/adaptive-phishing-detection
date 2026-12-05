"""Evaluate a model on URLs from a source that was never used for training.
CSV columns: url,label   (label: 1 = phishing, 0 = legitimate)
    python evaluation/external_eval.py data/external/test_urls.csv [model.joblib]
URLs are analysed as text only. Never open them."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from features.feature_extractor import FEATURE_COLUMNS, extract_features

if len(sys.argv) < 2:
    raise SystemExit(__doc__)
data = pd.read_csv(sys.argv[1]).dropna(subset=["url", "label"]).drop_duplicates("url")
known = set(pd.read_csv("data/processed/features.csv", usecols=["url"])["url"])
overlap = data["url"].isin(known)
data = data[~overlap]
print(f"rows: {len(data)} (removed {int(overlap.sum())} URLs already in PhiUSIIL)")
model = joblib.load(sys.argv[2] if len(sys.argv) > 2 else "models/xgboost_grouped.joblib")
frame = pd.DataFrame([extract_features(u) for u in data["url"]])[FEATURE_COLUMNS]
pred = (model.predict_proba(frame)[:, 1] >= 0.5).astype(int)
print(confusion_matrix(data["label"], pred, labels=[0, 1]))
print(classification_report(data["label"], pred, labels=[0, 1],
                            target_names=["legitimate", "phishing"], digits=4, zero_division=0))
