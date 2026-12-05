"""How often does a model call ordinary legitimate URLs phishing?
    python evaluation/legit_probe.py [model.joblib]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import pandas as pd

from features.feature_extractor import FEATURE_COLUMNS, extract_features

PROBES = [
    "https://www.google.com", "https://google.com", "https://github.com",
    "https://github.com/torvalds/linux", "http://example.com",
    "https://en.wikipedia.org/wiki/Phishing", "https://www.amazon.com/dp/B08N5WRWNW",
    "https://www.google.com/search?q=weather",
    "https://docs.python.org/3/library/os.html", "https://www.bbc.co.uk",
]

model = joblib.load(sys.argv[1] if len(sys.argv) > 1 else "models/xgboost_grouped.joblib")
frame = pd.DataFrame([extract_features(u) for u in PROBES])[FEATURE_COLUMNS]
scores = model.predict_proba(frame)[:, 1]
for url, score in zip(PROBES, scores):
    print(f"{score:.3f}  {url}")
print(f"flagged as phishing: {int((scores >= 0.5).sum())} of {len(PROBES)}")
