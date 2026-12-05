"""Compare the base model and the published model on the clean grouped test split.
Run after: python main_pipeline.py --models-dir models"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib

import main_pipeline as mp
from evaluation import metrics as mt

cfg = mp.resolve_config(mp.Config())
X, y = mp.select_heldout(*mp.load_dataset(cfg), cfg)
models = {"base": "models/xgboost_grouped.joblib"}
active = Path("models/active.json")
if active.exists():
    models["published"] = "models/" + json.loads(active.read_text())["path"]
for name, path in models.items():
    pred = joblib.load(path).predict_proba(X)[:, 1] >= 0.5
    c = mt.confusion((y == 1).to_numpy(), pred)
    m = mt.from_confusion(c)
    print(f"{name}: macro_f1={m['macro_f1']:.4f} phishing_recall={m['recall']:.4f} "
          f"fpr={c['fp'] / (c['fp'] + c['tn']):.4f} {c}")
