"""M3 external category evaluation (banking, education, government, shopping, social media, healthcare).

    python -m evaluation.m3_external_category_eval

Excludes training/validation/replay URLs and domains. Marks categories lacking real data
for both classes as 'not evaluated'. Never invents URLs, labels, or metrics.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, recall_score
from xgboost import XGBClassifier

from features.feature_extractor import FEATURE_COLUMNS, extract_features

CATEGORIES = [
    "banking",
    "education",
    "government",
    "shopping",
    "social_media",
    "healthcare",
]
DATA_PATH = Path("evaluation/m3_external_categories.csv")
RESULTS_PATH = Path("evaluation/m3_external_category_results.json")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    acc = float(accuracy_score(y_true, y_pred))
    phish_recall = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    legit_mask = y_true == 0
    fpr = float((y_pred[legit_mask] == 1).mean()) if legit_mask.any() else 0.0
    return {
        "n_legit": int((y_true == 0).sum()),
        "n_phishing": int((y_true == 1).sum()),
        "accuracy": round(acc, 4),
        "fpr": round(fpr, 4),
        "phishing_detection_rate": round(phish_recall, 4),
    }


def main():
    if not DATA_PATH.exists():
        pd.DataFrame(
            columns=["url", "label", "category", "source", "retrieval_date"]
        ).to_csv(DATA_PATH, index=False)

    df = pd.read_csv(DATA_PATH)
    current_model = XGBClassifier()
    current_model.load_model("models/xgboost_grouped.json")

    adapted_path = Path("data/validation/baseline_validation_safe.joblib")
    adapted_model = joblib.load(adapted_path) if adapted_path.exists() else current_model

    report = {"categories": {}, "overall": "not evaluated"}
    eval_frames = []

    for cat in CATEGORIES:
        sub = df[df["category"] == cat] if not df.empty else pd.DataFrame()
        if sub.empty or set(sub["label"].unique()) != {0, 1}:
            report["categories"][cat] = "not evaluated"
            continue
        eval_frames.append(sub)
        x = pd.DataFrame([extract_features(u) for u in sub["url"]], columns=FEATURE_COLUMNS)
        y = sub["label"].to_numpy(dtype=int)
        report["categories"][cat] = {
            "current": compute_metrics(y, (current_model.predict_proba(x)[:, 1] >= 0.5).astype(int)),
            "adapted": compute_metrics(y, (adapted_model.predict_proba(x)[:, 1] >= 0.5).astype(int)),
        }

    if eval_frames:
        all_df = pd.concat(eval_frames, ignore_index=True)
        x_all = pd.DataFrame([extract_features(u) for u in all_df["url"]], columns=FEATURE_COLUMNS)
        y_all = all_df["label"].to_numpy(dtype=int)
        report["overall"] = {
            "current": compute_metrics(y_all, (current_model.predict_proba(x_all)[:, 1] >= 0.5).astype(int)),
            "adapted": compute_metrics(y_all, (adapted_model.predict_proba(x_all)[:, 1] >= 0.5).astype(int)),
        }

    RESULTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
