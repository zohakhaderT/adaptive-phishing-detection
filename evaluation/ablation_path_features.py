"""F-02 ablation: why the grouped model scores real legitimate URLs as phishing.

Reads data/processed/features.csv (no raw dataset needed), trains XGBoost models
on the same grouped 80/20 split used by models/train.py with progressively fewer
features, and scores a hand-written set of probe URLs with each model.

Outputs (deterministic; n_jobs=1):
  evaluation/ablation_results.csv   metrics per condition + a trivial rule baseline
  evaluation/probe_urls.csv         P(phishing) for each probe URL under each condition

Run from the repo root:  python evaluation/ablation_path_features.py

The probe URLs are NOT an evaluation set. They are a handful of hand-picked,
obviously-legitimate URLs used to show how the model behaves outside the
distribution of the PhiUSIIL dataset.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from features.feature_extractor import FEATURE_COLUMNS, extract_features  # noqa: E402
from models.train import MODEL_PARAMS, RANDOM_STATE, _convert_raw_labels  # noqa: E402

DATA_FILE = ROOT / "data" / "processed" / "features.csv"
OUT_DIR = ROOT / "evaluation"

PATH_FEATURES = ["path_length", "query_length", "num_slashes", "num_query_parameters"]
HOST_STRUCTURE = ["hostname_length", "num_dots", "num_subdomains"]

CONDITIONS = {
    "all_16_features (shipped)": [],
    "drop_path_features": PATH_FEATURES,
    "drop_path_features_and_url_length": PATH_FEATURES + ["url_length"],
    "drop_path_url_length_and_host_structure": PATH_FEATURES + ["url_length"] + HOST_STRUCTURE,
}

# (url, true_label: 0 = legitimate, 1 = phishing). Hand-written probes, not a test set.
PROBES = [
    ("https://www.google.com", 0),
    ("https://google.com", 0),
    ("http://google.com/", 0),
    ("https://www.google.com/search?q=weather", 0),
    ("https://github.com/torvalds/linux", 0),
    ("https://docs.python.org/3/library/os.html", 0),
    ("https://en.wikipedia.org/wiki/Phishing", 0),
    ("https://www.amazon.com/dp/B08N5WRWNW", 0),
    ("http://secure-login.paypa1-verify.com/account/update", 1),
    ("http://192.168.10.5/bank/signin.php?id=123", 1),
]


def main() -> None:
    df = pd.read_csv(DATA_FILE)
    y = _convert_raw_labels(df["label"])
    X = df.loc[:, FEATURE_COLUMNS]

    groups = pd.factorize(pd.MultiIndex.from_frame(X))[0]
    train_idx, test_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE).split(X, y, groups)
    )
    y_test = y.iloc[test_idx]

    # --- What does the data look like? (full dataset) -----------------------
    legit, phish = df[y == 0], df[y == 1]
    profile = {
        "legit_rows": len(legit),
        "phishing_rows": len(phish),
        "legit_with_path_or_query_pct": round(100 * ((legit.path_length > 0) | (legit.query_length > 0)).mean(), 2),
        "phishing_with_path_or_query_pct": round(100 * ((phish.path_length > 0) | (phish.query_length > 0)).mean(), 2),
        "legit_https_pct": round(100 * legit.uses_https.mean(), 2),
        "phishing_https_pct": round(100 * phish.uses_https.mean(), 2),
        "legit_without_subdomain_pct": round(100 * (legit.num_subdomains == 0).mean(), 2),
        "phishing_without_subdomain_pct": round(100 * (phish.num_subdomains == 0).mean(), 2),
    }

    rows = []
    probe_scores = pd.DataFrame(PROBES, columns=["url", "true_label"])
    probe_features = pd.DataFrame([extract_features(u) for u, _ in PROBES])[FEATURE_COLUMNS]

    for name, dropped in CONDITIONS.items():
        cols = [c for c in FEATURE_COLUMNS if c not in dropped]
        params = dict(MODEL_PARAMS)
        params["n_jobs"] = 1
        model = XGBClassifier(**params)
        model.fit(X.iloc[train_idx][cols], y.iloc[train_idx])
        proba = model.predict_proba(X.iloc[test_idx][cols])[:, list(model.classes_).index(1)]
        pred = (proba >= 0.5).astype(int)
        probe_p = model.predict_proba(probe_features[cols])[:, list(model.classes_).index(1)]
        probe_scores[name] = np.round(probe_p, 4)
        legit_probe_mask = probe_scores["true_label"] == 0
        rows.append({
            "condition": name,
            "n_features": len(cols),
            "dropped_features": ";".join(dropped) or "-",
            "grouped_test_accuracy": round(accuracy_score(y_test, pred), 4),
            "grouped_test_roc_auc": round(roc_auc_score(y_test, proba), 4),
            "grouped_test_phishing_rate": round(float(y_test.mean()), 4),
            "probe_legit_urls_scored_phishing": f"{int((probe_p[legit_probe_mask] >= 0.5).sum())}/{int(legit_probe_mask.sum())}",
        })

    # --- Trivial rule baseline: no model at all -----------------------------
    # "legitimate iff https AND has a subdomain AND no path AND no query"
    def rule_is_legit(frame: pd.DataFrame) -> pd.Series:
        return (
            (frame.uses_https == 1) & (frame.num_subdomains >= 1)
            & (frame.path_length == 0) & (frame.query_length == 0)
        )

    rule_pred = (~rule_is_legit(X.iloc[test_idx])).astype(int)
    rows.append({
        "condition": "NO MODEL: rule 'legit iff https + subdomain + no path/query'",
        "n_features": 4,
        "dropped_features": "-",
        "grouped_test_accuracy": round(accuracy_score(y_test, rule_pred), 4),
        "grouped_test_roc_auc": "n/a",
        "grouped_test_phishing_rate": round(float(y_test.mean()), 4),
        "probe_legit_urls_scored_phishing": "n/a",
    })

    results = pd.DataFrame(rows)
    results.to_csv(OUT_DIR / "ablation_results.csv", index=False)
    probe_scores.to_csv(OUT_DIR / "probe_urls.csv", index=False)

    print("Dataset profile (full dataset):")
    for k, v in profile.items():
        print(f"  {k}: {v}")
    print("\nAblation results (grouped split, same as models/train.py):")
    print(results.to_string(index=False))
    print("\nP(phishing) for probe URLs (true_label 0 = legitimate, 1 = phishing):")
    print(probe_scores.to_string(index=False))


if __name__ == "__main__":
    main()
