from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from features.feature_extractor import extract_features, FEATURE_COLUMNS

MODELS = ROOT / "models"

urls = [
    "https://www.google.com",
    "https://example.com/login",
    "http://192.168.1.1/login",
    "https://example.com/search?q=test",
]

X = pd.DataFrame(
    [extract_features(url) for url in urls],
    columns=FEATURE_COLUMNS
)

model_pairs = [
    ("baseline", "xgboost_baseline.joblib", "xgboost_baseline.json"),
    ("grouped", "xgboost_grouped.joblib", "xgboost_grouped.json"),
]

for name, joblib_file, json_file in model_pairs:
    joblib_model = joblib.load(MODELS / joblib_file)

    json_model = xgb.XGBClassifier()
    json_model.load_model(str(MODELS / json_file))

    for model_name, model in [
        ("Joblib", joblib_model),
        ("JSON", json_model),
    ]:
        features = getattr(model, "feature_names_in_", None)
        if features is not None and list(features) != FEATURE_COLUMNS:
            raise ValueError(f"{name} {model_name} feature order mismatch")

    joblib_predictions = joblib_model.predict(X)
    json_predictions = json_model.predict(X)

    joblib_probabilities = joblib_model.predict_proba(X)
    json_probabilities = json_model.predict_proba(X)

    predictions_match = np.array_equal(
        joblib_predictions, json_predictions
    )

    max_probability_difference = float(
        np.max(np.abs(joblib_probabilities - json_probabilities))
    )

    probabilities_match = np.allclose(
        joblib_probabilities,
        json_probabilities,
        rtol=0,
        atol=1e-12
    )

    print(f"\n{name.upper()} MODEL")
    print("Predictions match:", predictions_match)
    print("Probabilities match:", probabilities_match)
    print("Maximum probability difference:", max_probability_difference)

    if not predictions_match or not probabilities_match:
        raise AssertionError(f"{name} model JSON parity test failed")

print("\nSUCCESS: Both JSON models match their Joblib counterparts.")
