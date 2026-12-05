"""Verify XGBoost JSON serving format save/reload parity."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from features.feature_extractor import FEATURE_COLUMNS, extract_features

MODELS = ROOT / "models"

URLS = [
    "https://www.google.com",
    "https://example.com/login",
    "http://192.168.1.1/login",
    "https://example.com/search?q=test",
    "https://github.com/login",
]


def main() -> None:
    X = pd.DataFrame([extract_features(url) for url in URLS], columns=FEATURE_COLUMNS)

    for name, json_file in [
        ("baseline", "xgboost_baseline.json"),
        ("grouped", "xgboost_grouped.json"),
    ]:
        model_path = MODELS / json_file
        model = xgb.XGBClassifier()
        model.load_model(str(model_path))

        features = getattr(model, "feature_names_in_", None)
        if features is not None and list(features) != FEATURE_COLUMNS:
            raise ValueError(f"{name} JSON feature order mismatch")

        with tempfile.TemporaryDirectory() as tmpdir:
            reloaded_path = Path(tmpdir) / json_file
            model.save_model(str(reloaded_path))

            reloaded = xgb.XGBClassifier()
            reloaded.load_model(str(reloaded_path))

        orig_preds = model.predict(X)
        reload_preds = reloaded.predict(X)
        orig_probs = model.predict_proba(X)
        reload_probs = reloaded.predict_proba(X)

        preds_match = np.array_equal(orig_preds, reload_preds)
        max_diff = float(np.max(np.abs(orig_probs - reload_probs)))
        probs_match = np.allclose(orig_probs, reload_probs, rtol=0, atol=1e-12)

        print(f"\n{name.upper()} JSON MODEL")
        print("Predictions match:", preds_match)
        print("Probabilities match (atol=1e-12):", probs_match)
        print("Maximum probability difference:", max_diff)

        if not preds_match or not probs_match:
            raise AssertionError(f"{name} JSON save/reload parity test failed")

    print("\nSUCCESS: Both JSON models match across save/reload.")


if __name__ == "__main__":
    main()
