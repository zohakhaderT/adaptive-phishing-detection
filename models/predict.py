from pathlib import Path
import pandas as pd
import xgboost as xgb

from features.feature_extractor import extract_features, FEATURE_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_baseline.json"

_model = None


def _load_model():
    global _model

    if _model is not None:
        return

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Baseline JSON model is missing.")

    _model = xgb.XGBClassifier()
    _model.load_model(str(MODEL_PATH))

    model_features = list(_model.feature_names_in_)

    if model_features != FEATURE_COLUMNS:
        _model = None
        raise ValueError(
            "Model features do not match shared FEATURE_COLUMNS."
        )


def predict_url(url):
    _load_model()

    features = extract_features(url)

    input_df = pd.DataFrame(
        [[features[col] for col in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS
    )

    prediction = int(_model.predict(input_df)[0])
    probabilities = _model.predict_proba(input_df)[0]

    return {
        "prediction": "phishing" if prediction == 1 else "legitimate",
        "confidence": float(probabilities[prediction]),
    }
