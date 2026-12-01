import os
import pandas as pd
import xgboost as xgb
import joblib

from features.feature_extractor import extract_features

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_FOLDER = os.path.join(PROJECT_ROOT, "models")
MODEL_PATH = os.path.join(MODEL_FOLDER, "xgboost_baseline.json")
FEATURE_COLUMNS_PATH = os.path.join(MODEL_FOLDER, "feature_columns.joblib")

_model = None
_feature_columns = None


def _load_model():
    global _model, _feature_columns

    if _model is not None and _feature_columns is not None:
        return True

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Baseline JSON model is missing.")

    if not os.path.exists(FEATURE_COLUMNS_PATH):
        raise FileNotFoundError("Feature columns file is missing.")

    _model = xgb.XGBClassifier()
    _model.load_model(MODEL_PATH)
    _feature_columns = joblib.load(FEATURE_COLUMNS_PATH)

    return True


def predict_url(url):
    _load_model()

    features = extract_features(url)

    input_df = pd.DataFrame(
        [[features[col] for col in _feature_columns]],
        columns=_feature_columns
    )

    prediction = int(_model.predict(input_df)[0])
    probabilities = _model.predict_proba(input_df)[0]

    return {
        "prediction": "phishing" if prediction == 1 else "legitimate",
        "confidence": float(probabilities[prediction]),
    }
