
import os
import joblib
import pandas as pd

from features.feature_extractor import extract_features

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_FOLDER = os.path.join(PROJECT_ROOT, "models")
MODEL_PATH = os.path.join(MODEL_FOLDER, "xgboost_baseline.joblib")
FEATURE_COLUMNS_PATH = os.path.join(
    MODEL_FOLDER, "feature_columns.joblib"
)

_model = None
_feature_columns = None


def _load_model():
    global _model, _feature_columns

    if _model is not None and _feature_columns is not None:
        return True

    if not os.path.exists(MODEL_PATH):
        return False

    if not os.path.exists(FEATURE_COLUMNS_PATH):
        return False

    _model = joblib.load(MODEL_PATH)
    _feature_columns = joblib.load(FEATURE_COLUMNS_PATH)

    return True


def get_phishing_probability(model, probabilities):
    """Return the predicted probability of phishing (model class 1) using model.classes_."""
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("Model classes_ does not contain phishing class 1.")
    return float(probabilities[classes.index(1)])


def predict_url(url):
    if not _load_model():
        raise FileNotFoundError(
            "Trained model files are missing from the models folder."
        )

    features = extract_features(url)

    input_df = pd.DataFrame(
        [[features[col] for col in _feature_columns]],
        columns=_feature_columns,
    )

    prediction = int(_model.predict(input_df)[0])
    probabilities = _model.predict_proba(input_df)[0]
    phishing_prob = get_phishing_probability(_model, probabilities)
    classes = list(_model.classes_)

    if prediction == 1:
        confidence = phishing_prob
    elif 0 in classes:
        confidence = float(probabilities[classes.index(0)])
    else:
        confidence = 1.0 - phishing_prob

    return {
        "prediction": "phishing" if prediction == 1 else "legitimate",
        "confidence": confidence,
    }
