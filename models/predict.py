import os
import re
import ipaddress
import joblib
import pandas as pd
from urllib.parse import urlparse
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
def extract_features(url):
    url = str(url).strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "http://" + url
    parsed = urlparse(url)
    hostname = parsed.hostname or ""
    path = parsed.path or ""
    query = parsed.query or ""
    try:
        ipaddress.ip_address(hostname)
        has_ip = 1
    except ValueError:
        has_ip = 0
    keywords = [
        "login", "verify", "update", "secure",
        "account", "password", "signin", "bank"
    ]
    return {
        "url_length": len(url),
        "hostname_length": len(hostname),
        "path_length": len(path),
        "query_length": len(query),
        "num_digits": sum(c.isdigit() for c in url),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_underscores": url.count("_"),
        "num_at_symbols": url.count("@"),
        "num_percent_symbols": url.count("%"),
        "num_slashes": url.count("/"),
        "num_query_parameters": len(query.split("&")) if query else 0,
        "num_subdomains": max(0, len(hostname.split(".")) - 2),
        "has_ip_address": has_ip,
        "uses_https": int(parsed.scheme.lower() == "https"),
        "has_suspicious_keyword": int(
            any(word in url.lower() for word in keywords)
        ),
    }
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
    return {
        "prediction": "phishing" if prediction == 1 else "legitimate",
        "confidence": float(probabilities[prediction]),
    }
