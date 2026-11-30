

import os
import re
import ipaddress
import joblib
import pandas as pd
from urllib.parse import urlparse

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_FOLDER = os.path.join(PROJECT_ROOT, "models")

_feature_columns = None
_model = None


def _load_model():
    global _feature_columns, _model

    if _model is not None and _feature_columns is not None:
        return True

    feature_columns_path = os.path.join(MODEL_FOLDER, "feature_columns.joblib")
    model_path = os.path.join(MODEL_FOLDER, "xgboost_baseline.joblib")

    if not os.path.exists(feature_columns_path) or not os.path.exists(model_path):
        return False

    _feature_columns = joblib.load(feature_columns_path)
    _model = joblib.load(model_path)
    return True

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
    classes = list(_model.classes_)
    if 1 not in classes:
        raise ValueError("Model classes_ does not contain phishing class 1.")
    phishing_prob = float(probabilities[classes.index(1)])
    if prediction == 1:
        confidence = phishing_prob
    elif 0 in classes:
        confidence = float(probabilities[classes.index(0)])
    else:
        confidence = 1.0 - phishing_prob

    return {
        "url": url,
        "prediction": "PHISHING" if prediction == 1 else "LEGITIMATE",
        "model_confidence": round(confidence * 100, 2),
    }

if __name__ == "__main__":
    url = input("Enter a URL to check: ").strip()

    if url:
        print(predict_url(url))
    else:
        print("Please enter a URL.")
