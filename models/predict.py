import os
import re
import ipaddress
import joblib
import pandas as pd
from urllib.parse import urlparse

# Load the trained model and feature columns.
MODEL_FOLDER = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models"
)

MODEL_PATH = os.path.join(MODEL_FOLDER, "xgboost_baseline.joblib")
FEATURE_COLUMNS_PATH = os.path.join(
    MODEL_FOLDER, "feature_columns.joblib"
)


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


def predict_url(url, model, feature_columns):
    features = extract_features(url)

    input_df = pd.DataFrame(
        [[features[col] for col in feature_columns]],
        columns=feature_columns
    )

    prediction = int(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]

    return {
        "url": url,
        "prediction": "PHISHING" if prediction == 1 else "LEGITIMATE",
        "model_confidence": round(
            float(probabilities[prediction]) * 100, 2
        )
    }


def main():
    if not os.path.exists(MODEL_PATH):
        print("Model file not found:", MODEL_PATH)
        print("Please add the trained model files to the models folder.")
        return

    if not os.path.exists(FEATURE_COLUMNS_PATH):
        print("Feature columns file not found:", FEATURE_COLUMNS_PATH)
        return

    model = joblib.load(MODEL_PATH)
    feature_columns = joblib.load(FEATURE_COLUMNS_PATH)

    url = input("Enter a URL to check: ").strip()

    if not url:
        print("Please enter a URL.")
        return

    try:
        result = predict_url(url, model, feature_columns)
        print(result)
        print("Note: This prediction is not a guarantee of website safety.")
    except Exception as error:
        print("Could not predict this URL:", error)


if __name__ == "__main__":
    main()
