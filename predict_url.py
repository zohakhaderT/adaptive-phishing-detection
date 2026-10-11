

import os
import re
import ipaddress
import joblib
import pandas as pd
from urllib.parse import urlparse

MODEL_FOLDER = "/content/drive/MyDrive/Phishing_Project"

FEATURE_COLUMNS = joblib.load(
    os.path.join(MODEL_FOLDER, "feature_columns.joblib")
)

model = joblib.load(
    os.path.join(MODEL_FOLDER, "xgboost_baseline.joblib")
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

def predict_url(url):
    features = extract_features(url)

    input_df = pd.DataFrame(
        [[features[col] for col in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS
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

if __name__ == "__main__":
    url = input("Enter a URL to check: ").strip()

    if url:
        print(predict_url(url))
    else:
        print("Please enter a URL.")
