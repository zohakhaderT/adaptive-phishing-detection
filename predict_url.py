"""Root-level URL prediction wrapper delegating to models.predict."""

from __future__ import annotations

from pathlib import Path
from models.predict import predict_proba_phishing

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_FOLDER = str(PROJECT_DIR / "models")
MODEL_PATH = str(PROJECT_DIR / "models" / "xgboost_grouped.json")

_model = None
_feature_columns = None


def predict_url(url: str) -> dict[str, object]:
    """Score a single URL using the canonical models.predict API."""
    p_phishing = float(predict_proba_phishing(url)[0])
    is_phishing = p_phishing >= 0.5
    confidence = p_phishing if is_phishing else (1.0 - p_phishing)
    return {
        "prediction": "PHISHING" if is_phishing else "LEGITIMATE",
        "model_confidence": round(confidence * 100.0, 2),
    }


if __name__ == "__main__":
    url = input("Enter a URL to check: ").strip()
    if not url:
        print("Please enter a URL.")
    else:
        print({"url": url, **predict_url(url)})
