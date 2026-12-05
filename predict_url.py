"""Root-level convenience wrapper around the canonical M1 inference API.

This module intentionally contains no scoring logic and no output format of its
own. ``predict_url`` is the *same function* as ``models.predict.predict_url`` and
returns ``{"prediction": "phishing" | "legitimate", "confidence": float in [0, 1]}``.
Integrations (M3, M4, M5) should import from ``models.predict`` directly.
"""

from __future__ import annotations

import sys
from pathlib import Path

from models.predict import predict_url

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_FOLDER = str(PROJECT_DIR / "models")
MODEL_PATH = str(PROJECT_DIR / "models" / "xgboost_grouped.json")

__all__ = ["predict_url", "MODEL_FOLDER", "MODEL_PATH"]


if __name__ == "__main__":
    url = (sys.argv[1] if len(sys.argv) > 1 else input("Enter a URL to check: ")).strip()
    if not url:
        print("Please enter a URL.")
    else:
        print({"url": url, **predict_url(url)})
