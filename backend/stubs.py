"""Temporary stand-in for Member 1's predict_url().

Rule-based, returns the same shape the real function should return:
    {"prediction": "PHISHING" | "LEGITIMATE", "confidence": 0.0-1.0}
"confidence" is the confidence in the returned prediction.
Delete or ignore this once models/predict.py works.
"""
import re
from urllib.parse import urlparse

SUSPICIOUS_WORDS = ("login", "verify", "update", "secure", "account", "bank",
                    "confirm", "password", "signin", "wallet", "paypal")
_IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")


def predict_url(url: str) -> dict:
    parsed = urlparse(url)
    host = parsed.hostname or ""
    low = url.lower()
    score = 0.0
    if _IP_RE.match(host):
        score += 0.35
    if "@" in url:
        score += 0.2
    if len(url) > 75:
        score += 0.15
    if host.count(".") >= 3:
        score += 0.15
    if host.count("-") >= 2:
        score += 0.1
    score += min(0.3, 0.1 * sum(w in low for w in SUSPICIOUS_WORDS))
    if parsed.scheme != "https":
        score += 0.05
    score = min(score, 0.98)
    if score >= 0.4:
        return {"prediction": "PHISHING", "confidence": round(0.5 + score / 2, 3)}
    return {"prediction": "LEGITIMATE", "confidence": round(1 - score / 2, 3)}
