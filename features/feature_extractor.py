import re
import ipaddress
from urllib.parse import urlparse

FEATURE_COLUMNS = [
    "url_length", "hostname_length", "path_length", "query_length",
    "num_digits", "num_dots", "num_hyphens", "num_underscores",
    "num_at_symbols", "num_percent_symbols", "num_slashes",
    "num_query_parameters", "num_subdomains", "has_ip_address",
    "uses_https", "has_suspicious_keyword",
]

SUSPICIOUS_KEYWORDS = [
    "login", "verify", "update", "secure",
    "account", "password", "signin", "bank"
]

def extract_features(url):
    url = str(url).strip()

    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "http://" + url

    try:
        parsed = urlparse(url)
    except ValueError:
        parsed = urlparse(url.replace("[.]", "."))

    hostname = parsed.hostname or ""
    path = parsed.path or ""
    query = parsed.query or ""

    try:
        ipaddress.ip_address(hostname)
        has_ip = 1
    except ValueError:
        has_ip = 0

    features = {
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
            any(word in url.lower() for word in SUSPICIOUS_KEYWORDS)
        ),
    }

    return {col: features[col] for col in FEATURE_COLUMNS}
