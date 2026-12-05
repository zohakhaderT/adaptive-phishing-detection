import re
from pathlib import Path
from urllib.parse import urlsplit

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score,
    recall_score,
)

from features.feature_extractor import FEATURE_COLUMNS, extract_features

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evaluation" / "m1_diversity_aware_diagnostics"
OUT.mkdir(exist_ok=True)

TEST_FILE = ROOT / "data/external/test_urls.csv"
LEGIT_FILE = ROOT / "data/external/legit_urls.csv"
PHIUSIIL_FILE = ROOT / "data/processed/features.csv"

MODELS = {
    "baseline": ROOT / "models/xgboost_grouped.joblib",
    "augmented": ROOT / "models/candidate/xgboost_augmented.joblib",
    "hostname_grouped": ROOT / "models/candidate/xgboost_augmented_hostname_grouped.joblib",
    "diversity_aware": ROOT / "models/candidate/xgboost_augmented_diversity_aware.joblib",
}


def normalize_url(value):
    try:
        raw = str(value).strip()
        if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw):
            raw = "http://" + raw
        p = urlsplit(raw)
        host = (p.hostname or "").lower().removeprefix("www.")
        path = p.path.rstrip("/") or "/"
        return host + path + ("?" + p.query if p.query else "")
    except Exception:
        return ""


def get_host(value):
    try:
        raw = str(value).strip()
        if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw):
            raw = "http://" + raw
        return (urlsplit(raw).hostname or "").lower().removeprefix("www.")
    except Exception:
        return ""


def add_structure(data):
    parsed = data["url"].map(
        lambda u: urlsplit(
            str(u).strip()
            if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", str(u).strip())
            else "http://" + str(u).strip()
        )
    )
    data["www"] = parsed.map(
        lambda p: (p.hostname or "").lower().startswith("www.")
    )
    data["https"] = parsed.map(lambda p: p.scheme.lower() == "https")
    data["has_path"] = parsed.map(lambda p: p.path not in ("", "/"))
    data["has_query"] = parsed.map(lambda p: bool(p.query))
    data["subdomains"] = parsed.map(
        lambda p: max(0, len((p.hostname or "").split(".")) - 2)
    )
    return data


def metrics(y_true, pred, model_name, subset):
    tn, fp, fn, tp = confusion_matrix(
        y_true, pred, labels=[0, 1]
    ).ravel()

    return {
        "model": model_name,
        "subset": subset,
        "rows": len(y_true),
        "legitimate_recall": recall_score(
            y_true, pred, pos_label=0, zero_division=0
        ),
        "phishing_recall": recall_score(
            y_true, pred, pos_label=1, zero_division=0
        ),
        "macro_f1": f1_score(
            y_true, pred, average="macro", zero_division=0
        ),
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


print("Loading external test data...")
data = pd.read_csv(TEST_FILE).dropna(subset=["url", "label"]).copy()
data["label"] = data["label"].astype(int)
data = data.drop_duplicates("url").reset_index(drop=True)

data["normalized"] = data["url"].map(normalize_url)
data["hostname"] = data["url"].map(get_host)

print("Building leakage reference sets...")
phius = pd.read_csv(PHIUSIIL_FILE, usecols=["url"])
legit = pd.read_csv(LEGIT_FILE, usecols=["url"])

reference_urls = set(phius["url"].dropna().astype(str))
reference_urls.update(legit["url"].dropna().astype(str))

reference_normalized = {normalize_url(u) for u in reference_urls}
reference_hosts = {get_host(u) for u in reference_urls}

data["exact_overlap"] = data["url"].astype(str).isin(reference_urls)
data["normalized_overlap"] = data["normalized"].isin(reference_normalized)

data["leakage_free"] = ~(
    data["exact_overlap"] | data["normalized_overlap"]
)

print(f"External unique rows: {len(data)}")
print(f"Exact overlap rows: {int(data['exact_overlap'].sum())}")
print(f"Normalized overlap rows: {int(data['normalized_overlap'].sum())}")
print(f"Leakage-screened rows: {int(data['leakage_free'].sum())}")

print("Extracting features...")
X = pd.DataFrame(
    [extract_features(u) for u in data["url"]]
)[FEATURE_COLUMNS]

all_metrics = []
all_predictions = []

for name, path in MODELS.items():
    print(f"\nEvaluating {name}...")
    model = joblib.load(path)
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    data[f"{name}_probability"] = probabilities
    data[f"{name}_prediction"] = predictions

    for subset_name, mask in [
        ("all_unique", pd.Series(True, index=data.index)),
        ("leakage_free", data["leakage_free"]),
    ]:
        subset = data.loc[mask]
        pred = predictions[mask.to_numpy()]
        y = subset["label"].to_numpy()

        result = metrics(y, pred, name, subset_name)
        all_metrics.append(result)

        print(f"\n{name} / {subset_name}")
        print("Confusion matrix:")
        print(confusion_matrix(y, pred, labels=[0, 1]))
        print(classification_report(
            y, pred,
            labels=[0, 1],
            target_names=["legitimate", "phishing"],
            digits=4,
            zero_division=0,
        ))

    fp_rows = data[
        data["leakage_free"]
        & (data["label"] == 0)
        & (data[f"{name}_prediction"] == 1)
    ].copy()

    for feature in ["www", "https", "has_path", "has_query", "subdomains"]:
        pass

    fp_rows = add_structure(fp_rows)
    fp_rows["model"] = name
    all_predictions.append(fp_rows)

pd.DataFrame(all_metrics).to_csv(
    OUT / "model_metrics.csv", index=False
)

if all_predictions:
    false_positives = pd.concat(all_predictions, ignore_index=True)
    print("Raw false-positive URLs not saved.")

    structure_rows = []
    for name in MODELS:
        fp = false_positives[false_positives["model"] == name]
        for feature in ["www", "https", "has_path", "has_query", "subdomains"]:
            for value, count in fp[feature].value_counts(dropna=False).items():
                structure_rows.append({
                    "model": name,
                    "feature": feature,
                    "value": value,
                    "false_positive_count": count,
                })

    pd.DataFrame(structure_rows).to_csv(
        OUT / "false_positive_structure.csv", index=False
    )

print("Raw row-level URL predictions not saved.")

print("\nSaved diagnostic reports to:", OUT)
