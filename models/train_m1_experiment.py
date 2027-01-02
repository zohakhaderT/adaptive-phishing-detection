"""M1 experiment: varied URL augmentation + character n-gram vs 16-feature model.

    python -m models.train_m1_experiment

Saves candidate models to models/candidate/ without overwriting production models.
URLs are analysed as text only. Never open them.
"""
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from features.feature_extractor import FEATURE_COLUMNS, extract_features
from models.train import MODEL_PARAMS

PASS_CRITERIA = {
    "min_accuracy": 0.90,
    "max_fpr": 0.05,
    "min_phishing_recall": 0.90,
}


def normalize_url(url: str) -> str:
    s = str(url).strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", s):
        s = "http://" + s
    parsed = urlparse(s)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    if path == "/":
        path = ""
    query = f"?{parsed.query}" if parsed.query else ""
    return f"{scheme}://{host}{path}{query}"


def registered_domain(url: str) -> str:
    rest = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", "", str(url).strip())
    rest = re.sub(r"^www\d?\.", "", rest, flags=re.I)
    host = re.split(r"[/?#]", rest, maxsplit=1)[0].split("@")[-1].split(":")[0].lower()
    parts = host.split(".")
    if len(parts) >= 3 and parts[-2] in {"co", "com", "edu", "ac", "gov", "org", "net"}:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:]) if len(parts) >= 2 else host


def domain_bucket(name: str) -> int:
    return int(hashlib.md5(name.encode()).hexdigest(), 16) % 10


def augment_url_variants(df: pd.DataFrame, max_per_class: int = 15000, seed: int = 42) -> pd.DataFrame:
    """Generate train-only URL format variants for BOTH classes so formatting doesn't leak label."""
    rng = np.random.default_rng(seed)
    variants = []
    for label in (0, 1):
        sub = df[df["y"] == label]
        if len(sub) > max_per_class:
            sub = sub.sample(n=max_per_class, random_state=seed)
        for url in sub["url"]:
            s = str(url).strip()
            if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", s):
                s = "http://" + s
            parsed = urlparse(s)
            scheme = parsed.scheme or "https"
            host = parsed.hostname or ""
            if not host:
                continue
            choice = int(rng.integers(0, 4))
            if choice == 0:
                new_host = host[4:] if host.startswith("www.") else f"www.{host}"
                new_url = f"{scheme}://{new_host}{parsed.path or ''}"
            elif choice == 1:
                path = parsed.path or ""
                new_url = f"{scheme}://{host}{path.rstrip('/')}/"
            elif choice == 2:
                sep = "&" if parsed.query else "?"
                new_url = f"{s}{sep}ref=nav"
            else:
                path = parsed.path if parsed.path and parsed.path != "/" else "/index.html"
                new_url = f"{scheme}://{host}{path}"
            variants.append({"url": new_url, "y": label, "is_generated": True})
    return pd.DataFrame(variants)


def extract_16_features(urls) -> pd.DataFrame:
    return pd.DataFrame([extract_features(u) for u in urls], columns=FEATURE_COLUMNS)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    acc = float(accuracy_score(y_true, y_pred))
    phish_recall = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    legit_mask = y_true == 0
    fpr = float((y_pred[legit_mask] == 1).mean()) if legit_mask.any() else 0.0
    return {
        "n_total": int(len(y_true)),
        "n_legit": int((y_true == 0).sum()),
        "n_phishing": int((y_true == 1).sum()),
        "accuracy": round(acc, 4),
        "fpr": round(fpr, 4),
        "phishing_recall": round(phish_recall, 4),
    }


def main():
    # 1. Load sourced datasets
    phi_raw = pd.read_csv("data/processed/features.csv", usecols=["url", "label"])
    phi = pd.DataFrame({"url": phi_raw["url"], "y": 1 - phi_raw["label"]})  # 1 = phishing

    extra_legit = pd.read_csv("data/external/legit_urls.csv")["url"].dropna().unique()
    extra = pd.DataFrame({"url": extra_legit, "y": 0})

    url_phish = pd.read_csv("data/external/test_urls.csv").rename(columns={"label": "y"})[["url", "y"]]

    combined = pd.concat([phi, extra, url_phish], ignore_index=True)
    combined["norm_url"] = combined["url"].map(normalize_url)
    combined = combined.drop_duplicates("norm_url").reset_index(drop=True)
    combined["domain"] = combined["url"].map(registered_domain)

    # 2. Split by registered domain BEFORE augmentation (0-5 train, 6-7 val, 8-9 test)
    buckets = combined["domain"].map(domain_bucket)
    train_base = combined[buckets < 6].copy()
    val_df = combined[(buckets >= 6) & (buckets < 8)].copy()
    test_df = combined[buckets >= 8].copy()

    train_base["is_generated"] = False
    aug_df = augment_url_variants(train_base[["url", "y"]], max_per_class=10000, seed=42)
    train_df = pd.concat([train_base[["url", "y", "is_generated"]], aug_df], ignore_index=True)

    # 3. Train 16-feature XGBoost candidate
    x_train_16 = extract_16_features(train_df["url"])
    x_val_16 = extract_16_features(val_df["url"])
    x_test_16 = extract_16_features(test_df["url"])

    xgb_cand = XGBClassifier(**MODEL_PARAMS)
    xgb_cand.fit(x_train_16, train_df["y"].to_numpy())

    # 4. Tune and train character n-gram TF-IDF + LogisticRegression on train only, tune C on val
    best_c = 1.0
    best_val_acc = -1.0
    best_ngram = None
    for c_val in (0.5, 1.0, 2.0):
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=50000, sublinear_tf=True)),
            ("clf", LogisticRegression(C=c_val, max_iter=500, class_weight="balanced")),
        ])
        pipe.fit(train_df["url"], train_df["y"].to_numpy())
        val_pred = pipe.predict(val_df["url"])
        val_acc = accuracy_score(val_df["y"].to_numpy(), val_pred)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_c = c_val
            best_ngram = pipe

    # 5. Evaluate all models on identical unseen-domain test split
    current_xgb = XGBClassifier()
    current_xgb.load_model("models/xgboost_grouped.json")

    y_test = test_df["y"].to_numpy()
    results = {
        "pass_criteria": PASS_CRITERIA,
        "splits": {
            "train_real": int((~train_df["is_generated"]).sum()),
            "train_generated": int(train_df["is_generated"].sum()),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "best_ngram_C": best_c,
        "test_metrics": {
            "current_16feat": compute_metrics(y_test, (current_xgb.predict_proba(x_test_16)[:, 1] >= 0.5).astype(int)),
            "candidate_16feat": compute_metrics(y_test, (xgb_cand.predict_proba(x_test_16)[:, 1] >= 0.5).astype(int)),
            "candidate_ngram": compute_metrics(y_test, best_ngram.predict(test_df["url"])),
        },
    }

    for name, m in results["test_metrics"].items():
        m["passed"] = (
            m["accuracy"] >= PASS_CRITERIA["min_accuracy"]
            and m["fpr"] <= PASS_CRITERIA["max_fpr"]
            and m["phishing_recall"] >= PASS_CRITERIA["min_phishing_recall"]
        )

    Path("models/candidate").mkdir(parents=True, exist_ok=True)
    xgb_cand.save_model("models/candidate/xgboost_m1_varied.json")
    joblib.dump(best_ngram, "models/candidate/ngram_m1.joblib")
    Path("evaluation/m1_experiment_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
