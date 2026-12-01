"""
PhiUSIIL Real-Dataset Drift Validation Module.

Validates the Member 2 PSI drift detector on empirical feature distributions
derived from the PhiUSIIL Phishing URL Dataset (or any real URL feature table).

Research & Methodology Constraints:
-----------------------------------
1. URL vs. Webpage Distinction:
   PhiUSIIL contains 54 features comprising URL lexical features, webpage/DOM features,
   and third-party lookups. In accordance with project architecture, Member 2 monitors
   ONLY pure URL-derived lexical features suitable for real-time gateway inference.
   Webpage content features (e.g., AnchorURL, IframeOrFrame, Popup) are excluded.
2. Controlled Shift, Not Chronological Claims:
   Static datasets lack authentic temporal ground truth. Controlled shifts are injected
   into real URL feature samples to benchmark detector sensitivity without falsely
   claiming that row ordering reflects genuine real-world temporal evolution.
3. No Data Leakage:
   Reference distributions (W_0) are derived strictly from the initial reference slice;
   streaming windows (W_t) are evaluated sequentially without lookahead bias.
4. Graceful Fallback:
   If the dataset is not present, reports input schema requirements and records validation
   as pending Member 1's dataset curation.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drift.drift_detector import FEATURE_COLUMNS, detect_drift
from drift.stream_generator import generate_stream, synthesize_feature_shift
from evaluation.metrics import calculate_drift_metrics


# Mapping from raw PhiUSIIL feature names to standardized project schema (if applicable)
raw_phiusiil_mapping = {
    "URLLength": "url_length",
    "DomainLength": "hostname_length",
    "PathLength": "path_length",
    "QueryLength": "query_length",
    "NoOfDigits": "num_digits",
    "NoOfDots": "num_dots",
    "NoOfHyphens": "num_hyphens",
    "NoOfUnderscores": "num_underscores",
    "NoOfAt": "num_at_symbols",
    "NoOfPercent": "num_percent_symbols",
    "NoOfSlashes": "num_slashes",
    "NoOfQueryParameters": "num_query_parameters",
    "NoOfSubDomain": "num_subdomains",
    "IsHTTPS": "uses_https",
    "HasIPAddress": "has_ip_address",
    "HasSuspiciousKeyword": "has_suspicious_keyword",
}

# Features that belong to webpage / DOM content and are excluded from URL-only gateway detection
WEBPAGE_CONTENT_FEATURES = [
    "AnchorURL",
    "ExternalFavicon",
    "IframeOrFrame",
    "LinksInScriptTags",
    "ServerFormHandler",
    "RightClickDisabled",
    "Popup",
    "SubmitInfoToEmail",
    "StatusBarModification",
    "DisablingRightClick",
    "Redirect",
    "OnMouseOver",
    "AgeOfDomain",
    "DNSRecord",
    "WebTraffic",
]


def validate_feature_schema(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Validate that the DataFrame contains the agreed URL lexical feature schema.
    Applies column normalization if raw PhiUSIIL column naming is detected.

    Returns
    -------
    tuple[pd.DataFrame, list[str]]
        Cleaned DataFrame with standardized column names and list of available monitored features.
    """
    cleaned_df = df.copy()

    # Check if raw PhiUSIIL names are present and rename them
    rename_dict = {}
    for raw_col, std_col in raw_phiusiil_mapping.items():
        if raw_col in cleaned_df.columns and std_col not in cleaned_df.columns:
            rename_dict[raw_col] = std_col
    if rename_dict:
        cleaned_df = cleaned_df.rename(columns=rename_dict)

    available_features = [col for col in FEATURE_COLUMNS if col in cleaned_df.columns]
    missing_features = [col for col in FEATURE_COLUMNS if col not in cleaned_df.columns]

    return cleaned_df, missing_features


def run_phiusiil_drift_validation(
    data_path: str,
    output_dir: str = "evaluation/results",
    window_size: int = 500,
    total_windows: int = 10,
    drift_start_window: int = 5,
    psi_feature_threshold: float = 0.20,
    drift_score_threshold: float = 0.25,
    random_seed: int = 42,
) -> dict[str, Any]:
    """
    Execute controlled drift validation on real dataset samples.
    """
    path = Path(data_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not path.exists():
        msg = (
            f"[!] Dataset file not found at: '{data_path}'.\n"
            f"[*] Real PhiUSIIL validation remains PENDING until Member 1 curates the dataset.\n"
            f"[*] Required lexical URL features ({len(FEATURE_COLUMNS)}):\n"
            f"    {', '.join(FEATURE_COLUMNS)}\n"
            f"[*] Note: Webpage content features are excluded to ensure URL-only gateway compatibility.\n"
            f"[*] Example execution command once available:\n"
            f"    python experiments/validate_phiusiil_drift.py --data-path data/raw/PhiUSIIL_Phishing_URL_Dataset.csv\n"
        )
        print(msg)

        status_report = {
            "status": "pending_dataset",
            "message": "Dataset not found at specified path.",
            "expected_path": str(path),
            "required_schema": FEATURE_COLUMNS,
            "excluded_webpage_features": WEBPAGE_CONTENT_FEATURES,
        }
        with open(out_dir / "phiusiil_validation_status.json", "w", encoding="utf-8") as f:
            json.dump(status_report, f, indent=2)
        return status_report

    print(f"[*] Loading dataset from: {path}...")
    raw_df = pd.read_csv(path)
    print(f"    Loaded {len(raw_df):,} rows and {len(raw_df.columns)} columns.")

    cleaned_df, missing_cols = validate_feature_schema(raw_df)
    if missing_cols:
        raise ValueError(
            f"Dataset is missing required URL lexical features: {missing_cols}. "
            f"Ensure Member 1's lexical extractor has processed the raw URLs."
        )

    needed_rows = window_size * (total_windows + 1)
    if len(cleaned_df) < needed_rows:
        raise ValueError(
            f"Dataset contains {len(cleaned_df)} rows; need at least {needed_rows} "
            f"for {total_windows} windows of size {window_size}."
        )

    # 1. Reference / Stream Split without data leakage
    # First window W_0 is baseline reference
    reference_data = cleaned_df.iloc[:window_size][FEATURE_COLUMNS].copy()
    stream_source = cleaned_df.iloc[window_size : needed_rows][FEATURE_COLUMNS].copy()

    # 2. Inject controlled distribution shift on real samples
    # Disclaimer: Controlled shift injection on real feature vectors, not genuine chronological drift
    stream_iter = generate_stream(
        data=stream_source,
        window_size=window_size,
        drift_type="sudden",
        drift_start_window=drift_start_window,
        random_seed=random_seed,
    )

    window_records = []
    for w in stream_iter:
        w_id = w["window_id"]
        w_data = w["data"]

        drift_res = detect_drift(
            reference_data=reference_data,
            current_window=w_data,
            window_id=w_id,
            psi_feature_threshold=psi_feature_threshold,
            drift_score_threshold=drift_score_threshold,
        )

        window_records.append({
            "window_id": w_id,
            "ground_truth_status": w["drift_status"],
            "drift_detected": drift_res["drift_detected"],
            "drift_score": drift_res["drift_score"],
            "feature_psi": drift_res["feature_psi"],
            "shifted_features": drift_res["shifted_features"],
            "mean_psi": drift_res["mean_psi"],
            "max_psi": drift_res["max_psi"],
        })

    metrics = calculate_drift_metrics(
        window_records=window_records,
        drift_start_window=drift_start_window,
    )

    validation_results = {
        "status": "completed",
        "dataset_path": str(path),
        "total_samples": len(raw_df),
        "monitored_features": FEATURE_COLUMNS,
        "window_size": window_size,
        "total_windows": total_windows,
        "drift_start_window": drift_start_window,
        "thresholds": {
            "psi_feature_threshold": psi_feature_threshold,
            "drift_score_threshold": drift_score_threshold,
        },
        "metrics": metrics,
        "windows": window_records,
    }

    out_file = out_dir / "phiusiil_drift_validation.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(validation_results, f, indent=2)

    print(f"[+] Real-dataset validation completed successfully.")
    print(f"    Results saved to: {out_file}")
    return validation_results


def main():
    parser = argparse.ArgumentParser(
        description="Validate PSI drift detection on empirical URL features from PhiUSIIL."
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/raw/PhiUSIIL_Phishing_URL_Dataset.csv",
        help="Path to the real PhiUSIIL CSV dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="evaluation/results",
        help="Directory to save validation outputs.",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=500,
        help="Number of samples per stream window.",
    )
    parser.add_argument(
        "--total-windows",
        type=int,
        default=10,
        help="Total number of stream windows to evaluate.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )

    args = parser.parse_args()

    run_phiusiil_drift_validation(
        data_path=args.data_path,
        output_dir=args.output_dir,
        window_size=args.window_size,
        total_windows=args.total_windows,
        random_seed=args.seed,
    )


if __name__ == "__main__":
    main()
