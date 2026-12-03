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
from collections.abc import Mapping
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drift.config import DriftConfig, load_drift_config
from drift.drift_detector import FEATURE_COLUMNS, detect_drift
from drift.stream_generator import generate_stream
from evaluation.metrics import calculate_drift_metrics

DEFAULT_SPLIT_INDICES_PATH = REPO_ROOT / "evaluation" / "split_indices.csv"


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


VALID_SPLIT_VARIANTS = frozenset({"baseline", "grouped"})


def load_held_out_test_indices(
    split_source: str | Path | pd.DataFrame,
    total_rows: int,
    *,
    split_variant: str = "grouped",
) -> tuple[list[int], set[int]]:
    """
    Parse and validate Member 1's train/test split indices without inventing a split.

    Supports:
    - Member 1's dual-variant format with `baseline_split` and/or `grouped_split`
      (selected via `split_variant` in {'baseline', 'grouped'}, default 'grouped').
    - A generic `split` / `partition` / `subset` column with values including
      'train'/'test' (or 'held_out'/'eval'), paired with an index column
      ('row_index', 'source_row_id', 'index', 'row_id') or row-aligned length.
    - A boolean `is_test` / `is_held_out` column.

    Raises ValueError if the split column is missing or ambiguous.

    Returns
    -------
    tuple[list[int], set[int]]
        (ordered held-out test row indices, set of training row indices).
    """
    if split_variant not in VALID_SPLIT_VARIANTS:
        raise ValueError(
            f"Invalid split_variant: {split_variant!r}. Choose from {sorted(VALID_SPLIT_VARIANTS)}."
        )

    if isinstance(split_source, pd.DataFrame):
        split_df = split_source.copy()
    else:
        split_path = Path(split_source)
        if not split_path.exists():
            raise FileNotFoundError(f"Split indices file not found: '{split_path}'.")
        split_df = pd.read_csv(split_path)

    if split_df.empty:
        raise ValueError("split_indices table must not be empty.")

    # Resolve row indices
    index_col = next(
        (c for c in ("row_index", "source_row_id", "index", "row_id") if c in split_df.columns),
        None,
    )
    if index_col is not None:
        raw_indices = pd.to_numeric(split_df[index_col], errors="raise")
        if (raw_indices % 1 != 0).any():
            raise ValueError(f"Split index column '{index_col}' must contain integer indices.")
        row_indices = [int(v) for v in raw_indices.tolist()]
    elif len(split_df) == total_rows:
        row_indices = list(range(total_rows))
    else:
        raise ValueError(
            "split_indices does not contain an explicit index column ('row_index', "
            "'source_row_id', 'index', 'row_id') and its row count "
            f"({len(split_df)}) does not match the dataset ({total_rows})."
        )

    if any(idx < 0 or idx >= total_rows for idx in row_indices):
        raise ValueError(f"split_indices contains out-of-bounds row indices for dataset of size {total_rows}.")
    if len(set(row_indices)) != len(row_indices):
        raise ValueError("split_indices contains duplicate row indices.")

    variant_cols = [c for c in ("baseline_split", "grouped_split") if c in split_df.columns]
    generic_cols = [c for c in ("split", "partition", "subset") if c in split_df.columns]
    bool_cols = [c for c in ("is_test", "is_held_out") if c in split_df.columns]

    present_groups = int(bool(variant_cols)) + int(bool(generic_cols)) + int(bool(bool_cols))
    if present_groups > 1:
        raise ValueError(
            "Ambiguous split columns in split_indices: found conflicting column groups "
            f"{variant_cols + generic_cols + bool_cols}."
        )
    if len(generic_cols) > 1:
        raise ValueError(
            f"Ambiguous split columns in split_indices: found multiple columns {generic_cols}."
        )
    if len(bool_cols) > 1:
        raise ValueError(
            f"Ambiguous boolean split columns in split_indices: found multiple columns {bool_cols}."
        )

    split_col: str | None = None
    bool_col: str | None = None
    if variant_cols:
        target_variant_col = f"{split_variant}_split"
        if target_variant_col not in split_df.columns:
            raise ValueError(
                f"Ambiguous or missing split variant: requested split_variant={split_variant!r} "
                f"requires column '{target_variant_col}', but only {variant_cols} were found."
            )
        split_col = target_variant_col
    elif generic_cols:
        split_col = generic_cols[0]
    elif bool_cols:
        bool_col = bool_cols[0]
    else:
        raise ValueError(
            "split_indices must contain 'baseline_split'/'grouped_split', "
            "a 'split'/'partition'/'subset' column, or a boolean 'is_test'/'is_held_out' column."
        )

    test_indices: list[int] = []
    train_indices: set[int] = set()

    if split_col is not None:
        labels = split_df[split_col].astype(str).str.strip().str.lower().tolist()
        for idx, tag in zip(row_indices, labels):
            if tag in {"test", "held_out", "eval"}:
                test_indices.append(idx)
            elif tag in {"train", "training"}:
                train_indices.add(idx)
            elif tag in {"val", "validation"}:
                # Validation rows are not test rows and should not be merged silently.
                train_indices.add(idx)
            else:
                raise ValueError(f"Unrecognized split label '{tag}' in column '{split_col}'.")
    elif bool_col is not None:
        flags = split_df[bool_col].tolist()
        for idx, flag in zip(row_indices, flags):
            if isinstance(flag, bool):
                is_test = flag
            elif str(flag).strip().lower() in {"true", "1", "yes"}:
                is_test = True
            elif str(flag).strip().lower() in {"false", "0", "no"}:
                is_test = False
            else:
                raise ValueError(f"Invalid boolean flag '{flag}' in column '{bool_col}'.")
            if is_test:
                test_indices.append(idx)
            else:
                train_indices.add(idx)

    if not test_indices:
        raise ValueError("split_indices contains zero held-out test rows.")
    if set(test_indices) & train_indices:
        raise ValueError("split_indices has overlapping train and test indices.")

    return test_indices, train_indices


def run_phiusiil_drift_validation(
    data_path: str,
    output_dir: str = "evaluation/results",
    window_size: int | None = None,
    total_windows: int = 10,
    drift_start_window: int = 5,
    psi_feature_threshold: float | None = None,
    drift_score_threshold: float | None = None,
    random_seed: int | None = None,
    *,
    split_indices_path: str | Path | None = None,
    split_indices: pd.DataFrame | None = None,
    split_variant: str = "grouped",
    require_split: bool | None = None,
    config: DriftConfig | Mapping[str, Any] | str | Path | None = None,
) -> dict[str, Any]:
    """
    Execute controlled drift validation on real dataset samples.

    Enforces held-out split filtering whenever `split_indices` / `split_indices_path`
    is provided or `evaluation/split_indices.csv` exists, and refuses to evaluate
    the repository's full PhiUSIIL dataset without a valid split file so training
    rows cannot leak into drift evaluation streams.
    """
    if split_variant not in VALID_SPLIT_VARIANTS:
        raise ValueError(
            f"Invalid split_variant: {split_variant!r}. Choose from {sorted(VALID_SPLIT_VARIANTS)}."
        )

    cfg = load_drift_config(
        config,
        overrides={
            "window_size": window_size,
            "psi_feature_threshold": psi_feature_threshold,
            "drift_score_threshold": drift_score_threshold,
            "random_seed": random_seed,
        },
    )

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
            f"    python experiments/validate_phiusiil_drift.py --data-path data/processed/features.csv\n"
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

    # Preserve original row identity BEFORE any split filtering.
    raw_with_ids = raw_df.copy()
    raw_with_ids["source_row_id"] = np.arange(len(raw_with_ids), dtype=int)

    cleaned_df, missing_cols = validate_feature_schema(raw_with_ids)
    if missing_cols:
        raise ValueError(
            f"Dataset is missing required URL lexical features: {missing_cols}. "
            f"Ensure Member 1's lexical extractor has processed the raw URLs."
        )

    # Resolve held-out evaluation split (F-13 leakage prevention)
    is_project_full_dataset = path.name in {"features.csv", "PhiUSIIL_Phishing_URL_Dataset.csv"}
    split_required = is_project_full_dataset if require_split is None else require_split

    resolved_split_source: str | Path | pd.DataFrame | None = None
    split_label = "unsplit_standalone_csv"

    if split_indices is not None:
        resolved_split_source = split_indices
        split_label = "provided_dataframe"
    elif split_indices_path is not None:
        resolved_split_source = Path(split_indices_path)
        split_label = str(resolved_split_source)
        if not resolved_split_source.exists():
            status_report = {
                "status": "pending_split",
                "message": (
                    f"Split indices file not found at '{resolved_split_source}'. "
                    "Refusing to invent a split or evaluate on unsplit training rows."
                ),
                "dataset_path": str(path),
                "expected_split_path": str(resolved_split_source),
            }
            with open(out_dir / "phiusiil_validation_status.json", "w", encoding="utf-8") as f:
                json.dump(status_report, f, indent=2)
            return status_report
    elif DEFAULT_SPLIT_INDICES_PATH.exists():
        resolved_split_source = DEFAULT_SPLIT_INDICES_PATH
        split_label = str(DEFAULT_SPLIT_INDICES_PATH)
    elif split_required:
        status_report = {
            "status": "pending_split",
            "message": (
                f"Held-out split file '{DEFAULT_SPLIT_INDICES_PATH}' is missing. "
                "Member 1 must export train/test split indices before running real-dataset "
                "drift validation so training rows cannot leak into evaluation streams."
            ),
            "dataset_path": str(path),
            "expected_split_path": str(DEFAULT_SPLIT_INDICES_PATH),
        }
        with open(out_dir / "phiusiil_validation_status.json", "w", encoding="utf-8") as f:
            json.dump(status_report, f, indent=2)
        return status_report

    monitored_features = list(cfg.monitored_features)
    train_indices: set[int] = set()
    exact_feature_overlap_count = 0

    if resolved_split_source is not None:
        test_indices, train_indices = load_held_out_test_indices(
            resolved_split_source,
            total_rows=len(cleaned_df),
            split_variant=split_variant,
        )
        eval_df = cleaned_df.iloc[test_indices].copy()
        held_out_only = True

        # Check exact feature-vector overlap between train and held-out sets for transparency.
        if train_indices:
            train_tuples = set(
                map(tuple, cleaned_df.iloc[sorted(train_indices)][monitored_features].to_numpy())
            )
            test_tuples = set(
                map(tuple, eval_df[monitored_features].to_numpy())
            )
            exact_feature_overlap_count = len(train_tuples & test_tuples)
    else:
        eval_df = cleaned_df.copy()
        held_out_only = False

    # Keep labels strictly separate from feature data.
    separated_labels = eval_df["label"].copy() if "label" in eval_df.columns else None

    needed_rows = cfg.window_size * (total_windows + 1)
    if len(eval_df) < needed_rows:
        raise ValueError(
            f"Evaluation split contains {len(eval_df)} rows; need at least {needed_rows} "
            f"for {total_windows} windows of size {cfg.window_size}."
        )

    # 1. Reference / Stream Split strictly from held-out evaluation rows
    # Keep source_row_id alongside features only for provenance tracking; PSI ignores non-feature columns.
    feature_and_id_cols = [*monitored_features, "source_row_id"]
    reference_full = eval_df.iloc[: cfg.window_size][feature_and_id_cols].copy()
    stream_source_full = eval_df.iloc[cfg.window_size : needed_rows][feature_and_id_cols].copy()

    reference_source_ids = set(reference_full["source_row_id"].tolist())
    stream_source_ids_all = set(stream_source_full["source_row_id"].tolist())
    if train_indices and (reference_source_ids & train_indices or stream_source_ids_all & train_indices):
        raise AssertionError("Training row index leaked into evaluation reference or stream!")

    reference_features = reference_full[monitored_features].copy()

    # 2. Inject controlled distribution shift on held-out real samples
    # Disclaimer: Controlled shift injection on real feature vectors, not genuine chronological drift
    stream_iter = generate_stream(
        data=stream_source_full,
        window_size=cfg.window_size,
        drift_type="sudden",
        drift_start_window=drift_start_window,
        random_seed=cfg.random_seed,
        config=cfg,
    )

    window_records = []
    emitted_source_ids: list[int] = []
    for w in stream_iter:
        w_id = w["window_id"]
        w_data_full = w["data"]
        w_source_ids = [int(v) for v in w_data_full["source_row_id"].tolist()]
        if train_indices and (set(w_source_ids) & train_indices):
            raise AssertionError(f"Training row index leaked into stream window {w_id}!")
        emitted_source_ids.extend(w_source_ids)

        w_features = w_data_full[monitored_features].copy()

        drift_res = detect_drift(
            reference_data=reference_features,
            current_window=w_features,
            window_id=w_id,
            config=cfg,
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
        "monitored_features": monitored_features,
        "window_size": cfg.window_size,
        "total_windows": total_windows,
        "drift_start_window": drift_start_window,
        "thresholds": {
            "psi_feature_threshold": cfg.psi_feature_threshold,
            "drift_score_threshold": cfg.drift_score_threshold,
        },
        "stream_provenance": {
            "experiment_paradigm": "synthetic_covariate_shift_on_real_feature_samples_not_chronological",
            "split_source": split_label,
            "split_variant": split_variant if resolved_split_source is not None else None,
            "held_out_only": held_out_only,
            "train_rows_excluded": len(train_indices),
            "evaluation_rows_available": len(eval_df),
            "labels_present_and_separated": separated_labels is not None,
            "exact_feature_overlap_with_train": exact_feature_overlap_count,
            "reference_row_count": len(reference_source_ids),
            "stream_row_count": len(emitted_source_ids),
            "train_leakage_detected": bool(train_indices and (set(emitted_source_ids) & train_indices)),
        },
        "metrics": metrics,
        "windows": window_records,
    }

    out_file = out_dir / "phiusiil_drift_validation.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(validation_results, f, indent=2)

    print("[+] Real-dataset validation completed successfully.")
    print(f"    Results saved to: {out_file}")
    return validation_results


def main():
    cfg = load_drift_config()
    parser = argparse.ArgumentParser(
        description="Validate PSI drift detection on empirical URL features from PhiUSIIL."
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/processed/features.csv",
        help="Path to the real PhiUSIIL CSV dataset.",
    )
    parser.add_argument(
        "--split-indices",
        type=str,
        default=str(DEFAULT_SPLIT_INDICES_PATH),
        help="Path to Member 1's train/test split_indices.csv.",
    )
    parser.add_argument(
        "--split-variant",
        type=str,
        default="grouped",
        choices=["baseline", "grouped"],
        help="Split column variant to use for Member 1 dual-split files (default: grouped).",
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
        default=cfg.window_size,
        help="Number of samples per stream window (defaults to config.yaml).",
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
        default=cfg.random_seed,
        help="Random seed for reproducibility (defaults to config.yaml).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to YAML configuration file.",
    )

    args = parser.parse_args()

    run_phiusiil_drift_validation(
        data_path=args.data_path,
        output_dir=args.output_dir,
        window_size=args.window_size,
        total_windows=args.total_windows,
        random_seed=args.seed,
        split_indices_path=args.split_indices,
        split_variant=args.split_variant,
        require_split=True,
        config=args.config,
    )


if __name__ == "__main__":
    main()
