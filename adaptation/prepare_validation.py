"""Create a reproducible feature-grouped validation set and safe baseline.

Run from the repository root after generating data/processed/features.csv:
    python -m adaptation.prepare_validation

The script reproduces Member 1's grouped 80/20 train/test split first. It then
reserves 20% of that grouped training partition for validation, grouped by exact
feature vectors. The original grouped test rows are never used for fitting or
validation-gate decisions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier

from features.feature_extractor import FEATURE_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "features.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "validation"
SEED = 42
MODEL_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "logloss",
    "random_state": SEED,
    "n_jobs": 1,
}


def prepare_validation(input_path: Path = DEFAULT_INPUT, output_dir: Path = DEFAULT_OUTPUT) -> dict:
    if not input_path.is_file():
        raise FileNotFoundError(f"Processed feature dataset not found: {input_path}")
    frame = pd.read_csv(input_path)
    missing = [column for column in FEATURE_COLUMNS + ["label"] if column not in frame.columns]
    if missing:
        raise ValueError(f"Input dataset is missing required columns: {missing}")

    raw_labels = pd.to_numeric(frame["label"], errors="coerce")
    if raw_labels.isna().any() or set(raw_labels.unique()) != {0, 1}:
        raise ValueError("Raw PhiUSIIL labels must contain exactly 0 and 1.")
    # Match Member 1: raw 0=phishing, raw 1=legitimate -> project 1=phishing.
    y = (raw_labels == 0).astype(int).to_numpy()
    X = frame.loc[:, FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Feature columns contain NaN or infinite values.")

    all_indices = np.arange(len(frame))
    groups = pd.factorize(pd.MultiIndex.from_frame(X))[0]
    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    grouped_train_idx, grouped_test_idx = next(outer.split(X, y, groups))

    inner = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    development_local, validation_local = next(
        inner.split(X.iloc[grouped_train_idx], y[grouped_train_idx], groups[grouped_train_idx])
    )
    development_idx = grouped_train_idx[development_local]
    validation_idx = grouped_train_idx[validation_local]

    development_groups = set(groups[development_idx].tolist())
    validation_groups = set(groups[validation_idx].tolist())
    if development_groups.intersection(validation_groups):
        raise RuntimeError("Feature-group overlap detected between development and validation rows.")
    if set(np.unique(y[development_idx]).tolist()) != {0, 1}:
        raise ValueError("Development training partition must contain both classes.")
    if set(np.unique(y[validation_idx]).tolist()) != {0, 1}:
        raise ValueError("Validation partition must contain both classes.")

    model = XGBClassifier(**MODEL_PARAMS)
    model.fit(X.iloc[development_idx], y[development_idx])

    output_dir.mkdir(parents=True, exist_ok=True)
    validation = X.iloc[validation_idx].copy()
    validation["label"] = y[validation_idx]
    validation.to_csv(output_dir / "validation.csv", index=False)
    joblib.dump(model, output_dir / "baseline_validation_safe.joblib")

    split = pd.DataFrame({"row_index": all_indices, "grouped_split": "train", "validation_split": "development"})
    split.loc[grouped_test_idx, "grouped_split"] = "test"
    split.loc[grouped_test_idx, "validation_split"] = "untouched_test"
    split.loc[validation_idx, "validation_split"] = "validation"
    split.to_csv(output_dir / "split_indices.csv", index=False)

    metadata = {
        "random_seed": SEED,
        "grouping": "identical 16-feature vectors",
        "original_grouped_train_rows": int(len(grouped_train_idx)),
        "original_grouped_test_rows": int(len(grouped_test_idx)),
        "development_train_rows": int(len(development_idx)),
        "validation_rows": int(len(validation_idx)),
        "development_class_counts": {str(k): int(v) for k, v in zip(*np.unique(y[development_idx], return_counts=True))},
        "validation_class_counts": {str(k): int(v) for k, v in zip(*np.unique(y[validation_idx], return_counts=True))},
        "model_parameters": MODEL_PARAMS,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(prepare_validation(args.input, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
