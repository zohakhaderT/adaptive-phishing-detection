"""
Unit tests for the PhiUSIIL real-dataset drift validation workflow.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from drift.drift_detector import FEATURE_COLUMNS
from experiments.validate_phiusiil_drift import (
    load_held_out_test_indices,
    validate_feature_schema,
    run_phiusiil_drift_validation,
    WEBPAGE_CONTENT_FEATURES,
)


def test_validate_feature_schema_success():
    """Verify schema validation passes when all FEATURE_COLUMNS are present."""
    data = pd.DataFrame({col: [1, 2, 3] for col in FEATURE_COLUMNS})
    # Add a webpage feature that should be ignored
    data["AnchorURL"] = [0.1, 0.2, 0.3]

    cleaned_df, missing = validate_feature_schema(data)
    assert len(missing) == 0
    assert set(FEATURE_COLUMNS).issubset(cleaned_df.columns)


def test_validate_feature_schema_with_raw_phiusiil_names():
    """Verify mapping of raw PhiUSIIL column aliases to standardized schema."""
    raw_data = pd.DataFrame({
        "URLLength": [25, 30],
        "DomainLength": [12, 15],
        "PathLength": [5, 8],
        "QueryLength": [0, 5],
        "NoOfDigits": [1, 2],
        "NoOfDots": [2, 3],
        "NoOfHyphens": [0, 1],
        "NoOfUnderscores": [0, 0],
        "NoOfAt": [0, 0],
        "NoOfPercent": [0, 0],
        "NoOfSlashes": [3, 4],
        "NoOfQueryParameters": [0, 1],
        "NoOfSubDomain": [1, 2],
        "IsHTTPS": [1, 1],
        "HasIPAddress": [0, 0],
        "HasSuspiciousKeyword": [0, 0],
    })

    cleaned_df, missing = validate_feature_schema(raw_data)
    assert len(missing) == 0
    assert "url_length" in cleaned_df.columns
    assert "num_dots" in cleaned_df.columns
    assert "uses_https" in cleaned_df.columns


def test_validate_feature_schema_missing_columns():
    """Verify identification of missing lexical features."""
    partial_data = pd.DataFrame({"url_length": [10, 20], "num_dots": [1, 2]})
    cleaned_df, missing = validate_feature_schema(partial_data)
    assert len(missing) > 0
    assert "uses_https" in missing


def test_phiusiil_validation_pending_on_missing_file(tmp_path):
    """Verify graceful handling and pending status report when PhiUSIIL CSV is not found."""
    non_existent = str(tmp_path / "non_existent_phiusiil.csv")
    out_dir = str(tmp_path / "results")

    res = run_phiusiil_drift_validation(data_path=non_existent, output_dir=out_dir)

    assert res["status"] == "pending_dataset"
    assert "pending" in res["message"].lower() or "not found" in res["message"].lower()
    assert (Path(out_dir) / "phiusiil_validation_status.json").exists()


def test_phiusiil_validation_execution_with_real_csv(tmp_path):
    """Verify end-to-end execution of drift validation when dataset is provided."""
    rng = np.random.default_rng(42)
    n_rows = 3000
    df = pd.DataFrame({col: rng.integers(0, 50, n_rows) for col in FEATURE_COLUMNS})
    csv_path = tmp_path / "test_phiusiil.csv"
    df.to_csv(csv_path, index=False)
    out_dir = str(tmp_path / "results")

    res = run_phiusiil_drift_validation(
        data_path=str(csv_path),
        output_dir=out_dir,
        window_size=300,
        total_windows=5,
        drift_start_window=3,
        random_seed=42,
    )

    assert res["status"] == "completed"
    assert res["window_size"] == 300
    assert res["total_windows"] == 5
    assert len(res["windows"]) == 5
    assert (Path(out_dir) / "phiusiil_drift_validation.json").exists()


def test_phiusiil_validation_enforces_held_out_split_and_prevents_train_leakage(tmp_path):
    """Verify training indices from split_indices.csv are strictly excluded from evaluation streams (F-13)."""
    rng = np.random.default_rng(123)
    n_rows = 2400
    df = pd.DataFrame({col: rng.integers(0, 50, n_rows) for col in FEATURE_COLUMNS})
    df["label"] = rng.integers(0, 2, n_rows)

    # First 1200 rows are training rows (with huge outlier values that would shift PSI if leaked),
    # last 1200 rows are held-out test rows.
    df.loc[:1199, "url_length"] = 9999

    csv_path = tmp_path / "features.csv"
    df.to_csv(csv_path, index=False)

    split_df = pd.DataFrame({
        "row_index": np.arange(n_rows),
        "split": ["train"] * 1200 + ["test"] * 1200,
    })
    split_path = tmp_path / "split_indices.csv"
    split_df.to_csv(split_path, index=False)

    out_dir = str(tmp_path / "results")
    res = run_phiusiil_drift_validation(
        data_path=str(csv_path),
        output_dir=out_dir,
        window_size=200,
        total_windows=5,
        drift_start_window=3,
        random_seed=42,
        split_indices_path=split_path,
    )

    assert res["status"] == "completed"
    prov = res["stream_provenance"]
    assert prov["held_out_only"] is True
    assert prov["train_rows_excluded"] == 1200
    assert prov["evaluation_rows_available"] == 1200
    assert prov["labels_present_and_separated"] is True
    assert prov["train_leakage_detected"] is False
    # Pre-drift windows (W1, W2) must have 0 false alarms since train outliers (9999) were excluded
    assert res["windows"][0]["drift_detected"] is False
    assert res["windows"][1]["drift_detected"] is False
    assert "label" not in res["monitored_features"]
    assert "source_row_id" not in res["monitored_features"]


def test_phiusiil_validation_refuses_unsplit_project_dataset(tmp_path):
    """Verify full features.csv refuses to run when split_indices.csv is missing instead of inventing a split."""
    rng = np.random.default_rng(7)
    df = pd.DataFrame({col: rng.integers(0, 50, 1000) for col in FEATURE_COLUMNS})
    csv_path = tmp_path / "features.csv"
    df.to_csv(csv_path, index=False)

    res = run_phiusiil_drift_validation(
        data_path=str(csv_path),
        output_dir=str(tmp_path / "out"),
        window_size=100,
        total_windows=5,
    )
    assert res["status"] == "pending_split"
    assert "split" in res["message"].lower()


def test_load_held_out_test_indices_rejects_invalid_splits():
    """Verify malformed split tables are rejected rather than silently misparsed."""
    bad_empty = pd.DataFrame()
    with pytest.raises(ValueError, match="must not be empty"):
        load_held_out_test_indices(bad_empty, total_rows=10)

    bad_no_test = pd.DataFrame({"row_index": [0, 1, 2], "split": ["train", "train", "train"]})
    with pytest.raises(ValueError, match="zero held-out test rows"):
        load_held_out_test_indices(bad_no_test, total_rows=10)

    bad_oob = pd.DataFrame({"row_index": [0, 99], "split": ["train", "test"]})
    with pytest.raises(ValueError, match="out-of-bounds"):
        load_held_out_test_indices(bad_oob, total_rows=10)
