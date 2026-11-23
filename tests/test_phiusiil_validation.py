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
