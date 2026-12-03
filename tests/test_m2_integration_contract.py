"""
End-to-End Integration Contract Tests for Member 2 -> Member 3 / Member 5.

Mirrors Member 3's expected `window_data` schema without importing Member 3 code.
"""

import numpy as np
import pandas as pd

from drift.config import load_drift_config
from drift.drift_detector import detect_drift
from drift.schema import FEATURE_COLUMNS
from drift.stream_generator import generate_stream, window_to_adaptation_payload
from experiments.calibrate_drift_thresholds import run_calibration


def _make_raw_phiusiil_window_df(rows: int = 100, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    binary = {"has_ip_address", "uses_https", "has_suspicious_keyword"}
    data = {
        col: (rng.integers(0, 2, rows) if col in binary else rng.integers(1, 60, rows))
        for col in FEATURE_COLUMNS
    }
    data["url"] = [f"https://example-{i}.test/page" for i in range(rows)]
    # Raw PhiUSIIL label convention: 0 = phishing, 1 = legitimate
    data["label"] = rng.integers(0, 2, rows)
    return pd.DataFrame(data)


def test_m2_to_m3_end_to_end_integration_contract():
    """Verify full M5 call order: load_drift_config -> generate_stream -> detect_drift -> window_to_adaptation_payload."""
    cfg = load_drift_config()
    raw_df = _make_raw_phiusiil_window_df(rows=cfg.window_size * 3, seed=101)
    reference_df = raw_df.iloc[: cfg.window_size][FEATURE_COLUMNS].copy()
    stream_df = raw_df.iloc[cfg.window_size :].copy()

    windows = list(
        generate_stream(
            stream_df,
            drift_type="sudden",
            drift_start_window=2,
            config=cfg,
        )
    )
    assert len(windows) == 2

    # Window 1: stable
    w1 = windows[0]
    drift_1 = detect_drift(reference_df, w1["data"], window_id=w1["window_id"], config=cfg)
    payload_1 = window_to_adaptation_payload(w1, label_convention="raw_phiusiil")

    assert drift_1["drift_detected"] is False
    assert drift_1["monitored_features"] == FEATURE_COLUMNS
    assert payload_1["window_id"] == 1
    assert isinstance(payload_1["features"], pd.DataFrame)
    assert list(payload_1["features"].columns) == FEATURE_COLUMNS
    assert payload_1["features"].shape == (cfg.window_size, 16)
    assert payload_1["urls_consistent"] is True
    assert isinstance(payload_1["urls"], list) and len(payload_1["urls"]) == cfg.window_size
    assert isinstance(payload_1["labels"], pd.Series)
    assert set(payload_1["labels"].unique()).issubset({0, 1})
    # Raw labels inverted to project convention (1 = phishing)
    assert payload_1["labels"].tolist() == (w1["data"]["label"] == 0).astype(int).tolist()

    # Window 2: synthetically drifted
    w2 = windows[1]
    drift_2 = detect_drift(reference_df, w2["data"], window_id=w2["window_id"], config=cfg)
    payload_2 = window_to_adaptation_payload(w2, label_convention="raw_phiusiil")

    assert drift_2["drift_detected"] is True
    assert payload_2["window_id"] == 2
    assert list(payload_2["features"].columns) == FEATURE_COLUMNS
    assert payload_2["features"].shape == (cfg.window_size, 16)
    assert payload_2["urls_consistent"] is False
    assert payload_2["urls"] is None
    assert payload_2["shifted_row_mask"] == [True] * cfg.window_size
    assert payload_2["labels"].tolist() == (w2["data"]["label"] == 0).astype(int).tolist()


def test_calibration_script_runs_on_synthetic_fixture(tmp_path):
    """Verify experiments/calibrate_drift_thresholds.py produces valid FAR/TPR calibration report."""
    df = _make_raw_phiusiil_window_df(rows=600, seed=7)
    csv_path = tmp_path / "features.csv"
    df.to_csv(csv_path, index=False)

    split_path = tmp_path / "split_indices.csv"
    pd.DataFrame({
        "row_index": np.arange(600),
        "baseline_split": ["train"] * 100 + ["test"] * 500,
        "grouped_split": ["train"] * 100 + ["test"] * 500,
    }).to_csv(split_path, index=False)

    out_dir = tmp_path / "calib_out"
    report = run_calibration(
        csv_path,
        split_indices_path=split_path,
        split_variant="grouped",
        output_dir=out_dir,
        reference_size=200,
        window_size=100,
        max_windows=3,
    )
    assert report["status"] == "completed"
    assert report["windows_evaluated"] == 3
    assert (out_dir / "drift_calibration_results.csv").exists()
    assert (out_dir / "drift_calibration_report.json").exists()

def test_payload_without_label_convention_fails_on_labelled_window():
    from drift.stream_generator import window_to_adaptation_payload
    import pytest
    from tests.test_stream_generator import make_canonical_dataset  # or reuse the helper this file already uses
    data = make_canonical_dataset(rows=20, seed=40)
    data["label"] = [0, 1] * 10
    win = next(generate_stream(data, window_size=20, drift_type="none"))
    with pytest.raises(ValueError, match="label_convention"):
        window_to_adaptation_payload(win)