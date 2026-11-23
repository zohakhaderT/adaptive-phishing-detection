"""
Unit tests for drift evaluation metrics and sensitivity analysis.
"""

import numpy as np
import pandas as pd
import pytest

from evaluation.metrics import (
    calculate_drift_metrics,
    sweep_threshold_sensitivity,
)
from drift.stream_generator import generate_stream


def test_calculate_drift_metrics_perfect():
    """Verify metrics calculation when detection matches ground truth exactly."""
    records = [
        {"window_id": 1, "ground_truth_status": "stable", "drift_detected": False, "drift_score": 0.0, "feature_psi": {"f1": 0.0}},
        {"window_id": 2, "ground_truth_status": "stable", "drift_detected": False, "drift_score": 0.0, "feature_psi": {"f1": 0.0}},
        {"window_id": 3, "ground_truth_status": "drifted", "drift_detected": True, "drift_score": 0.5, "feature_psi": {"f1": 0.4}},
        {"window_id": 4, "ground_truth_status": "drifted", "drift_detected": True, "drift_score": 0.6, "feature_psi": {"f1": 0.5}},
    ]

    metrics = calculate_drift_metrics(records, drift_start_window=3)

    assert metrics["total_windows"] == 4
    assert metrics["stable_windows"] == 2
    assert metrics["drifted_windows"] == 2
    assert metrics["true_positives"] == 2
    assert metrics["false_positives"] == 0
    assert metrics["false_alarm_rate"] == 0.0
    assert metrics["detection_rate"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["f1_score"] == 1.0
    assert metrics["detection_delay"] == 0


def test_calculate_drift_metrics_with_delay_and_false_alarms():
    """Verify metrics calculation with delayed alert and false alarms."""
    records = [
        {"window_id": 1, "ground_truth_status": "stable", "drift_detected": True, "drift_score": 0.3, "feature_psi": {}},  # FP
        {"window_id": 2, "ground_truth_status": "stable", "drift_detected": False, "drift_score": 0.1, "feature_psi": {}}, # TN
        {"window_id": 3, "ground_truth_status": "drifted", "drift_detected": False, "drift_score": 0.2, "feature_psi": {}}, # FN
        {"window_id": 4, "ground_truth_status": "drifted", "drift_detected": True, "drift_score": 0.4, "feature_psi": {}},  # TP
    ]

    metrics = calculate_drift_metrics(records, drift_start_window=3)

    assert metrics["true_positives"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["true_negatives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["detection_rate"] == 0.5
    assert metrics["false_alarm_rate"] == 0.5
    # First alert in drifted regime was at window 4, onset was window 3 => delay = 1
    assert metrics["detection_delay"] == 1


def test_empty_records_raises_error():
    """Verify calculate_drift_metrics rejects empty list."""
    with pytest.raises(ValueError, match="must not be empty"):
        calculate_drift_metrics([])


def test_sweep_threshold_sensitivity():
    """Verify parameter sensitivity sweep grid execution."""
    rng = np.random.default_rng(42)
    cols = ["url_length", "hostname_length", "path_length", "query_length",
            "num_digits", "num_dots", "num_hyphens", "num_underscores",
            "num_at_symbols", "num_percent_symbols", "num_slashes",
            "num_query_parameters", "num_subdomains", "has_ip_address",
            "uses_https", "has_suspicious_keyword"]

    ref_data = pd.DataFrame({c: rng.integers(0, 50, 100) for c in cols})
    cur_data = pd.DataFrame({c: rng.integers(0, 50, 200) for c in cols})

    windows = list(generate_stream(cur_data, window_size=100, drift_type="sudden", drift_start_window=2))

    sweep_res = sweep_threshold_sensitivity(
        reference_data=ref_data,
        stream_windows=windows,
        psi_thresholds=[0.15, 0.25],
        drift_thresholds=[0.20, 0.30],
        drift_start_window=2,
    )

    assert len(sweep_res) == 4  # 2 * 2 combinations
    for item in sweep_res:
        assert "psi_feature_threshold" in item
        assert "drift_score_threshold" in item
        assert "detection_rate" in item
        assert "false_alarm_rate" in item
        assert "f1_score" in item
