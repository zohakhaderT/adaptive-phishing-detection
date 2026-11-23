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


def test_recurring_episodes_detection_delays():
    """Verify separate detection delay calculation across multiple recurring drift episodes."""
    records = [
        {"window_id": 1, "ground_truth_status": "stable", "drift_detected": False, "drift_score": 0.0, "feature_psi": {}},
        {"window_id": 2, "ground_truth_status": "stable", "drift_detected": False, "drift_score": 0.0, "feature_psi": {}},
        # Episode 1: Windows 3-5 (alert immediately at onset W=3 -> delay 0)
        {"window_id": 3, "ground_truth_status": "drifted", "drift_detected": True, "drift_score": 0.4, "feature_psi": {}},
        {"window_id": 4, "ground_truth_status": "drifted", "drift_detected": True, "drift_score": 0.4, "feature_psi": {}},
        {"window_id": 5, "ground_truth_status": "drifted", "drift_detected": False, "drift_score": 0.1, "feature_psi": {}},
        # Stable interval: Windows 6-7
        {"window_id": 6, "ground_truth_status": "stable", "drift_detected": False, "drift_score": 0.0, "feature_psi": {}},
        {"window_id": 7, "ground_truth_status": "stable", "drift_detected": False, "drift_score": 0.0, "feature_psi": {}},
        # Episode 2: Windows 8-10 (alert delayed to W=9 -> delay = 9 - 8 = 1)
        {"window_id": 8, "ground_truth_status": "drifted", "drift_detected": False, "drift_score": 0.1, "feature_psi": {}},
        {"window_id": 9, "ground_truth_status": "drifted", "drift_detected": True, "drift_score": 0.4, "feature_psi": {}},
        {"window_id": 10, "ground_truth_status": "drifted", "drift_detected": False, "drift_score": 0.1, "feature_psi": {}},
    ]

    metrics = calculate_drift_metrics(records)

    assert len(metrics["episodes"]) == 2
    assert metrics["episodes"][0]["detection_delay"] == 0
    assert metrics["episodes"][1]["detection_delay"] == 1
    assert metrics["episode_delays"] == [0, 1]
    assert metrics["mean_detection_delay"] == 0.5
    assert len(metrics["missed_episodes"]) == 0


def test_recurring_episode_with_no_detection():
    """Verify tracking of missed recurring drift episodes."""
    records = [
        # Episode 1: Windows 1-2 (detected at W=1 -> delay 0)
        {"window_id": 1, "ground_truth_status": "drifted", "drift_detected": True, "drift_score": 0.4, "feature_psi": {}},
        {"window_id": 2, "ground_truth_status": "drifted", "drift_detected": False, "drift_score": 0.1, "feature_psi": {}},
        # Stable interval: Windows 3-4
        {"window_id": 3, "ground_truth_status": "stable", "drift_detected": False, "drift_score": 0.0, "feature_psi": {}},
        {"window_id": 4, "ground_truth_status": "stable", "drift_detected": False, "drift_score": 0.0, "feature_psi": {}},
        # Episode 2: Windows 5-6 (completely missed -> no alerts)
        {"window_id": 5, "ground_truth_status": "drifted", "drift_detected": False, "drift_score": 0.1, "feature_psi": {}},
        {"window_id": 6, "ground_truth_status": "drifted", "drift_detected": False, "drift_score": 0.1, "feature_psi": {}},
    ]

    metrics = calculate_drift_metrics(records)

    assert len(metrics["episodes"]) == 2
    assert metrics["episodes"][0]["detected"] is True
    assert metrics["episodes"][1]["detected"] is False
    assert len(metrics["missed_episodes"]) == 1
    assert metrics["missed_episodes"][0]["episode_id"] == 2
    assert metrics["episode_delays"] == [0]


def test_alert_before_drift_onset_not_counted_as_detection():
    """Verify that an alert occurring in a stable window prior to onset is not treated as a zero-delay detection."""
    records = [
        # Stable: Window 1 has a false alarm
        {"window_id": 1, "ground_truth_status": "stable", "drift_detected": True, "drift_score": 0.35, "feature_psi": {}},
        {"window_id": 2, "ground_truth_status": "stable", "drift_detected": False, "drift_score": 0.05, "feature_psi": {}},
        # Drift Episode starts at Window 3; actual detection fires at Window 4
        {"window_id": 3, "ground_truth_status": "drifted", "drift_detected": False, "drift_score": 0.15, "feature_psi": {}},
        {"window_id": 4, "ground_truth_status": "drifted", "drift_detected": True, "drift_score": 0.40, "feature_psi": {}},
    ]

    metrics = calculate_drift_metrics(records)

    # Window 1 is recorded as a False Positive
    assert metrics["false_positives"] == 1
    # Episode 1 onset is W=3, first alert inside episode is W=4 -> delay is 1 (not 0)
    assert metrics["episodes"][0]["detection_delay"] == 1
    assert metrics["detection_delay"] == 1


def test_multiple_alerts_within_one_drift_episode():
    """Verify that multiple alerts within an episode do not count as multiple episode detections."""
    records = [
        {"window_id": 1, "ground_truth_status": "stable", "drift_detected": False, "drift_score": 0.0, "feature_psi": {}},
        # Episode starts at W=2; alerts fire at W=3, W=4, W=5
        {"window_id": 2, "ground_truth_status": "drifted", "drift_detected": False, "drift_score": 0.1, "feature_psi": {}},
        {"window_id": 3, "ground_truth_status": "drifted", "drift_detected": True, "drift_score": 0.4, "feature_psi": {}},
        {"window_id": 4, "ground_truth_status": "drifted", "drift_detected": True, "drift_score": 0.4, "feature_psi": {}},
        {"window_id": 5, "ground_truth_status": "drifted", "drift_detected": True, "drift_score": 0.5, "feature_psi": {}},
    ]

    metrics = calculate_drift_metrics(records)

    assert len(metrics["episodes"]) == 1
    assert metrics["episodes"][0]["total_alerts"] == 3
    # Delay is determined by first alert: 3 - 2 = 1
    assert metrics["episodes"][0]["detection_delay"] == 1
    assert metrics["episode_delays"] == [1]
