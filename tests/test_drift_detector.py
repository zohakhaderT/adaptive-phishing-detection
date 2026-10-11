
import numpy as np
import pandas as pd
import pytest

from drift.drift_detector import FEATURE_COLUMNS, detect_drift


BINARY_FEATURES = {
    "has_ip_address",
    "uses_https",
    "has_suspicious_keyword",
}


def make_features(rows=500, seed=42):
    rng = np.random.default_rng(seed)
    values = {}

    for column in FEATURE_COLUMNS:
        if column in BINARY_FEATURES:
            values[column] = rng.integers(0, 2, rows)
        else:
            values[column] = rng.integers(0, 100, rows)

    return pd.DataFrame(values)


def test_identical_distributions_do_not_trigger_drift():
    reference = make_features()
    current = reference.copy()

    event = detect_drift(reference, current, window_id=1)

    assert event["drift_detected"] is False
    assert event["window_id"] == 1
    assert event["drift_score"] == 0.0


def test_large_feature_shifts_trigger_drift():
    reference = make_features()
    current = reference.copy()

    for column in [
        "url_length",
        "hostname_length",
        "path_length",
        "query_length",
    ]:
        current[column] = current[column] + 1000

    event = detect_drift(reference, current, window_id=7)

    assert event["drift_detected"] is True
    assert event["window_id"] == 7
    assert event["drift_score"] >= 0.25


def test_label_is_ignored():
    reference = make_features()
    current = reference.copy()

    reference["label"] = 0
    current["label"] = 1

    event = detect_drift(reference, current, window_id=2)

    assert event["drift_score"] == 0.0
    assert event["drift_detected"] is False


def test_missing_feature_raises_error():
    reference = make_features()
    current = reference.drop(columns=["url_length"])

    with pytest.raises(ValueError, match="missing features"):
        detect_drift(reference, current, window_id=1)
