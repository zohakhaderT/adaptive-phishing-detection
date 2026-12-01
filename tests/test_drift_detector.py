import numpy as np
import pandas as pd
import pytest

from drift.drift_detector import (
    FEATURE_COLUMNS,
    _feature_psi,
    detect_drift,
)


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


# =========================================================================
# Existing Tests (Preserved 100% for Backward Compatibility)
# =========================================================================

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


# =========================================================================
# New Comprehensive Tests for Member 2 Responsibilities
# =========================================================================

def test_detailed_output_structure():
    """Verify that detect_drift returns all required metadata and per-feature scores."""
    reference = make_features(rows=300, seed=10)
    current = make_features(rows=300, seed=20)

    event = detect_drift(reference, current, window_id=4)

    assert isinstance(event["drift_detected"], bool)
    assert event["window_id"] == 4
    assert isinstance(event["drift_score"], float)
    assert isinstance(event["feature_psi"], dict)
    assert len(event["feature_psi"]) == len(FEATURE_COLUMNS)
    assert isinstance(event["shifted_features"], list)
    assert isinstance(event["mean_psi"], float)
    assert isinstance(event["max_psi"], float)
    assert "thresholds" in event
    assert event["thresholds"]["psi_feature_threshold"] == 0.20
    assert event["thresholds"]["drift_score_threshold"] == 0.25
    assert event["aggregation_method"] == "fraction_shifted"

    for col in FEATURE_COLUMNS:
        assert col in event["feature_psi"]
        assert event["feature_psi"][col] >= 0.0


def test_identified_shifted_features():
    """Verify that specific shifted features are correctly identified in shifted_features."""
    reference = make_features(rows=500, seed=42)
    current = reference.copy()

    target_shifted = ["url_length", "path_length"]
    for col in target_shifted:
        current[col] = current[col] + 500

    event = detect_drift(
        reference,
        current,
        window_id=1,
        psi_feature_threshold=0.20,
    )

    for col in target_shifted:
        assert col in event["shifted_features"]
        assert event["feature_psi"][col] >= 0.20

    # Non-shifted features should remain low PSI
    for col in FEATURE_COLUMNS:
        if col not in target_shifted:
            assert col not in event["shifted_features"]
            assert event["feature_psi"][col] < 0.20


def test_aggregation_methods():
    """Verify support for 'fraction_shifted', 'mean', and 'max' aggregation."""
    reference = make_features(rows=500, seed=42)
    current = reference.copy()

    # Shift 4 out of 16 features (fraction = 4/16 = 0.25)
    for col in ["url_length", "hostname_length", "path_length", "query_length"]:
        current[col] = current[col] + 1000

    event_frac = detect_drift(
        reference, current, window_id=1, aggregation_method="fraction_shifted"
    )
    event_mean = detect_drift(
        reference, current, window_id=1, aggregation_method="mean"
    )
    event_max = detect_drift(
        reference, current, window_id=1, aggregation_method="max"
    )

    assert event_frac["drift_score"] == 0.25
    assert event_mean["drift_score"] == event_frac["mean_psi"]
    assert event_max["drift_score"] == event_frac["max_psi"]
    assert event_max["drift_score"] >= event_mean["drift_score"]


def test_custom_feature_subset():
    """Verify detect_drift works with custom subset of monitored features."""
    reference = make_features(rows=200, seed=1)
    current = reference.copy()

    custom_subset = ["url_length", "uses_https", "has_ip_address"]
    current["url_length"] = current["url_length"] + 200

    event = detect_drift(
        reference,
        current,
        window_id=5,
        features=custom_subset,
        psi_feature_threshold=0.20,
        drift_score_threshold=0.30,
    )

    assert list(event["feature_psi"].keys()) == custom_subset
    assert len(event["feature_psi"]) == 3
    assert event["shifted_features"] == ["url_length"]
    # 1 out of 3 features shifted => drift_score = 1/3 ~ 0.3333 >= 0.30 => drift_detected is True
    assert event["drift_score"] == 0.3333
    assert event["drift_detected"] is True


def test_constant_feature_handling():
    """Verify that constant features in reference are handled properly without division by zero."""
    ref_series = pd.Series([0] * 500)
    cur_identical = pd.Series([0] * 500)
    cur_shifted = pd.Series([1] * 500)

    # Identical constant features have zero PSI
    psi_identical = _feature_psi(ref_series, cur_identical)
    assert psi_identical == 0.0

    # Constant feature that completely flips exhibits high PSI
    psi_shifted = _feature_psi(ref_series, cur_shifted)
    assert psi_shifted > 1.0


def test_unseen_categories_handling():
    """Verify categorical binning handles novel/unseen categories in current window."""
    ref_series = pd.Series([0, 1] * 250)
    # Current has novel category 99
    cur_series = pd.Series([0, 1] * 200 + [99] * 100)

    psi = _feature_psi(ref_series, cur_series)
    assert psi > 0.0
    assert np.isfinite(psi)


def test_quantile_collapse_prevention():
    """Verify that skewed continuous features with collapsed quantiles are handled smoothly."""
    # 95% zeros, 5% positive values
    ref_data = np.zeros(1000)
    ref_data[950:] = np.arange(1, 51)
    ref_series = pd.Series(ref_data)

    cur_series = ref_series.copy()
    psi_same = _feature_psi(ref_series, cur_series)
    assert psi_same == 0.0

    # Massive shift in positive values
    cur_shifted = ref_series + 500
    psi_diff = _feature_psi(ref_series, cur_shifted)
    assert psi_diff > 0.5


def test_missing_and_nan_values_handled():
    """Verify that scattered NaNs and non-finite values are filtered into missing bucket without error."""
    ref_series = pd.Series([1.0, 2.0, np.nan, 4.0, np.inf, 5.0] * 50)
    cur_series = pd.Series([1.0, 2.0, 3.0, np.nan, 4.0, 5.0] * 50)

    psi = _feature_psi(ref_series, cur_series)
    assert np.isfinite(psi)
    assert psi >= 0.0


def test_identical_missing_value_proportions():
    """Verify that identical missing-value proportions between reference and current do not cause artificial drift."""
    # 20% missing values in both reference and current
    ref_values = [10.0, 20.0, 30.0, 40.0, np.nan] * 100
    cur_values = [10.0, 20.0, 30.0, 40.0, np.nan] * 100

    psi = _feature_psi(pd.Series(ref_values), pd.Series(cur_values))
    assert psi < 0.02


def test_increased_missing_value_proportion():
    """Verify that a surge in missing values in the current window is detected as feature drift."""
    # Reference has 0% missing values
    ref_values = [10.0, 20.0, 30.0, 40.0, 50.0] * 100
    # Current has 50% missing values
    cur_values = [10.0, 20.0, 30.0, 40.0, 50.0] * 50 + [np.nan] * 250

    psi = _feature_psi(pd.Series(ref_values), pd.Series(cur_values))
    assert psi > 0.20


def test_decreased_missing_value_proportion():
    """Verify that a significant drop in missing values between reference and current is detected."""
    # Reference has 40% missing values
    ref_values = [10.0, 20.0, 30.0, np.nan, np.nan] * 100
    # Current has 0% missing values
    cur_values = [10.0, 20.0, 30.0, 15.0, 25.0] * 100

    psi = _feature_psi(pd.Series(ref_values), pd.Series(cur_values))
    assert psi > 0.20


def test_entirely_missing_current_feature():
    """Verify that an entirely missing feature column in current data triggers high PSI without crashing."""
    ref_values = pd.Series(np.random.default_rng(42).integers(10, 50, 500).astype(float))
    cur_all_nan = pd.Series([np.nan] * 500)

    psi = _feature_psi(ref_values, cur_all_nan)
    assert np.isfinite(psi)
    assert psi > 0.50


def test_infinite_values_handled_as_missing():
    """Verify that +inf and -inf values are treated safely as non-finite/missing."""
    ref_values = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0] * 100)
    cur_values = pd.Series([1.0, 2.0, 3.0, np.inf, -np.inf] * 100)

    psi = _feature_psi(ref_values, cur_values)
    assert np.isfinite(psi)
    assert psi > 0.15


def test_empty_feature_raises_error():
    """Verify that zero-length reference or current data raises an informative ValueError."""
    with pytest.raises(ValueError, match="must not be empty"):
        _feature_psi(pd.Series([], dtype=float), pd.Series([1.0, 2.0]))


def test_input_validations():
    """Verify strict validation of input types, shapes, and threshold parameters."""
    ref = make_features(rows=100)
    cur = make_features(rows=100)

    # Non-DataFrame inputs
    with pytest.raises(TypeError, match="pandas DataFrames"):
        detect_drift([1, 2, 3], cur, window_id=1)
    with pytest.raises(TypeError, match="pandas DataFrames"):
        detect_drift(ref, [1, 2, 3], window_id=1)

    # Empty DataFrames
    with pytest.raises(ValueError, match="must not be empty"):
        detect_drift(pd.DataFrame(), cur, window_id=1)
    with pytest.raises(ValueError, match="must not be empty"):
        detect_drift(ref, pd.DataFrame(), window_id=1)

    # Threshold bounds
    with pytest.raises(ValueError, match="drift_score_threshold must be between 0 and 1"):
        detect_drift(ref, cur, window_id=1, drift_score_threshold=1.5)
    with pytest.raises(ValueError, match="drift_score_threshold must be between 0 and 1"):
        detect_drift(ref, cur, window_id=1, drift_score_threshold=-0.1)
    with pytest.raises(ValueError, match="psi_feature_threshold cannot be negative"):
        detect_drift(ref, cur, window_id=1, psi_feature_threshold=-0.05)

    # Invalid aggregation method
    with pytest.raises(ValueError, match="Invalid aggregation_method"):
        detect_drift(ref, cur, window_id=1, aggregation_method="median")

    # Invalid bins and epsilon
    with pytest.raises(ValueError, match="bins must be an integer >= 2"):
        detect_drift(ref, cur, window_id=1, bins=1)
    with pytest.raises(ValueError, match="epsilon must be positive"):
        detect_drift(ref, cur, window_id=1, epsilon=0.0)

    # Empty custom features list
    with pytest.raises(ValueError, match="features list must not be empty"):
        detect_drift(ref, cur, window_id=1, features=[])
