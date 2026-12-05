import numpy as np
import pandas as pd
import pytest

from drift.config import DriftConfig, load_drift_config
from drift.drift_detector import (
    FEATURE_COLUMNS,
    _feature_psi,
    detect_drift,
)
from drift.stream_generator import generate_stream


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


def test_config_yaml_values_change_runtime_behavior(tmp_path):
    """Verify YAML/injected config values directly control detect_drift behavior (F-15)."""
    reference = make_features(rows=500, seed=42)
    current = reference.copy()
    # Controlled moderate shift on 4 features -> PSI around ~0.3-1.0, fraction_shifted = 4/16 = 0.25
    for col in ["url_length", "hostname_length", "path_length", "query_length"]:
        current[col] = current[col] + 15

    # Strict threshold in YAML flags drift; relaxed threshold does not
    strict_yaml = tmp_path / "strict.yaml"
    strict_yaml.write_text(
        "\n".join([
            "project:",
            "  random_seed: 42",
            "stream:",
            "  window_size: 250",
            "drift:",
            "  enabled: true",
            "  psi_feature_threshold: 0.05",
            "  drift_score_threshold: 0.20",
            "  bins: 10",
            "  epsilon: 1.0e-6",
            "  aggregation_method: fraction_shifted",
        ]),
        encoding="utf-8",
    )
    relaxed_yaml = tmp_path / "relaxed.yaml"
    relaxed_yaml.write_text(
        "\n".join([
            "project:",
            "  random_seed: 42",
            "stream:",
            "  window_size: 250",
            "drift:",
            "  enabled: true",
            "  psi_feature_threshold: 5.0",
            "  drift_score_threshold: 0.25",
            "  bins: 10",
            "  epsilon: 1.0e-6",
            "  aggregation_method: fraction_shifted",
        ]),
        encoding="utf-8",
    )

    res_strict = detect_drift(reference, current, window_id=1, config=strict_yaml)
    res_relaxed = detect_drift(reference, current, window_id=1, config=relaxed_yaml)

    assert res_strict["drift_detected"] is True
    assert res_relaxed["drift_detected"] is False
    assert res_strict["thresholds"]["psi_feature_threshold"] == 0.05
    assert res_relaxed["thresholds"]["psi_feature_threshold"] == 5.0

    # Disabled detector returns drift_detected=False even on extreme shift
    extreme = reference.copy()
    for col in FEATURE_COLUMNS:
        extreme[col] = extreme[col] + 1000
    res_disabled = detect_drift(
        reference,
        extreme,
        window_id=1,
        config={"drift": {"enabled": False}},
    )
    assert res_disabled["enabled"] is False
    assert res_disabled["drift_detected"] is False
    assert res_disabled["drift_score"] == 0.0

    # Aggregation method and bins/epsilon from config
    res_max = detect_drift(
        reference,
        current,
        window_id=1,
        config={"drift": {"aggregation_method": "max", "bins": 5, "epsilon": 1.0e-4}},
    )
    assert res_max["aggregation_method"] == "max"
    assert res_max["drift_score"] == res_max["max_psi"]

    # Explicit arguments override config values
    res_override = detect_drift(
        reference,
        current,
        window_id=1,
        psi_feature_threshold=0.05,
        drift_score_threshold=0.20,
        config=relaxed_yaml,
    )
    assert res_override["drift_detected"] is True


def test_config_validation_and_consistent_window_size(tmp_path):
    """Verify invalid YAML or config ranges raise clear errors and window_size stays aligned."""
    bad_yaml = tmp_path / "malformed.yaml"
    bad_yaml.write_text("drift:\n  enabled: [unclosed\n", encoding="utf-8")
    with pytest.raises(Exception):
        load_drift_config(bad_yaml)

    with pytest.raises(FileNotFoundError):
        load_drift_config(tmp_path / "does_not_exist.yaml")

    with pytest.raises(ValueError, match="bins"):
        load_drift_config({"drift": {"bins": 1}})

    with pytest.raises(TypeError, match="boolean"):
        load_drift_config({"drift": {"enabled": "yes"}})

    with pytest.raises(ValueError, match="window_size"):
        load_drift_config({"stream": {"window_size": 0}})

    cfg_path = tmp_path / "shared.yaml"
    cfg_path.write_text("stream:\n  window_size: 120\ndrift:\n  enabled: true\n", encoding="utf-8")
    cfg = load_drift_config(cfg_path)
    df = make_features(rows=360, seed=5)
    windows = list(generate_stream(df, config=cfg))
    assert [len(w["data"]) for w in windows] == [120, 120, 120]
    res = detect_drift(df.iloc[:120], windows[1]["data"], window_id=2, config=cfg)
    assert res["drift_detected"] is False


def test_canonical_feature_order_and_metadata_exclusion():
    """Verify PSI uses exact canonical feature order and excludes labels and metadata."""
    ref = make_features(rows=300, seed=1)
    cur = ref.copy()
    ref["label"] = 0
    cur["label"] = 1
    ref["source_row_id"] = np.arange(300)
    cur["source_row_id"] = np.arange(1000, 1300)

    res = detect_drift(ref, cur, window_id=1)
    assert list(res["feature_psi"].keys()) == FEATURE_COLUMNS
    assert "label" not in res["feature_psi"]
    assert "source_row_id" not in res["feature_psi"]
    assert res["drift_score"] == 0.0

    # Explicitly attempting to monitor label or source_row_id must fail
    with pytest.raises(ValueError, match="Non-feature column"):
        detect_drift(ref, cur, window_id=1, features=["url_length", "source_row_id"])
    with pytest.raises(ValueError, match="Non-feature column"):
        detect_drift(ref, cur, window_id=1, features=["url_length", "label"])


def test_config_driven_drift_score_threshold(tmp_path):
    """Verify F-26: config.drift_score_threshold controls drift_detected and explicit arg overrides config."""
    reference = make_features(rows=500, seed=42)
    current = reference.copy()
    # Shift exactly 3 of 16 features => drift_score = 3 / 16 = 0.1875
    for col in ["url_length", "hostname_length", "path_length"]:
        current[col] = current[col] + 1000

    low_yaml = tmp_path / "low_thresh.yaml"
    low_yaml.write_text("drift:\n  drift_score_threshold: 0.10\n", encoding="utf-8")
    high_yaml = tmp_path / "high_thresh.yaml"
    high_yaml.write_text("drift:\n  drift_score_threshold: 0.30\n", encoding="utf-8")

    res_low = detect_drift(reference, current, window_id=1, config=low_yaml)
    res_high = detect_drift(reference, current, window_id=1, config=high_yaml)

    assert res_low["drift_score"] == 0.1875
    assert res_high["drift_score"] == 0.1875
    assert res_low["drift_detected"] is True
    assert res_high["drift_detected"] is False
    assert res_low["thresholds"]["drift_score_threshold"] == 0.10
    assert res_high["thresholds"]["drift_score_threshold"] == 0.30

    # Explicit argument must override config in both directions
    res_override_true = detect_drift(
        reference, current, window_id=1, drift_score_threshold=0.10, config=high_yaml
    )
    res_override_false = detect_drift(
        reference, current, window_id=1, drift_score_threshold=0.30, config=low_yaml
    )
    assert res_override_true["drift_detected"] is True
    assert res_override_false["drift_detected"] is False


def test_nested_config_rejects_typos_and_preserves_other_sections():
    """Verify F-27: unknown keys in drift/stream/project raise ValueError while other sections stay untouched."""
    with pytest.raises(ValueError, match="Unknown key.*drift"):
        load_drift_config({"drift": {"psi_feature_treshold": 0.20}})

    with pytest.raises(ValueError, match="Unknown key.*stream"):
        load_drift_config({"stream": {"window_siz": 500}})

    with pytest.raises(ValueError, match="Unknown key.*project"):
        load_drift_config({"project": {"random_sed": 42}})

    # Shared config sections owned by other members must be accepted untouched
    cfg = load_drift_config({
        "project": {"name": "adaptive-phishing-detection", "random_seed": 42},
        "model": {"name": "xgboost"},
        "stream": {"window_size": 500},
        "drift": {"enabled": True, "drift_score_threshold": 0.25},
        "adaptation": {"enabled": True, "strategy": "replay"},
        "replay": {"buffer_size": 1000},
    })
    assert cfg.window_size == 500
    assert cfg.drift_score_threshold == 0.25


def test_drift_score_threshold_zero_rejected_and_monitored_features_validated(caplog):
    """Verify F-28: drift_score_threshold <= 0 is rejected, subset logs warning, and result includes monitored_features."""
    ref = make_features(rows=200, seed=1)
    cur = ref.copy()

    with pytest.raises(ValueError, match="drift_score_threshold.*between 0 and 1"):
        load_drift_config({"drift": {"drift_score_threshold": 0.0}})

    with pytest.raises(ValueError, match="drift_score_threshold must be between 0 and 1"):
        detect_drift(ref, cur, window_id=1, drift_score_threshold=0.0)

    # Non-canonical feature names are rejected in both config and detect_drift
    with pytest.raises(ValueError, match="Unexpected features"):
        load_drift_config({"drift": {"monitored_features": ["url_length", "bogus_col"]}})
    with pytest.raises(ValueError, match="Unexpected features"):
        detect_drift(ref, cur, window_id=1, features=["url_length", "bogus_col"])

    # Canonical subset logs a warning and is returned in monitored_features
    subset = ["url_length", "uses_https"]
    with caplog.at_level("WARNING"):
        cfg_sub = load_drift_config({"drift": {"monitored_features": subset}})
        res_sub = detect_drift(ref, cur, window_id=1, features=subset)
    assert "subset" in caplog.text.lower()
    assert cfg_sub.monitored_features == subset
    assert res_sub["monitored_features"] == subset

    # Disabled detector also returns monitored_features
    res_disabled = detect_drift(ref, cur, window_id=1, enabled=False)
    assert res_disabled["monitored_features"] == FEATURE_COLUMNS


def test_schema_matches_member1_feature_extractor():
    """Verify F-31: drift.schema.FEATURE_COLUMNS matches features.feature_extractor.FEATURE_COLUMNS when populated."""
    import drift.schema as drift_schema

    feature_extractor = pytest.importorskip("features.feature_extractor")
    m1_cols = getattr(feature_extractor, "FEATURE_COLUMNS", None)
    if not m1_cols:
        pytest.skip(
            "features.feature_extractor.FEATURE_COLUMNS is empty or not yet merged on this branch."
        )
    assert drift_schema.FEATURE_COLUMNS == list(m1_cols)


def test_schema_fallback_logs_warning_once_and_uses_m1_when_available(monkeypatch, caplog):
    """Verify F-31: fallback logs a one-time warning when M1 extractor is empty, and uses M1 list when populated."""
    import types
    import drift.schema as drift_schema

        # Force the fallback regardless of whether Member 1's real extractor is merged:
    # an empty stand-in module has no FEATURE_COLUMNS, so the loader must fall back.
    import sys
    import features

    empty_m1 = types.ModuleType("features.feature_extractor")
    monkeypatch.setitem(sys.modules, "features.feature_extractor", empty_m1)
    monkeypatch.setattr(features, "feature_extractor", empty_m1, raising=False)
    
    # 1. Reset one-time warning flag and verify fallback logs warning exactly once across two loads
    monkeypatch.setattr(drift_schema, "_FALLBACK_WARNING_EMITTED", False)
    with caplog.at_level("WARNING", logger="drift.schema"):
        cols1, src1 = drift_schema._load_canonical_feature_columns()
        cols2, src2 = drift_schema._load_canonical_feature_columns()

    assert src1 == "fallback_m1_schema"
    assert src2 == "fallback_m1_schema"
    assert cols1 == drift_schema._FALLBACK_FEATURE_COLUMNS
    fallback_warnings = [r for r in caplog.records if "fallback FEATURE_COLUMNS" in r.message]
    assert len(fallback_warnings) == 1

    # 2. When features.feature_extractor.FEATURE_COLUMNS is populated, loader returns it directly
    fake_m1 = types.ModuleType("features.feature_extractor")
    fake_m1.FEATURE_COLUMNS = list(drift_schema._FALLBACK_FEATURE_COLUMNS)
    import features
    monkeypatch.setattr(features, "feature_extractor", fake_m1, raising=False)
    import sys
    monkeypatch.setitem(sys.modules, "features.feature_extractor", fake_m1)

    cols_m1, src_m1 = drift_schema._load_canonical_feature_columns()
    assert src_m1 == "features.feature_extractor"
    assert cols_m1 == fake_m1.FEATURE_COLUMNS
