import numpy as np
import pandas as pd
import pytest

from drift.stream_generator import (
    generate_stream,
    synthesize_feature_shift,
)


# =========================================================================
# Existing Tests (Preserved 100% for Backward Compatibility)
# =========================================================================

def test_stream_splits_data_into_windows():
    data = pd.DataFrame({"url_length": range(1200)})

    windows = list(generate_stream(data, window_size=500))

    assert [len(w["data"]) for w in windows] == [500, 500, 200]
    assert [w["window_id"] for w in windows] == [1, 2, 3]


def test_stream_preserves_all_rows():
    data = pd.DataFrame({"url_length": range(1200)})

    windows = list(generate_stream(data, window_size=500))
    combined = pd.concat([w["data"] for w in windows])

    assert len(combined) == len(data)
    assert combined["url_length"].tolist() == data["url_length"].tolist()


def test_invalid_window_size():
    data = pd.DataFrame({"url_length": [10, 20]})

    with pytest.raises(ValueError):
        list(generate_stream(data, window_size=0))


def test_empty_data():
    data = pd.DataFrame({"url_length": []})

    assert list(generate_stream(data, window_size=500)) == []


# =========================================================================
# New Comprehensive Tests for Controlled Drift Simulation
# =========================================================================

def make_sample_dataset(rows=2000, seed=42):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "url_length": rng.integers(20, 80, rows),
        "path_length": rng.integers(5, 40, rows),
        "query_length": rng.integers(0, 30, rows),
        "num_dots": rng.integers(1, 4, rows),
        "num_hyphens": rng.integers(0, 3, rows),
        "num_percent_symbols": rng.integers(0, 2, rows),
        "num_query_parameters": rng.integers(0, 4, rows),
        "num_subdomains": rng.integers(0, 3, rows),
        "uses_https": rng.integers(0, 2, rows),
        "has_ip_address": rng.choice([0, 1], p=[0.95, 0.05], size=rows),
        "has_suspicious_keyword": rng.choice([0, 1], p=[0.90, 0.10], size=rows),
    })


def test_sudden_drift_injection():
    """Verify sudden distribution shift abrupt transition at specified window."""
    data = make_sample_dataset(rows=2000, seed=10)
    windows = list(
        generate_stream(
            data,
            window_size=400,
            drift_type="sudden",
            drift_start_window=3,
            random_seed=42,
        )
    )

    assert len(windows) == 5

    # Windows 1 and 2 must be stable baseline
    for w in windows[:2]:
        assert w["drift_status"] == "stable"
        assert w["shift_ratio"] == 0.0

    # Windows 3, 4, 5 must be shifted
    for w in windows[2:]:
        assert w["drift_status"] == "drifted"
        assert w["shift_ratio"] == 1.0

    # Shifted window 3 should have noticeably higher mean url_length than stable window 1
    assert windows[2]["data"]["url_length"].mean() > windows[0]["data"]["url_length"].mean()


def test_gradual_drift_injection():
    """Verify gradual linear transition from baseline to shifted distribution."""
    data = make_sample_dataset(rows=3000, seed=15)
    windows = list(
        generate_stream(
            data,
            window_size=500,
            drift_type="gradual",
            drift_start_window=2,
            drift_end_window=5,
            random_seed=42,
        )
    )

    assert len(windows) == 6

    # Window 1: Stable
    assert windows[0]["drift_status"] == "stable"
    assert windows[0]["shift_ratio"] == 0.0

    # Windows 2, 3, 4: Transitioning with monotonically increasing shift_ratio
    ratios = [w["shift_ratio"] for w in windows[1:4]]
    assert windows[1]["drift_status"] == "transitioning"
    assert windows[2]["drift_status"] == "transitioning"
    assert windows[3]["drift_status"] == "transitioning"
    assert ratios[0] < ratios[1] < ratios[2]

    # Windows 5, 6: Completely drifted
    assert windows[4]["drift_status"] == "drifted"
    assert windows[4]["shift_ratio"] == 1.0
    assert windows[5]["drift_status"] == "drifted"
    assert windows[5]["shift_ratio"] == 1.0


def test_recurring_drift_injection():
    """Verify recurring cyclic distribution shift pattern."""
    data = make_sample_dataset(rows=2400, seed=20)
    windows = list(
        generate_stream(
            data,
            window_size=400,
            drift_type="recurring",
            recurrence_period=2,
            random_seed=42,
        )
    )

    assert len(windows) == 6

    # Windows 1-2: stable
    assert windows[0]["drift_status"] == "stable"
    assert windows[1]["drift_status"] == "stable"

    # Windows 3-4: drifted
    assert windows[2]["drift_status"] == "drifted"
    assert windows[3]["drift_status"] == "drifted"

    # Windows 5-6: stable
    assert windows[4]["drift_status"] == "stable"
    assert windows[5]["drift_status"] == "stable"


def test_random_seed_reproducibility():
    """Verify exact reproducibility when using identical random seeds."""
    data = make_sample_dataset(rows=1000, seed=1)

    run_a = list(
        generate_stream(
            data,
            window_size=500,
            drift_type="sudden",
            drift_start_window=2,
            random_seed=1234,
        )
    )
    run_b = list(
        generate_stream(
            data,
            window_size=500,
            drift_type="sudden",
            drift_start_window=2,
            random_seed=1234,
        )
    )

    pd.testing.assert_frame_equal(run_a[1]["data"], run_b[1]["data"])


def test_synthesize_feature_shift():
    """Verify synthesize_feature_shift perturbations and boundary conditions."""
    data = make_sample_dataset(rows=300, seed=5)
    shifted = synthesize_feature_shift(
        data,
        features_to_shift=["url_length", "uses_https"],
        shift_magnitude=2.0,
        random_seed=42,
    )

    assert len(shifted) == len(data)
    assert set(shifted.columns) == set(data.columns)

    # Shifted feature should show increased mean
    assert shifted["url_length"].mean() > data["url_length"].mean()

    # Binary features remain strictly in {0, 1}
    assert set(shifted["uses_https"].unique()).issubset({0, 1})
    assert set(shifted["has_ip_address"].unique()).issubset({0, 1})

    # Non-negative values preserved
    assert (shifted["url_length"] >= 0).all()
    assert (shifted["path_length"] >= 0).all()


def test_stream_generator_validation():
    """Verify validation of parameters in generate_stream."""
    data = make_sample_dataset(rows=100)

    with pytest.raises(TypeError, match="must be a pandas DataFrame"):
        list(generate_stream([1, 2, 3], window_size=50))

    with pytest.raises(ValueError, match="Invalid drift_type"):
        list(generate_stream(data, window_size=50, drift_type="unknown"))

    with pytest.raises(ValueError, match="drift_start_window must be >= 1"):
        list(generate_stream(data, window_size=50, drift_type="sudden", drift_start_window=0))

    with pytest.raises(ValueError, match="drift_end_window cannot be less than"):
        list(generate_stream(
            data,
            window_size=50,
            drift_type="gradual",
            drift_start_window=5,
            drift_end_window=3,
        ))

    with pytest.raises(ValueError, match="recurrence_period must be >= 1"):
        list(generate_stream(
            data,
            window_size=50,
            drift_type="recurring",
            recurrence_period=0,
        ))

    with pytest.raises(ValueError, match="shifted_data must be a non-empty"):
        list(generate_stream(
            data,
            window_size=50,
            drift_type="sudden",
            shifted_data=pd.DataFrame(),
        ))
