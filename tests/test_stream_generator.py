import numpy as np
import pandas as pd
import pytest

from drift.drift_detector import FEATURE_COLUMNS
from drift.stream_generator import (
    generate_stream,
    synthesize_feature_shift,
    window_to_adaptation_payload,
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

def test_gradual_drift_preserves_all_source_rows_without_duplicates():
    """Ensure gradual drift does not duplicate or skip source rows."""

    data = make_sample_dataset(rows=3000, seed=42)

    # Track original row identities.
    data["source_row_id"] = range(len(data))

    windows = list(
        generate_stream(
            data,
            window_size=500,
            drift_type="gradual",
            drift_start_window=2,
            drift_end_window=5,
            features_to_shift=["url_length"],
            random_seed=42,
        )
    )

    combined = pd.concat(
        [w["data"] for w in windows],
        ignore_index=True
    )

    source_ids = combined["source_row_id"].tolist()

    # Every original source row must appear exactly once.
    assert len(source_ids) == len(data)
    assert len(set(source_ids)) == len(data)
    assert sorted(source_ids) == list(range(len(data)))

    # Every window must retain its expected size.
    assert [len(w["data"]) for w in windows] == [500] * 6


def make_canonical_dataset(rows=1000, seed=42):
    rng = np.random.default_rng(seed)
    binary = {"has_ip_address", "uses_https", "has_suspicious_keyword"}
    return pd.DataFrame({
        col: (rng.integers(0, 2, rows) if col in binary else rng.integers(0, 60, rows))
        for col in FEATURE_COLUMNS
    })


def test_gradual_drift_no_overlap_per_window_and_exact_shift_proportions():
    """Verify baseline and shifted source slices do not overlap within each window and match shift ratios."""
    data = make_sample_dataset(rows=3000, seed=42)
    data["source_row_id"] = range(len(data))

    windows = list(
        generate_stream(
            data,
            window_size=500,
            drift_type="gradual",
            drift_start_window=2,
            drift_end_window=5,
            features_to_shift=["url_length"],
            random_seed=42,
        )
    )

    expected_ratios = [0.0, 0.25, 0.5, 0.75, 1.0, 1.0]
    assert [w["shift_ratio"] for w in windows] == expected_ratios
    assert [len(w["data"]) for w in windows] == [500] * 6

    for w, ratio in zip(windows, expected_ratios):
        expected_ids = list(range(w["start_index"], w["end_index"] + 1))
        actual_ids = w["data"]["source_row_id"].tolist()
        assert actual_ids == expected_ids

        # Verify shifted portion actually differs from baseline when ratio > 0
        if 0.0 < ratio < 1.0:
            n_shifted = int(round(ratio * 500))
            n_base = 500 - n_shifted
            base_part = w["data"].iloc[:n_base]
            shift_part = w["data"].iloc[n_base:]
            orig_base = data.iloc[w["start_index"] : w["start_index"] + n_base]
            assert base_part["url_length"].tolist() == orig_base["url_length"].tolist()
            assert shift_part["url_length"].mean() > orig_base["url_length"].mean()


def test_gradual_drift_final_partial_window_preserves_all_rows():
    """Verify gradual drift with a partial final window preserves all source rows without duplicates."""
    data = make_sample_dataset(rows=2750, seed=7)
    data["source_row_id"] = range(len(data))

    windows = list(
        generate_stream(
            data,
            window_size=500,
            drift_type="gradual",
            drift_start_window=2,
            drift_end_window=6,
            features_to_shift=["url_length"],
            random_seed=7,
        )
    )

    assert [len(w["data"]) for w in windows] == [500, 500, 500, 500, 500, 250]
    combined = pd.concat([w["data"] for w in windows], ignore_index=True)
    source_ids = combined["source_row_id"].tolist()
    assert len(source_ids) == 2750
    assert len(set(source_ids)) == 2750
    assert sorted(source_ids) == list(range(2750))


def test_independent_shifted_data_sequential_and_short_validation():
    """Verify independent shifted_data consumes disjoint slices and rejects insufficient length by default."""
    base = make_sample_dataset(rows=1000, seed=1)
    base["source_row_id"] = range(1000)

    # Gradual windows: W1 (0), W2 (0.25 -> 62 or 63), W3 (0.5 -> 125), W4 (1.0 -> 250)
    # Use window_size=250, drift_start=2, drift_end=4 -> ratios [0.0, 0.3333->83, 0.6667->167, 1.0->250] => 500 shifted rows needed
    shifted_enough = make_sample_dataset(rows=500, seed=2)
    shifted_enough["source_row_id"] = range(10000, 10500)

    windows = list(
        generate_stream(
            base,
            window_size=250,
            drift_type="gradual",
            drift_start_window=2,
            drift_end_window=4,
            shifted_data=shifted_enough,
            random_seed=42,
        )
    )
    shifted_used = [
        sid
        for w in windows
        for sid in w["data"]["source_row_id"].tolist()
        if sid >= 10000
    ]
    assert len(shifted_used) == 500
    assert len(set(shifted_used)) == 500

    # Shorter shifted_data must raise ValueError instead of silently wrapping around
    shifted_short = shifted_enough.iloc[:200].copy()
    with pytest.raises(ValueError, match="fewer than"):
        list(
            generate_stream(
                base,
                window_size=250,
                drift_type="gradual",
                drift_start_window=2,
                drift_end_window=4,
                shifted_data=shifted_short,
                random_seed=42,
            )
        )

    # Explicit opt-in to replacement sampling is deterministic with random_seed
    run_a = list(
        generate_stream(
            base,
            window_size=250,
            drift_type="gradual",
            drift_start_window=2,
            drift_end_window=4,
            shifted_data=shifted_short,
            allow_shifted_replacement=True,
            random_seed=99,
        )
    )
    run_b = list(
        generate_stream(
            base,
            window_size=250,
            drift_type="gradual",
            drift_start_window=2,
            drift_end_window=4,
            shifted_data=shifted_short,
            allow_shifted_replacement=True,
            random_seed=99,
        )
    )
    assert [len(w["data"]) for w in run_a] == [250, 250, 250, 250]
    pd.testing.assert_frame_equal(run_a[2]["data"], run_b[2]["data"])


def test_independent_shifted_data_schema_validation():
    """Verify independent shifted_data rejects missing or unexpected columns."""
    base = make_sample_dataset(rows=200, seed=1)
    bad_missing = base.drop(columns=["url_length"])
    with pytest.raises(ValueError, match="missing required columns"):
        list(generate_stream(base, window_size=100, drift_type="sudden", drift_start_window=2, shifted_data=bad_missing))

    bad_extra = base.copy()
    bad_extra["extra_col"] = 1
    with pytest.raises(ValueError, match="unexpected columns"):
        list(generate_stream(base, window_size=100, drift_type="sudden", drift_start_window=2, shifted_data=bad_extra))


def test_gradual_reproducibility_with_shuffle():
    """Verify gradual drift with shuffle_within_window is deterministic and preserves all rows."""
    data = make_sample_dataset(rows=1500, seed=3)
    data["source_row_id"] = range(len(data))

    run_a = list(
        generate_stream(
            data,
            window_size=500,
            drift_type="gradual",
            drift_start_window=1,
            drift_end_window=3,
            shuffle_within_window=True,
            random_seed=77,
        )
    )
    run_b = list(
        generate_stream(
            data,
            window_size=500,
            drift_type="gradual",
            drift_start_window=1,
            drift_end_window=3,
            shuffle_within_window=True,
            random_seed=77,
        )
    )
    for wa, wb in zip(run_a, run_b):
        pd.testing.assert_frame_equal(wa["data"], wb["data"])

    ids = pd.concat([w["data"] for w in run_a], ignore_index=True)["source_row_id"].tolist()
    assert sorted(ids) == list(range(1500))


def test_stream_uses_configured_window_size():
    """Verify generate_stream reads stream.window_size from injected configuration."""
    data = make_sample_dataset(rows=600, seed=11)
    windows = list(generate_stream(data, config={"stream": {"window_size": 150}}))
    assert [len(w["data"]) for w in windows] == [150, 150, 150, 150]


def test_window_to_adaptation_payload_valid_and_unlabeled():
    """Verify conversion of valid Member 2 window to adaptation payload preserving separation."""
    data = make_canonical_dataset(rows=100, seed=5)
    data["source_row_id"] = range(100)
    win = next(generate_stream(data, window_size=100, drift_type="sudden", drift_start_window=1))

    # Original window still keeps 'data' for backward compatibility
    assert "data" in win

    payload = window_to_adaptation_payload(win)
    assert payload["window_id"] == 1
    assert list(payload["features"].columns) == FEATURE_COLUMNS
    assert payload["features"].shape == (100, len(FEATURE_COLUMNS))
    assert "source_row_id" not in payload["features"].columns
    assert payload["labels"] is None
    assert payload["urls"] is None


def test_window_to_adaptation_payload_with_separate_urls_and_labels():
    """Verify URLs and labels remain separate from features and are never fabricated."""
    data = make_canonical_dataset(rows=50, seed=8)
    data["label"] = [0, 1] * 25
    data["url"] = [f"https://example{i}.com" for i in range(50)]
    win = next(generate_stream(data, window_size=50, drift_type="none"))

    payload = window_to_adaptation_payload(win)
    assert list(payload["features"].columns) == FEATURE_COLUMNS
    assert "label" not in payload["features"].columns
    assert "url" not in payload["features"].columns
    assert payload["urls"] == data["url"].tolist()
    assert payload["labels"].tolist() == data["label"].tolist()


def test_window_to_adaptation_payload_rejects_invalid_inputs():
    """Verify strict rejection of missing fields, unknown keys, and bad feature dimensions."""
    data = make_canonical_dataset(rows=40, seed=9)
    valid_win = next(generate_stream(data, window_size=40, drift_type="none"))

    # Missing required fields
    missing_win = {k: v for k, v in valid_win.items() if k != "window_id"}
    with pytest.raises(ValueError, match="Missing required stream window fields"):
        window_to_adaptation_payload(missing_win)

    # Unknown keys
    unknown_win = {**valid_win, "unexpected_key": 123}
    with pytest.raises(ValueError, match="Unknown stream window keys"):
        window_to_adaptation_payload(unknown_win)

    # Incorrect feature dimensions (missing feature)
    short_df = data.drop(columns=["url_length"])
    bad_dim_win = {**valid_win, "data": short_df}
    with pytest.raises(ValueError, match="missing required features"):
        window_to_adaptation_payload(bad_dim_win)

    # Incorrect feature dimensions (unexpected extra feature column)
    extra_df = data.copy()
    extra_df["extra_feature"] = 99
    extra_dim_win = {**valid_win, "data": extra_df}
    with pytest.raises(ValueError, match="unexpected columns"):
        window_to_adaptation_payload(extra_dim_win)
