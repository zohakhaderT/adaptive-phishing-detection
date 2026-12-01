"""
Stream Generator Module for Adaptive Phishing URL Detection.

Supports:
1. Sequential windowing over stationary data streams.
2. Controlled simulation of sudden, gradual, and recurring feature distribution shifts.
3. Realistic lexical evasion feature shifts preserving schema and data types.
4. Deterministic reproducibility using random seeds.
"""

from collections.abc import Iterator
from typing import Any
import numpy as np
import pandas as pd


def synthesize_feature_shift(
    data: pd.DataFrame,
    features_to_shift: list[str] | None = None,
    shift_magnitude: float = 1.5,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Synthesize realistic lexical feature distribution shifts on phishing/URL data.

    Simulates tactical evasions employed by phishing adversaries:
    - Path and URL length expansion (obfuscation, deeply nested directories).
    - Query parameter multiplication and percent-encoding inflation.
    - Subdomain bloat (subdomain hijacking, free subdomains).
    - Dot and hyphen additions (brand impersonation).

    Parameters
    ----------
    data : pd.DataFrame
        Baseline feature dataset.
    features_to_shift : list[str] | None, default=None
        Subset of features to perturb. If None, shifts a representative subset
        of key lexical evasion indicators.
    shift_magnitude : float, default=1.5
        Scale factor for the distribution shift.
    random_seed : int, default=42
        Seed for reproducible noise generation.

    Returns
    -------
    pd.DataFrame
        New DataFrame with shifted feature distributions.
    """
    rng = np.random.default_rng(random_seed)
    shifted = data.copy()

    default_shift_cols = [
        "url_length",
        "path_length",
        "query_length",
        "num_dots",
        "num_hyphens",
        "num_percent_symbols",
        "num_query_parameters",
        "num_subdomains",
    ]

    target_cols = [
        c for c in (features_to_shift or default_shift_cols)
        if c in shifted.columns
    ]

    for col in target_cols:
        col_series = pd.to_numeric(shifted[col], errors="coerce").fillna(0)
        mean_val = float(col_series.mean())
        std_val = float(col_series.std()) if float(col_series.std()) > 0 else 1.0

        if col in {"has_ip_address", "uses_https", "has_suspicious_keyword"}:
            # Binary flip with biased probability
            flip_prob = min(0.8, 0.2 * shift_magnitude)
            flips = rng.random(len(shifted)) < flip_prob
            shifted[col] = np.where(flips, 1 - col_series.astype(int), col_series.astype(int))
        else:
            # Additive and multiplicative shift with positive floor
            delta = rng.normal(
                loc=mean_val * (shift_magnitude - 1.0) + std_val,
                scale=std_val * 0.5,
                size=len(shifted),
            )
            shifted_vals = np.maximum(0, col_series + np.maximum(0, delta))
            # Preserve integer type if original was integer-like
            if np.issubdtype(col_series.dtype, np.integer) or (col_series % 1 == 0).all():
                shifted[col] = np.round(shifted_vals).astype(int)
            else:
                shifted[col] = shifted_vals

    return shifted


def generate_stream(
    data: pd.DataFrame,
    window_size: int = 500,
    drift_type: str = "none",
    drift_start_window: int = 5,
    drift_end_window: int | None = None,
    recurrence_period: int = 4,
    shifted_data: pd.DataFrame | None = None,
    features_to_shift: list[str] | None = None,
    shift_magnitude: float = 1.5,
    random_seed: int = 42,
    shuffle_within_window: bool = False,
) -> Iterator[dict[str, Any]]:
    """
    Generate sequential data stream windows with optional controlled drift injection.

    Parameters
    ----------
    data : pd.DataFrame
        Baseline reference / historical data stream.
    window_size : int, default=500
        Number of samples per stream window.
    drift_type : str, default="none"
        Type of distribution shift to simulate:
        - "none": Stationary stream (baseline).
        - "sudden": Abrupt shift starting at drift_start_window.
        - "gradual": Smooth transition from drift_start_window to drift_end_window.
        - "recurring": Periodic oscillation between baseline and shifted distributions.
    drift_start_window : int, default=5
        Window ID where distribution shift begins.
    drift_end_window : int | None, default=None
        Window ID where gradual transition reaches 100% shifted.
        If None, defaults to drift_start_window + 4.
    recurrence_period : int, default=4
        Window cycle duration for recurring drift.
    shifted_data : pd.DataFrame | None, default=None
        Alternative dataset representing the shifted distribution.
        If None and drift is enabled, synthesizes feature shifts from data.
    features_to_shift : list[str] | None, default=None
        Features to perturb when synthesizing feature shifts.
    shift_magnitude : float, default=1.5
        Magnitude of synthetic shift.
    random_seed : int, default=42
        Seed for reproducible sampling and perturbations.
    shuffle_within_window : bool, default=False
        Whether to shuffle samples within each window.

    Yields
    ------
    dict[str, Any]
        Dictionary for each window containing:
        - window_id: int (1-based)
        - start_index: int
        - end_index: int
        - data: pd.DataFrame of size <= window_size
        - drift_type: str (only when drift_type != "none")
        - shift_ratio: float (proportion of shifted samples in this window)
        - drift_status: str ("stable", "transitioning", "drifted", "recurring")
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")

    if window_size <= 0:
        raise ValueError("window_size must be greater than zero")

    valid_drift_types = {"none", "sudden", "gradual", "recurring"}
    if drift_type not in valid_drift_types:
        raise ValueError(
            f"Invalid drift_type: '{drift_type}'. Choose from {sorted(valid_drift_types)}."
        )

    if drift_start_window < 1:
        raise ValueError("drift_start_window must be >= 1")

    if drift_end_window is not None and drift_end_window < drift_start_window:
        raise ValueError("drift_end_window cannot be less than drift_start_window")

    if recurrence_period < 1:
        raise ValueError("recurrence_period must be >= 1")

    # Fast-path for empty data (matches existing behavior)
    if data.empty:
        return

    # If stationary baseline with no drift, preserve exact original behavior and keys
    if drift_type == "none":
        for start in range(0, len(data), window_size):
            window = data.iloc[start : start + window_size].copy()
            if shuffle_within_window:
                rng = np.random.default_rng(random_seed + (start // window_size))
                window = window.sample(frac=1.0, random_state=rng).reset_index(drop=True)
            yield {
                "window_id": (start // window_size) + 1,
                "start_index": start,
                "end_index": start + len(window) - 1,
                "data": window,
            }
        return

    # Prepare shifted distribution dataset if needed
    if shifted_data is None:
        shifted_source = synthesize_feature_shift(
            data,
            features_to_shift=features_to_shift,
            shift_magnitude=shift_magnitude,
            random_seed=random_seed,
        )
    else:
        if not isinstance(shifted_data, pd.DataFrame) or shifted_data.empty:
            raise ValueError("shifted_data must be a non-empty pandas DataFrame")
        shifted_source = shifted_data.copy()

    total_rows = len(data)
    effective_end_window = drift_end_window if drift_end_window is not None else (drift_start_window + 4)
    rng = np.random.default_rng(random_seed)

    for start in range(0, total_rows, window_size):
        window_id = (start // window_size) + 1
        window_len = min(window_size, total_rows - start)

        # Compute shift ratio and status based on drift type
        if drift_type == "sudden":
            if window_id < drift_start_window:
                shift_ratio = 0.0
                status = "stable"
            else:
                shift_ratio = 1.0
                status = "drifted"

        elif drift_type == "gradual":
            if window_id < drift_start_window:
                shift_ratio = 0.0
                status = "stable"
            elif window_id >= effective_end_window:
                shift_ratio = 1.0
                status = "drifted"
            else:
                transition_steps = effective_end_window - drift_start_window
                current_step = window_id - drift_start_window + 1
                shift_ratio = float(min(1.0, max(0.0, current_step / (transition_steps + 1))))
                status = "transitioning"

        elif drift_type == "recurring":
            cycle_pos = ((window_id - 1) // recurrence_period) % 2
            if cycle_pos == 0:
                shift_ratio = 0.0
                status = "stable"
            else:
                shift_ratio = 1.0
                status = "drifted"

        # Construct window samples according to shift_ratio mixture
        if shift_ratio == 0.0:
            window = data.iloc[start : start + window_len].copy()
        elif shift_ratio == 1.0:
            shift_start = start % len(shifted_source)
            if shift_start + window_len <= len(shifted_source):
                window = shifted_source.iloc[shift_start : shift_start + window_len].copy()
            else:
                indices = [(shift_start + i) % len(shifted_source) for i in range(window_len)]
                window = shifted_source.iloc[indices].copy()
        else:
            # Probabilistic mixture of baseline and shifted data
            n_shifted = int(np.round(shift_ratio * window_len))
            n_base = window_len - n_shifted

            base_slice = data.iloc[start : start + n_base].copy()
            shift_start = start % len(shifted_source)
            if shift_start + n_shifted <= len(shifted_source):
                shift_slice = shifted_source.iloc[shift_start : shift_start + n_shifted].copy()
            else:
                indices = [(shift_start + i) % len(shifted_source) for i in range(n_shifted)]
                shift_slice = shifted_source.iloc[indices].copy()

            window = pd.concat([base_slice, shift_slice], ignore_index=True)

        if shuffle_within_window:
            window = window.sample(frac=1.0, random_state=rng.integers(0, 1_000_000)).reset_index(drop=True)

        yield {
            "window_id": window_id,
            "start_index": start,
            "end_index": start + len(window) - 1,
            "data": window,
            "drift_type": drift_type,
            "shift_ratio": round(float(shift_ratio), 4),
            "drift_status": status,
        }
