"""
Population Stability Index (PSI) Drift Detection Module.

This detects feature (covariate) drift: a change in the input distributions.
It does not detect concept drift (a change in how inputs map to labels), and a
change in the class mix alone can raise an alert.

Calculates individual feature PSI scores, identifies shifted features,
computes aggregate drift scores, and determines whether retraining or
adaptation should be triggered.
"""

from collections.abc import Mapping
import logging
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from drift.config import DriftConfig, load_drift_config
from drift.schema import FEATURE_COLUMNS, validate_feature_list

logger = logging.getLogger(__name__)

# Below this many rows PSI is unreliable: in tests with no drift, false alarms
# were 64% at 100 rows, 100% at 20 rows and 0% at 500 rows.
MIN_RELIABLE_WINDOW = 500


def _feature_psi(
    reference: pd.Series | np.ndarray,
    current: pd.Series | np.ndarray,
    bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    """
    Calculate Population Stability Index (PSI) for one feature.

    Incorporates an explicit missing-value bucket to capture shifts in
    missing/non-finite value proportions (NaN, +inf, -inf) between
    reference data and streaming evaluation windows.

    Parameters
    ----------
    reference : pd.Series or np.ndarray
        Baseline feature distribution values.
    current : pd.Series or np.ndarray
        Current window feature distribution values.
    bins : int, default=10
        Number of quantile bins derived from reference data.
    epsilon : float, default=1e-6
        Smoothing constant to prevent division by zero and log(0).

    Returns
    -------
    float
        Calculated non-negative PSI score.
    """
    ref_series = pd.Series(reference)
    cur_series = pd.Series(current)

    n_ref_total = len(ref_series)
    n_cur_total = len(cur_series)

    if n_ref_total == 0 or n_cur_total == 0:
        raise ValueError("Reference and current data must not be empty.")

    ref_raw = pd.to_numeric(ref_series, errors="coerce").to_numpy(dtype=float)
    cur_raw = pd.to_numeric(cur_series, errors="coerce").to_numpy(dtype=float)

    # Missing & non-finite value masking (NaN, +inf, -inf)
    ref_missing_mask = ~np.isfinite(ref_raw)
    cur_missing_mask = ~np.isfinite(cur_raw)

    ref_missing_count = int(np.sum(ref_missing_mask))
    cur_missing_count = int(np.sum(cur_missing_mask))

    ref_valid = ref_raw[~ref_missing_mask]
    cur_valid = cur_raw[~cur_missing_mask]

    # Special Case A: Both datasets are entirely non-finite / missing
    if len(ref_valid) == 0 and len(cur_valid) == 0:
        # Identical 100% missing proportion -> no distribution drift
        return 0.0

    # Special Case B: Reference has no valid values, but current does (or vice-versa)
    if len(ref_valid) == 0:
        # Reference is 100% missing; current has valid values -> massive shift
        ref_counts = np.array([ref_missing_count, 0])
        cur_counts = np.array([cur_missing_count, len(cur_valid)])
        ref_prop = (ref_counts + epsilon) / (ref_counts.sum() + epsilon * len(ref_counts))
        cur_prop = (cur_counts + epsilon) / (cur_counts.sum() + epsilon * len(cur_counts))
        psi = np.sum((cur_prop - ref_prop) * np.log(cur_prop / ref_prop))
        return max(0.0, float(psi))

    unique_ref = np.unique(ref_valid)
    unique_cur = np.unique(cur_valid) if len(cur_valid) > 0 else np.array([])

    # Special Case C: Constant feature invariance check
    # If both reference and current have no missing values, and both have identical constant value
    if (
        ref_missing_count == 0
        and cur_missing_count == 0
        and len(unique_ref) == 1
        and len(unique_cur) == 1
        and unique_ref[0] == unique_cur[0]
    ):
        return 0.0

    # Low-cardinality / categorical features
    if len(unique_ref) <= 10:
        categories = unique_ref

        # Counts for categories + unseen categories + missing bucket
        unseen_cur_count = int(np.sum(~np.isin(cur_valid, categories))) if len(cur_valid) > 0 else 0

        ref_counts = np.concatenate([
            [int(np.sum(ref_valid == val)) for val in categories],
            [0],  # unseen category count in reference is 0
            [ref_missing_count],  # missing bucket
        ])
        cur_counts = np.concatenate([
            [int(np.sum(cur_valid == val)) for val in categories] if len(cur_valid) > 0 else [0] * len(categories),
            [unseen_cur_count],
            [cur_missing_count],  # missing bucket
        ])
    else:
        # Continuous / high-cardinality features: quantile binning derived from ref_valid
        n_quantiles = min(bins, len(unique_ref))
        quantiles = np.quantile(ref_valid, np.linspace(0, 1, n_quantiles + 1))

        internal_edges = np.unique(quantiles[1:-1])
        internal_edges = internal_edges[
            (internal_edges > ref_valid.min()) & (internal_edges < ref_valid.max())
        ]

        if len(internal_edges) == 0:
            # Fallback if quantile edges collapsed due to heavily repeated values
            if ref_valid.min() < ref_valid.max():
                uniform_edges = np.linspace(ref_valid.min(), ref_valid.max(), n_quantiles + 1)[1:-1]
                internal_edges = np.unique(uniform_edges)
            else:
                categories = unique_ref
                unseen_cur_count = int(np.sum(~np.isin(cur_valid, categories))) if len(cur_valid) > 0 else 0
                ref_counts = np.concatenate([
                    [int(np.sum(ref_valid == val)) for val in categories],
                    [0],
                    [ref_missing_count],
                ])
                cur_counts = np.concatenate([
                    [int(np.sum(cur_valid == val)) for val in categories] if len(cur_valid) > 0 else [0] * len(categories),
                    [unseen_cur_count],
                    [cur_missing_count],
                ])
                ref_prop = (ref_counts + epsilon) / (
                    ref_counts.sum() + epsilon * len(ref_counts)
                )
                cur_prop = (cur_counts + epsilon) / (
                    cur_counts.sum() + epsilon * len(cur_counts)
                )
                psi = np.sum((cur_prop - ref_prop) * np.log(cur_prop / ref_prop))
                return max(0.0, float(psi))

        edges = np.concatenate(([-np.inf], internal_edges, [np.inf]))
        ref_hist, _ = np.histogram(ref_valid, bins=edges)
        cur_hist = (
            np.histogram(cur_valid, bins=edges)[0]
            if len(cur_valid) > 0
            else np.zeros(len(ref_hist), dtype=int)
        )

        ref_counts = np.append(ref_hist, ref_missing_count)
        cur_counts = np.append(cur_hist, cur_missing_count)

    ref_prop = (ref_counts + epsilon) / (
        ref_counts.sum() + epsilon * len(ref_counts)
    )
    cur_prop = (cur_counts + epsilon) / (
        cur_counts.sum() + epsilon * len(cur_counts)
    )

    psi = np.sum((cur_prop - ref_prop) * np.log(cur_prop / ref_prop))
    return max(0.0, float(psi))


def detect_drift(
    reference_data: pd.DataFrame,
    current_window: pd.DataFrame,
    window_id: int,
    psi_feature_threshold: float | None = None,
    drift_score_threshold: float | None = None,
    features: list[str] | None = None,
    aggregation_method: str | None = None,
    bins: int | None = None,
    epsilon: float | None = None,
    *,
    config: DriftConfig | Mapping[str, Any] | str | Path | None = None,
    enabled: bool | None = None,
) -> dict[str, Any]:
    """
    Detect changes in URL feature distributions using Population Stability Index (PSI).

    Parameters
    ----------
    reference_data : pd.DataFrame
        Baseline reference dataset containing expected feature distributions.
    current_window : pd.DataFrame
        Current streaming data window to evaluate for distribution shift.
    window_id : int
        Sequential identifier of the current streaming window.
    psi_feature_threshold : float | None, default=None
        Per-feature PSI threshold indicating significant feature drift.
        If None, uses `drift.psi_feature_threshold` from config (default 0.20).
    drift_score_threshold : float | None, default=None
        Threshold on the aggregate drift score to declare a system drift alert.
        If None, uses `drift.drift_score_threshold` from config (default 0.25).
    features : list[str] | None, default=None
        Custom list of feature columns to monitor.
        If None, uses `drift.monitored_features` from config (canonical FEATURE_COLUMNS).
    aggregation_method : str | None, default=None
        Method to calculate aggregate drift score: 'fraction_shifted', 'mean', or 'max'.
        If None, uses `drift.aggregation_method` from config (default 'fraction_shifted').
    bins : int | None, default=None
        Number of quantile bins for continuous features.
        If None, uses `drift.bins` from config (default 10).
    epsilon : float | None, default=None
        Smoothing parameter for PSI calculation.
        If None, uses `drift.epsilon` from config (default 1e-6).
    config : DriftConfig | Mapping[str, Any] | str | Path | None, default=None
        Optional configuration object, dict, or YAML path. If None, loads `config.yaml`.
    enabled : bool | None, default=None
        Override `drift.enabled` from config. When False, returns `drift_detected=False`
        without flagging drift.

    Returns
    -------
    dict[str, Any]
        Dictionary containing:
        - drift_detected: bool indicating whether drift threshold was breached
        - enabled: bool indicating whether drift detection was enabled
        - window_id: current window identifier
        - drift_score: aggregate drift score according to aggregation_method
        - feature_psi: dictionary mapping feature names to their individual PSI scores
        - shifted_features: list of feature names whose PSI >= psi_feature_threshold
        - monitored_features: list of canonical feature names monitored in this evaluation
        - mean_psi: arithmetic mean of PSI scores across all monitored features
        - max_psi: maximum PSI score observed across monitored features
        - thresholds: dictionary of configured threshold parameters
        - aggregation_method: the aggregation strategy used
    """
    if not isinstance(reference_data, pd.DataFrame) or not isinstance(current_window, pd.DataFrame):
        raise TypeError("reference_data and current_window must be pandas DataFrames.")

    cfg = load_drift_config(config)

    effective_enabled = cfg.enabled if enabled is None else enabled
    effective_psi_threshold = cfg.psi_feature_threshold if psi_feature_threshold is None else psi_feature_threshold
    effective_drift_threshold = cfg.drift_score_threshold if drift_score_threshold is None else drift_score_threshold
    effective_aggregation = cfg.aggregation_method if aggregation_method is None else aggregation_method
    effective_bins = cfg.bins if bins is None else bins
    effective_epsilon = cfg.epsilon if epsilon is None else epsilon

    if not isinstance(effective_enabled, bool):
        raise TypeError("enabled must be a boolean.")

    if (
        isinstance(effective_drift_threshold, bool)
        or not isinstance(effective_drift_threshold, (int, float))
        or not np.isfinite(float(effective_drift_threshold))
        or not 0.0 < float(effective_drift_threshold) <= 1.0
    ):
        raise ValueError(
            "drift_score_threshold must be between 0 and 1 and strictly > 0 "
            "(0 would flag every window as drift)."
        )

    if effective_psi_threshold < 0:
        raise ValueError("psi_feature_threshold cannot be negative.")

    valid_aggregations = {"fraction_shifted", "mean", "max"}
    if effective_aggregation not in valid_aggregations:
        raise ValueError(
            f"Invalid aggregation_method: '{effective_aggregation}'. Choose from {sorted(valid_aggregations)}."
        )

    if isinstance(effective_bins, bool) or not isinstance(effective_bins, int) or effective_bins < 2:
        raise ValueError("bins must be an integer >= 2.")

    if effective_epsilon <= 0:
        raise ValueError("epsilon must be positive.")

    if reference_data.empty or current_window.empty:
        raise ValueError("Reference data and current window must not be empty.")

    low_sample = min(len(reference_data), len(current_window)) < MIN_RELIABLE_WINDOW
    if low_sample:
        logger.warning(
            "Window %s has fewer than %d rows; the drift result is unreliable.",
            window_id, MIN_RELIABLE_WINDOW,
        )

    if features is not None:
        target_features = validate_feature_list(features, allow_custom_subset=False)
        if set(target_features) != set(FEATURE_COLUMNS):
            omitted = [col for col in FEATURE_COLUMNS if col not in target_features]
            logger.warning(
                "detect_drift monitoring a subset of canonical FEATURE_COLUMNS (%d/%d); omitted=%s",
                len(target_features),
                len(FEATURE_COLUMNS),
                omitted,
            )
    else:
        target_features = list(cfg.monitored_features)

    missing_reference = [
        col for col in target_features if col not in reference_data.columns
    ]
    missing_current = [
        col for col in target_features if col not in current_window.columns
    ]

    if missing_reference:
        raise ValueError(
            f"Reference data is missing features: {missing_reference}"
        )

    if missing_current:
        raise ValueError(
            f"Current window is missing features: {missing_current}"
        )

    if not effective_enabled:
        return {
            "drift_detected": False,
            "enabled": False,
            "window_id": int(window_id),
            "drift_score": 0.0,
            "feature_psi": {},
            "shifted_features": [],
            "monitored_features": list(target_features),
            "mean_psi": 0.0,
            "max_psi": 0.0,
            "thresholds": {
                "psi_feature_threshold": float(effective_psi_threshold),
                "drift_score_threshold": float(effective_drift_threshold),
            },
            "aggregation_method": effective_aggregation,
        }

    feature_psi: dict[str, float] = {}
    shifted_features: list[str] = []

    for column in target_features:
        psi = _feature_psi(
            reference_data[column],
            current_window[column],
            bins=effective_bins,
            epsilon=effective_epsilon,
        )
        feature_psi[column] = round(float(psi), 4)

        if psi >= effective_psi_threshold:
            shifted_features.append(column)

    if effective_aggregation == "fraction_shifted":
        drift_score = len(shifted_features) / len(target_features)
    elif effective_aggregation == "mean":
        drift_score = float(np.mean(list(feature_psi.values())))
    elif effective_aggregation == "max":
        drift_score = float(np.max(list(feature_psi.values())))

    mean_psi = float(np.mean(list(feature_psi.values())))
    max_psi = float(np.max(list(feature_psi.values())))

    return {
        "drift_detected": bool(drift_score >= effective_drift_threshold),
        "enabled": True,
        "window_id": int(window_id),
        "drift_score": round(float(drift_score), 4),
        "feature_psi": feature_psi,
        "shifted_features": shifted_features,
        "monitored_features": list(target_features),
        "mean_psi": round(mean_psi, 4),
        "max_psi": round(max_psi, 4),
        "low_sample": bool(low_sample),
        "thresholds": {
            "psi_feature_threshold": float(effective_psi_threshold),
            "drift_score_threshold": float(effective_drift_threshold),
        },
        "aggregation_method": effective_aggregation,
    }
