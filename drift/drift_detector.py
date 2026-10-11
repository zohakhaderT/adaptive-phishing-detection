
import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "num_digits",
    "num_dots",
    "num_hyphens",
    "num_underscores",
    "num_at_symbols",
    "num_percent_symbols",
    "num_slashes",
    "num_query_parameters",
    "num_subdomains",
    "has_ip_address",
    "uses_https",
    "has_suspicious_keyword",
]


def _feature_psi(
    reference: pd.Series,
    current: pd.Series,
    bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    """Calculate PSI for one feature using reference-defined bins."""

    ref = pd.to_numeric(reference, errors="coerce").to_numpy(dtype=float)
    cur = pd.to_numeric(current, errors="coerce").to_numpy(dtype=float)

    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]

    if len(ref) == 0 or len(cur) == 0:
        raise ValueError("Each feature needs at least one valid value.")

    unique_ref = np.unique(ref)

    # Treat low-cardinality features as categories.
    # This preserves the distribution of binary features.
    if len(unique_ref) <= 10:
        categories = unique_ref

        ref_counts = np.append(
            [np.sum(ref == value) for value in categories],
            np.sum(~np.isin(ref, categories)),
        )
        cur_counts = np.append(
            [np.sum(cur == value) for value in categories],
            np.sum(~np.isin(cur, categories)),
        )
    else:
        # For higher-cardinality features, derive quantile
        # boundaries from the reference dataset only.
        n_quantiles = min(bins, len(unique_ref))
        quantiles = np.quantile(
            ref, np.linspace(0, 1, n_quantiles + 1)
        )

        internal_edges = np.unique(quantiles[1:-1])
        internal_edges = internal_edges[
            (internal_edges > ref.min())
            & (internal_edges < ref.max())
        ]

        edges = np.concatenate(
            ([-np.inf], internal_edges, [np.inf])
        )

        ref_counts, _ = np.histogram(ref, bins=edges)
        cur_counts, _ = np.histogram(cur, bins=edges)

    ref_prop = (ref_counts + epsilon) / (
        ref_counts.sum() + epsilon * len(ref_counts)
    )
    cur_prop = (cur_counts + epsilon) / (
        cur_counts.sum() + epsilon * len(cur_counts)
    )

    psi = np.sum(
        (cur_prop - ref_prop) * np.log(cur_prop / ref_prop)
    )

    return float(psi)


def detect_drift(
    reference_data: pd.DataFrame,
    current_window: pd.DataFrame,
    window_id: int,
    psi_feature_threshold: float = 0.20,
    drift_score_threshold: float = 0.25,
) -> dict:
    """
    Detect changes in URL feature distributions.

    drift_score = fraction of the 16 features whose PSI is
    at least psi_feature_threshold.

    Labels, when present, are deliberately excluded.
    """

    if not 0 <= drift_score_threshold <= 1:
        raise ValueError("drift_score_threshold must be between 0 and 1.")

    if psi_feature_threshold < 0:
        raise ValueError("psi_feature_threshold cannot be negative.")

    if reference_data.empty or current_window.empty:
        raise ValueError("Reference data and current window must not be empty.")

    missing_reference = [
        col for col in FEATURE_COLUMNS if col not in reference_data.columns
    ]
    missing_current = [
        col for col in FEATURE_COLUMNS if col not in current_window.columns
    ]

    if missing_reference:
        raise ValueError(
            f"Reference data is missing features: {missing_reference}"
        )

    if missing_current:
        raise ValueError(
            f"Current window is missing features: {missing_current}"
        )

    # Explicitly select the shared feature columns in model order.
    reference_features = reference_data[FEATURE_COLUMNS]
    current_features = current_window[FEATURE_COLUMNS]

    shifted_features = 0

    for column in FEATURE_COLUMNS:
        psi = _feature_psi(
            reference_features[column],
            current_features[column],
        )

        if psi >= psi_feature_threshold:
            shifted_features += 1

    drift_score = shifted_features / len(FEATURE_COLUMNS)

    # Keep the required event fields compatible with Person 3.
    return {
        "drift_detected": drift_score >= drift_score_threshold,
        "window_id": int(window_id),
        "drift_score": round(drift_score, 4),
    }
