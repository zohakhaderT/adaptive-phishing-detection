"""
Stream Generator Module for Adaptive Phishing URL Detection.

Supports:
1. Sequential windowing over stationary data streams.
2. Controlled simulation of sudden, gradual, and recurring feature distribution shifts.
3. Realistic lexical evasion feature shifts preserving schema and data types.
4. Deterministic reproducibility using random seeds.
"""

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from drift.config import DriftConfig, load_drift_config
from drift.schema import (
    FEATURE_COLUMNS,
    validate_dataframe_features,
    validate_feature_list,
)

REQUIRED_WINDOW_KEYS: frozenset[str] = frozenset({"window_id", "start_index", "end_index", "data"})
OPTIONAL_WINDOW_KEYS: frozenset[str] = frozenset({
    "drift_type",
    "shift_ratio",
    "drift_status",
    "urls_consistent",
    "shifted_row_mask",
})
ALLOWED_WINDOW_KEYS: frozenset[str] = REQUIRED_WINDOW_KEYS | OPTIONAL_WINDOW_KEYS
VALID_LABEL_CONVENTIONS: frozenset[str] = frozenset({"raw_phiusiil", "project"})


def synthesize_feature_shift(
    data: pd.DataFrame,
    features_to_shift: list[str] | None = None,
    shift_magnitude: float = 1.5,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Synthesize artificial lexical feature distribution shifts on phishing/URL data.

    Numeric features get a random positive offset drawn from
    Normal(mean * (shift_magnitude - 1) + std, 0.5 * std), clipped at 0 and rounded
    for integer columns. Values are NOT simply multiplied by shift_magnitude.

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
    window_size: int | None = None,
    drift_type: str = "none",
    drift_start_window: int = 5,
    drift_end_window: int | None = None,
    recurrence_period: int = 4,
    shifted_data: pd.DataFrame | None = None,
    features_to_shift: list[str] | None = None,
    shift_magnitude: float = 1.5,
    random_seed: int | None = None,
    shuffle_within_window: bool = False,
    allow_shifted_replacement: bool = False,
    config: DriftConfig | Mapping[str, Any] | str | Path | None = None,
) -> Iterator[dict[str, Any]]:
    """
    Generate sequential data stream windows with optional controlled drift injection.

    Parameters
    ----------
    data : pd.DataFrame
        Baseline reference / historical data stream.
    window_size : int | None, default=None
        Number of samples per stream window. If None, uses `stream.window_size` from config.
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
        Independent dataset representing the shifted distribution.
        If None and drift is enabled, synthesizes a row-aligned shifted copy from `data`.
    features_to_shift : list[str] | None, default=None
        Features to perturb when synthesizing feature shifts.
    shift_magnitude : float, default=1.5
        Magnitude of synthetic shift.
    random_seed : int | None, default=None
        Seed for reproducible sampling and perturbations. If None, uses `project.random_seed` from config.
    shuffle_within_window : bool, default=False
        Whether to shuffle samples within each window.
    allow_shifted_replacement : bool, default=False
        When an independent `shifted_data` has fewer rows than needed across drifted windows,
        raises a ValueError by default instead of silently cycling/duplicating rows. Set True
        to opt into explicit seeded sampling with replacement.
    config : DriftConfig | Mapping[str, Any] | str | Path | None, default=None
        Optional Member 2 configuration object, mapping, or YAML path.

    Yields
    ------
    dict[str, Any]
        Dictionary for each window containing:
        - window_id: int (1-based)
        - start_index: int
        - end_index: int
        - data: pd.DataFrame of size <= window_size
        - urls_consistent: bool (False when any row in the window was synthetically shifted)
        - shifted_row_mask: list[bool] (True for rows from shifted distribution)
        - drift_type: str (only when drift_type != "none")
        - shift_ratio: float (proportion of shifted samples in this window)
        - drift_status: str ("stable", "transitioning", "drifted")
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")

    cfg = load_drift_config(config)
    effective_window_size = cfg.window_size if window_size is None else window_size
    effective_seed = cfg.random_seed if random_seed is None else random_seed

    if isinstance(effective_window_size, bool) or not isinstance(effective_window_size, int) or effective_window_size <= 0:
        raise ValueError("window_size must be greater than zero")

    if isinstance(effective_seed, bool) or not isinstance(effective_seed, int) or effective_seed < 0:
        raise ValueError("random_seed must be a non-negative integer")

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
        for start in range(0, len(data), effective_window_size):
            window = data.iloc[start : start + effective_window_size].copy()
            if shuffle_within_window:
                rng = np.random.default_rng(effective_seed + (start // effective_window_size))
                window = window.sample(frac=1.0, random_state=rng)
            yield {
                "window_id": (start // effective_window_size) + 1,
                "start_index": start,
                "end_index": start + len(window) - 1,
                "data": window,
                "urls_consistent": True,
                "shifted_row_mask": [False] * len(window),
            }
        return

    total_rows = len(data)
    effective_end_window = drift_end_window if drift_end_window is not None else (drift_start_window + 4)

    # Pre-compute the deterministic window schedule so shifted-data sufficiency is validated upfront.
    schedule: list[tuple[int, int, int, float, str, int, int]] = []
    for start in range(0, total_rows, effective_window_size):
        window_id = (start // effective_window_size) + 1
        window_len = min(effective_window_size, total_rows - start)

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

        if shift_ratio == 0.0:
            n_shifted = 0
            n_base = window_len
        elif shift_ratio == 1.0:
            n_shifted = window_len
            n_base = 0
        else:
            n_shifted = int(np.round(shift_ratio * window_len))
            n_base = window_len - n_shifted

        schedule.append((start, window_id, window_len, shift_ratio, status, n_base, n_shifted))

    # Prepare shifted distribution dataset.
    if shifted_data is None:
        row_aligned = True
        shifted_source = synthesize_feature_shift(
            data,
            features_to_shift=features_to_shift,
            shift_magnitude=shift_magnitude,
            random_seed=effective_seed,
        )
    else:
        row_aligned = False
        if not isinstance(shifted_data, pd.DataFrame) or shifted_data.empty:
            raise ValueError("shifted_data must be a non-empty pandas DataFrame")

        missing_cols = [c for c in data.columns if c not in shifted_data.columns]
        if missing_cols:
            raise ValueError(f"shifted_data is missing required columns from data: {missing_cols}")

        extra_cols = [c for c in shifted_data.columns if c not in data.columns]
        if extra_cols:
            raise ValueError(f"shifted_data contains unexpected columns not in data: {extra_cols}")

        shifted_source = shifted_data[list(data.columns)].copy()
        total_shifted_needed = sum(item[6] for item in schedule)
        if not allow_shifted_replacement and len(shifted_source) < total_shifted_needed:
            raise ValueError(
                f"shifted_data has {len(shifted_source)} rows, which is fewer than the "
                f"{total_shifted_needed} shifted rows required by this stream. "
                f"Provide at least {total_shifted_needed} shifted rows or set allow_shifted_replacement=True."
            )

    rng = np.random.default_rng(effective_seed)
    shifted_cursor = 0

    for start, window_id, window_len, shift_ratio, status, n_base, n_shifted in schedule:
        if n_shifted == 0:
            window = data.iloc[start : start + window_len].copy()
            shifted_mask = [False] * len(window)
            urls_consistent = True
        elif row_aligned:
            # Row-aligned shifted copy: baseline takes [start, start + n_base)
            # and shifted takes the disjoint complement [start + n_base, start + window_len).
            if n_base == 0:
                window = shifted_source.iloc[start : start + window_len].copy()
            else:
                base_slice = data.iloc[start : start + n_base].copy()
                shift_slice = shifted_source.iloc[start + n_base : start + window_len].copy()
                window = pd.concat([base_slice, shift_slice])
            shifted_mask = [False] * n_base + [True] * n_shifted
            urls_consistent = False
        else:
            # Independently supplied shifted dataset: consume sequential disjoint slices
            # (or explicit seeded sampling with replacement when opted in).
            if allow_shifted_replacement:
                sampled_idx = rng.choice(len(shifted_source), size=n_shifted, replace=True)
                shift_slice = shifted_source.iloc[sampled_idx].copy()
            else:
                shift_slice = shifted_source.iloc[shifted_cursor : shifted_cursor + n_shifted].copy()
                shifted_cursor += n_shifted

            if n_base == 0:
                window = shift_slice
            else:
                base_slice = data.iloc[start : start + n_base].copy()
                window = pd.concat([base_slice, shift_slice])
            shifted_mask = [False] * n_base + [True] * n_shifted
            urls_consistent = True

        if shuffle_within_window:
            order = (
                pd.Series(np.arange(len(window)))
                .sample(frac=1.0, random_state=int(rng.integers(0, 1_000_000)))
                .to_numpy()
            )
            window = window.iloc[order]
            shifted_mask = [shifted_mask[int(idx)] for idx in order]

        yield {
            "window_id": window_id,
            "start_index": start,
            "end_index": start + len(window) - 1,
            "data": window,
            "drift_type": drift_type,
            "shift_ratio": round(float(shift_ratio), 4),
            "drift_status": status,
            "urls_consistent": urls_consistent,
            "shifted_row_mask": shifted_mask,
        }


def _normalize_labels(
    raw_labels: Sequence[Any] | pd.Series,
    *,
    index: pd.Index,
    label_convention: str,
) -> pd.Series:
    """Validate binary {0, 1} labels and normalize to project convention (0=legitimate, 1=phishing)."""
    if label_convention not in VALID_LABEL_CONVENTIONS:
        raise ValueError(
            f"Invalid label_convention: {label_convention!r}. "
            f"Choose from {sorted(VALID_LABEL_CONVENTIONS)}."
        )

    series = (
        raw_labels.copy()
        if isinstance(raw_labels, pd.Series)
        else pd.Series(list(raw_labels), index=index)
    )
    series.index = index

    if pd.api.types.is_bool_dtype(series) or any(isinstance(v, bool) for v in series.tolist()):
        raise ValueError("Labels must contain only integer values {0, 1}, not booleans.")

    if series.isna().any():
        raise ValueError("Labels must contain only {0, 1}; found missing/NaN values.")

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any():
        raise ValueError("Labels must contain only {0, 1}; found non-numeric values.")

    if ((numeric % 1) != 0).any() or (~numeric.isin([0, 1])).any():
        invalid = sorted(set(numeric[~numeric.isin([0, 1]) | ((numeric % 1) != 0)].tolist()))
        raise ValueError(f"Labels must contain only {{0, 1}}, found invalid values: {invalid}.")

    labels_int = numeric.astype(int)
    if label_convention == "raw_phiusiil":
        return (labels_int == 0).astype(int)
    return labels_int


def window_to_adaptation_payload(
    window: Mapping[str, Any],
    *,
    feature_columns: Sequence[str] | None = None,
    urls: Sequence[str] | None = None,
    labels: Sequence[Any] | pd.Series | None = None,
    url_column: str = "url",
    label_column: str = "label",
    label_convention: str | None = None,
    keep_urls_for_shifted: bool = False,
    strict_features: bool = True,
) -> dict[str, Any]:
    """
    Convert a Member 2 stream window into the adaptation-layer payload contract.

    Preserves separation between model input `features` (DataFrame in canonical
    feature order), optional `urls` (kept separate and never fabricated), and
    optional `labels` (`None` for unlabeled streams).

        Label convention
    ----------------
    - Raw PhiUSIIL CSVs use `0 = phishing, 1 = legitimate`.
    - The project / Member 3 convention uses `0 = legitimate, 1 = phishing`.
    - `label_convention` has NO default and is REQUIRED whenever labels exist
      (an explicit `labels=` argument, or a `label` column in the window).
      A wrong guess would silently invert every training label downstream.
    - `"raw_phiusiil"` converts raw labels via `(label == 0).astype(int)`.
      `"project"` keeps labels as they are (already 1 = phishing).
    - Always emits project convention `{0, 1}` labels (1 = phishing) or `None`.
    - Windows with no labels do not need the argument.

    URL consistency
    ---------------
    In synthetically shifted windows (`urls_consistent=False`), stored feature
    vectors are perturbed while original URLs are unchanged, so re-extracting
    features from those URLs would disagree with `features`. By default
    (`keep_urls_for_shifted=False`), `urls` is set to `None` whenever
    `urls_consistent` is `False`. Set `keep_urls_for_shifted=True` to retain the
    unshifted URLs; `urls_consistent` remains `False` in the returned payload.

    Raises TypeError/ValueError for missing required fields, unknown window keys,
    missing or unexpected feature dimensions, invalid label values/conventions,
    or mismatched auxiliary lengths.
    """
    if label_convention is not None and label_convention not in VALID_LABEL_CONVENTIONS:
        raise ValueError(
            f"Invalid label_convention: {label_convention!r}. "
            f"Choose from {sorted(VALID_LABEL_CONVENTIONS)}."
        )

    if not isinstance(window, Mapping):
        raise TypeError("window must be a dictionary/mapping produced by generate_stream.")

    window_keys = set(window.keys())
    unknown_keys = window_keys - ALLOWED_WINDOW_KEYS
    if unknown_keys:
        raise ValueError(f"Unknown stream window keys: {sorted(unknown_keys)}")

    missing_keys = REQUIRED_WINDOW_KEYS - window_keys
    if missing_keys:
        raise ValueError(f"Missing required stream window fields: {sorted(missing_keys)}")

    window_id = window["window_id"]
    start_index = window["start_index"]
    end_index = window["end_index"]
    if isinstance(window_id, bool) or not isinstance(window_id, int) or window_id < 1:
        raise ValueError("window['window_id'] must be an integer >= 1.")
    if isinstance(start_index, bool) or not isinstance(start_index, int) or start_index < 0:
        raise ValueError("window['start_index'] must be a non-negative integer.")
    if isinstance(end_index, bool) or not isinstance(end_index, int) or end_index < start_index:
        raise ValueError("window['end_index'] must be an integer >= start_index.")

    df = window["data"]
    if not isinstance(df, pd.DataFrame):
        raise TypeError("window['data'] must be a pandas DataFrame.")
    if df.empty:
        raise ValueError("window['data'] must not be empty.")

    if "shifted_row_mask" in window:
        raw_mask = window["shifted_row_mask"]
        if not isinstance(raw_mask, Sequence) or isinstance(raw_mask, (str, bytes)):
            raise TypeError("window['shifted_row_mask'] must be a sequence of booleans.")
        if len(raw_mask) != len(df):
            raise ValueError(
                f"shifted_row_mask length ({len(raw_mask)}) does not match window rows ({len(df)})."
            )
        shifted_row_mask = [bool(v) for v in raw_mask]
    else:
        is_shifted_window = (
            window.get("drift_status") in {"drifted", "transitioning"}
            or float(window.get("shift_ratio", 0.0)) > 0.0
        )
        shifted_row_mask = [is_shifted_window] * len(df)

    if "urls_consistent" in window:
        urls_consistent = window["urls_consistent"]
        if not isinstance(urls_consistent, bool):
            raise TypeError("window['urls_consistent'] must be a boolean.")
    else:
        urls_consistent = not any(shifted_row_mask)

    if feature_columns is not None:
        target_features = validate_feature_list(feature_columns, allow_custom_subset=True)
    else:
        target_features = list(FEATURE_COLUMNS)

    validate_dataframe_features(
        df,
        expected_features=target_features,
        strict_unexpected=strict_features,
        ignored_columns=(url_column, label_column),
    )

    features_df = df[target_features].copy()
    if features_df.shape[1] != len(target_features):
        raise ValueError(
            f"Feature dimension mismatch: expected {len(target_features)}, got {features_df.shape[1]}."
        )
    for col in target_features:
        if not pd.api.types.is_numeric_dtype(features_df[col]):
            try:
                features_df[col] = pd.to_numeric(features_df[col], errors="raise")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Feature column '{col}' contains non-numeric values.") from exc

    if urls is not None:
        resolved_urls = list(urls)
        if len(resolved_urls) != len(df):
            raise ValueError(
                f"urls length ({len(resolved_urls)}) does not match window rows ({len(df)})."
            )
    elif url_column in df.columns:
        resolved_urls = df[url_column].tolist()
    else:
        resolved_urls = None

    if not urls_consistent and not keep_urls_for_shifted:
        resolved_urls = None

    has_labels = labels is not None or label_column in df.columns
    if has_labels and label_convention is None:
        raise ValueError(
            "label_convention is required when labels are provided or the window "
            "has a label column. Use 'raw_phiusiil' for raw PhiUSIIL labels "
            "(0 = phishing, 1 = legitimate) or 'project' for labels already in "
            "project convention (0 = legitimate, 1 = phishing)."
        )
    
    if labels is not None:
        if len(labels) != len(df):
            raise ValueError(
                f"labels length ({len(labels)}) does not match window rows ({len(df)})."
            )
        resolved_labels = _normalize_labels(
            labels,
            index=features_df.index,
            label_convention=label_convention,
        )
    elif label_column in df.columns:
        resolved_labels = _normalize_labels(
            df[label_column],
            index=features_df.index,
            label_convention=label_convention,
        )
    else:
        resolved_labels = None

    return {
        "window_id": window_id,
        "start_index": start_index,
        "end_index": end_index,
        "features": features_df,
        "urls": resolved_urls,
        "labels": resolved_labels,
        "drift_type": window.get("drift_type", "none"),
        "shift_ratio": float(window.get("shift_ratio", 0.0)),
        "drift_status": window.get("drift_status", "stable"),
        "urls_consistent": urls_consistent,
        "shifted_row_mask": shifted_row_mask,
    }
