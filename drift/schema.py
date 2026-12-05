"""
Shared Feature Schema Utilities for Member 2 (Drift Detection & Stream Generation).

Imports the canonical URL lexical feature list from Member 1's shared
`features.feature_extractor` module when available, with a single fallback
definition matching Member 1's schema for standalone branch testing while
`features/feature_extractor.py` is unmerged on `member2-drift`.
"""

from __future__ import annotations

from collections.abc import Sequence
import logging
import pandas as pd

logger = logging.getLogger(__name__)
_FALLBACK_WARNING_EMITTED = False

# Canonical 16 lexical URL features defined by Member 1 (`features/feature_extractor.py`).
_FALLBACK_FEATURE_COLUMNS: list[str] = [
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

# Columns that must never be treated as model/drift input features.
NON_FEATURE_COLUMNS: frozenset[str] = frozenset({
    "label",
    "labels",
    "target",
    "class",
    "y",
    "phishing",
    "status",
    "url",
    "URL",
    "urls",
    "source_row_id",
    "window_id",
})


def _load_canonical_feature_columns() -> tuple[list[str], str]:
    """Load canonical feature columns from Member 1's module if populated."""
    global _FALLBACK_WARNING_EMITTED
    try:
        from features import feature_extractor as m1_extractor

        cols = getattr(m1_extractor, "FEATURE_COLUMNS", None)
        if isinstance(cols, (list, tuple)) and len(cols) > 0:
            return list(cols), "features.feature_extractor"
    except ImportError:
        pass
    if not _FALLBACK_WARNING_EMITTED:
        logger.warning(
            "Using fallback FEATURE_COLUMNS in drift.schema because "
            "features.feature_extractor.FEATURE_COLUMNS is missing or empty."
        )
        _FALLBACK_WARNING_EMITTED = True
    return list(_FALLBACK_FEATURE_COLUMNS), "fallback_m1_schema"


FEATURE_COLUMNS, FEATURE_SCHEMA_SOURCE = _load_canonical_feature_columns()


def validate_feature_list(
    features: Sequence[str],
    *,
    allow_custom_subset: bool = True,
) -> list[str]:
    """
    Validate a list of feature column names.

    Ensures the list is non-empty, contains unique non-empty strings,
    excludes label/URL/metadata columns, and (unless custom features are
    explicitly requested outside canonical monitoring) matches the canonical schema.
    """
    if not isinstance(features, Sequence) or isinstance(features, (str, bytes)):
        raise TypeError("features must be a sequence of column name strings.")

    cleaned: list[str] = []
    seen: set[str] = set()
    for col in features:
        if not isinstance(col, str) or not col.strip():
            raise ValueError("All feature names must be non-empty strings.")
        if col in NON_FEATURE_COLUMNS:
            raise ValueError(
                f"Non-feature column '{col}' (label, URL, or metadata) cannot be included in monitored features."
            )
        if col in seen:
            raise ValueError(f"Duplicate feature name in features list: '{col}'.")
        seen.add(col)
        cleaned.append(col)

    if not cleaned:
        raise ValueError("features list must not be empty.")

    if not allow_custom_subset:
        unexpected = [col for col in cleaned if col not in FEATURE_COLUMNS]
        if unexpected:
            raise ValueError(
                f"Unexpected features not in canonical schema {FEATURE_COLUMNS}: {unexpected}"
            )

    return cleaned


def validate_dataframe_features(
    df: pd.DataFrame,
    expected_features: Sequence[str] | None = None,
    *,
    strict_unexpected: bool = False,
    ignored_columns: Sequence[str] = (),
) -> list[str]:
    """
    Validate that a DataFrame contains expected feature columns in canonical order.

    Returns the validated ordered feature list.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input data must be a pandas DataFrame.")

    target = list(expected_features) if expected_features is not None else list(FEATURE_COLUMNS)
    missing = [col for col in target if col not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing required features: {missing}")

    if strict_unexpected:
        allowed = set(target) | set(NON_FEATURE_COLUMNS) | set(ignored_columns)
        unexpected = [col for col in df.columns if col not in allowed]
        if unexpected:
            raise ValueError(
                f"DataFrame contains unexpected columns outside canonical feature schema: {unexpected}"
            )

    return target
