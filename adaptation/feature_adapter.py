"""Shared feature extraction bridge to Member 1's URL feature extractor.

Uses `features.feature_extractor.extract_features` and `FEATURE_COLUMNS` directly
so incoming URLs, pseudo-labeled samples, replay samples, and trained models share
the exact same feature preprocessing and column ordering.
"""

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence
import numpy as np
import pandas as pd

from features.feature_extractor import FEATURE_COLUMNS, extract_features


def resolve_feature_columns(pipeline: Optional[Any] = None) -> List[str]:
    """Determine the canonical feature column ordering for a model/pipeline."""
    if pipeline is not None:
        names = getattr(pipeline, "feature_names_in_", None)
        if names is None and hasattr(pipeline, "steps") and pipeline.steps:
            names = getattr(pipeline.steps[-1][1], "feature_names_in_", None)
        if names is not None and len(names) > 0:
            return [str(col) for col in names]

    col_file = Path("models") / "feature_columns.joblib"
    if col_file.exists():
        try:
            import joblib

            loaded = joblib.load(col_file)
            if isinstance(loaded, (list, tuple)) and len(loaded) > 0:
                return [str(col) for col in loaded]
        except Exception:
            pass

    return list(FEATURE_COLUMNS)


def extract_url_feature_dict(
    url: str, feature_columns: Optional[Sequence[str]] = None
) -> Dict[str, float]:
    """Extract features for a single URL using Member 1's shared extractor."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("URL must be a non-empty string for feature extraction.")

    cols = list(feature_columns) if feature_columns is not None else list(FEATURE_COLUMNS)
    raw = extract_features(url)

    missing = [c for c in cols if c not in raw]
    if missing:
        raise ValueError(
            f"Shared feature extractor does not provide required columns: {missing}"
        )

    return {col: float(raw[col]) for col in cols}


def normalize_feature_vector(
    features: Any, feature_columns: Optional[Sequence[str]] = None
) -> List[float]:
    """Normalize a feature dict or sequence into an ordered list of floats."""
    cols = list(feature_columns) if feature_columns is not None else list(FEATURE_COLUMNS)

    if isinstance(features, dict):
        actual = list(features.keys())
        missing = [c for c in cols if c not in features]
        extra = [c for c in actual if c not in cols]
        if missing or extra or len(actual) != len(set(actual)):
            raise ValueError(
                "Feature dict keys must match the model feature schema exactly; "
                f"missing={missing}, extra={extra}."
            )
        return [float(features[c]) for c in cols]

    if isinstance(features, pd.Series):
        if all(c in features.index for c in cols):
            return [float(features[c]) for c in cols]
        if len(features) == len(cols):
            return [float(v) for v in features.to_numpy()]
        raise ValueError(
            f"Feature Series length {len(features)} does not match expected {len(cols)}"
        )

    if isinstance(features, (list, tuple, np.ndarray)):
        arr = np.asarray(features, dtype=float).ravel()
        if len(arr) != len(cols):
            raise ValueError(
                f"Feature vector length {len(arr)} does not match expected {len(cols)}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Feature vector contains non-finite values.")
        return [float(v) for v in arr]

    raise ValueError(f"Unsupported feature container type: {type(features).__name__}")


def extract_sample_features(
    sample: Dict[str, Any], feature_columns: Optional[Sequence[str]] = None
) -> List[float]:
    """Return an ordered feature vector for a sample dict, extracting from URL if needed."""
    cols = list(feature_columns) if feature_columns is not None else list(FEATURE_COLUMNS)

    if "features" in sample and sample["features"] is not None:
        return normalize_feature_vector(sample["features"], cols)

    url = sample.get("url")
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Sample must provide either 'features' or a valid 'url'.")

    feat_dict = extract_url_feature_dict(url, cols)
    return [feat_dict[c] for c in cols]


def samples_to_dataframe(
    samples: Iterable[Dict[str, Any]],
    feature_columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Convert sample records into a DataFrame matching Member 1's column ordering."""
    cols = list(feature_columns) if feature_columns is not None else list(FEATURE_COLUMNS)
    rows = [extract_sample_features(sample, cols) for sample in samples]
    if not rows:
        return pd.DataFrame(columns=cols, dtype=float)
    return pd.DataFrame(rows, columns=cols, dtype=float)
