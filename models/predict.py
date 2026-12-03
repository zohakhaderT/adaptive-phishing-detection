"""Canonical inference API for Member 1 (XGBoost JSON serving format)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping, Union
import warnings

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from features.feature_extractor import FEATURE_COLUMNS, extract_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = str(PROJECT_ROOT / "models" / "xgboost_grouped.json")
FEATURE_COLUMNS_PATH = str(PROJECT_ROOT / "models" / "feature_columns.joblib")

_model: xgb.XGBClassifier | None = None
_feature_columns: list[str] | None = None


def _load_model() -> xgb.XGBClassifier:
    global _model, _feature_columns

    if _model is not None:
        return _model

    model_file = Path(MODEL_PATH)
    if not model_file.exists():
        raise FileNotFoundError(f"Grouped JSON model is missing: {model_file}")

    model = xgb.XGBClassifier()
    model.load_model(str(model_file))

    model_features = list(getattr(model, "feature_names_in_", []))
    if model_features != FEATURE_COLUMNS:
        raise ValueError("Model features do not match shared FEATURE_COLUMNS.")

    columns_file = Path(FEATURE_COLUMNS_PATH)
    if not columns_file.exists():
        raise FileNotFoundError(f"Saved feature-column manifest is missing: {columns_file}")
    saved_columns = joblib.load(columns_file)
    if list(saved_columns) != FEATURE_COLUMNS or list(saved_columns) != model_features:
        raise ValueError("Saved feature_columns.joblib does not match the model and FEATURE_COLUMNS.")

    _model = model
    _feature_columns = model_features
    return _model


def _to_feature_dataframe(
    urls_or_features: Union[str, pd.DataFrame, Mapping[str, float], Iterable[Union[str, Mapping[str, float]]]]
) -> pd.DataFrame:
    if isinstance(urls_or_features, pd.DataFrame):
        missing = [col for col in FEATURE_COLUMNS if col not in urls_or_features.columns]
        if missing:
            raise ValueError(f"Feature DataFrame is missing required columns: {missing}")
        extras = [col for col in urls_or_features.columns if col not in FEATURE_COLUMNS]
        if extras:
            warnings.warn(f"Ignoring unexpected feature columns: {extras}", UserWarning, stacklevel=2)
        frame = urls_or_features.loc[:, FEATURE_COLUMNS].copy()
    else:
        if isinstance(urls_or_features, str):
            items = [urls_or_features]
        elif isinstance(urls_or_features, Mapping):
            items = [urls_or_features]
        else:
            try:
                items = list(urls_or_features)
            except TypeError as exc:
                raise TypeError("Input must be a URL, feature mapping, DataFrame, or iterable of these.") from exc

        if not items:
            raise ValueError("At least one URL or feature row is required.")

        rows = []
        for index, item in enumerate(items):
            if isinstance(item, str):
                feats = extract_features(item)
            elif isinstance(item, Mapping):
                feats = item
            else:
                raise TypeError(f"Input item {index} must be a URL string or feature mapping, got {type(item).__name__}.")
            missing = [col for col in FEATURE_COLUMNS if col not in feats]
            if missing:
                raise ValueError(f"Feature row {index} is missing required columns: {missing}")
            rows.append([feats[col] for col in FEATURE_COLUMNS])
        frame = pd.DataFrame(rows, columns=FEATURE_COLUMNS)

    for col in FEATURE_COLUMNS:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        bad_columns = [col for col in FEATURE_COLUMNS if not np.isfinite(frame[col].to_numpy(dtype=float)).all()]
        raise ValueError(f"Features contain missing, non-numeric, or non-finite values in columns: {bad_columns}")
    return frame


def predict_proba_phishing(
    urls_or_features: Union[str, pd.DataFrame, Mapping[str, float], Iterable[Union[str, Mapping[str, float]]]]
) -> np.ndarray:
    """Return P(phishing) for each input URL or feature row, read via model.classes_."""
    model = _load_model()
    X = _to_feature_dataframe(urls_or_features)
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("Model classes_ does not contain phishing class 1.")
    phishing_idx = classes.index(1)
    return model.predict_proba(X)[:, phishing_idx].astype(float)


def predict_label(
    urls_or_features: Union[str, pd.DataFrame, Mapping[str, float], Iterable[Union[str, Mapping[str, float]]]],
    threshold: float = 0.5,
) -> np.ndarray:
    """Return binary phishing labels (1 = phishing, 0 = legitimate) using threshold."""
    try:
        threshold_value = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("threshold must be a number between 0.0 and 1.0") from exc
    if not np.isfinite(threshold_value) or not 0.0 <= threshold_value <= 1.0:
        raise ValueError("threshold must be between 0.0 and 1.0")
    probs = predict_proba_phishing(urls_or_features)
    return (probs >= threshold_value).astype(int)


def predict_url(url: str) -> dict[str, Union[str, float]]:
    """Score a single URL and return prediction label and confidence."""
    p_phishing = float(predict_proba_phishing(url)[0])
    is_phishing = p_phishing >= 0.5
    confidence = p_phishing if is_phishing else (1.0 - p_phishing)
    return {
        "prediction": "phishing" if is_phishing else "legitimate",
        "confidence": confidence,
    }
