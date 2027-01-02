"""Independent validation gate for staged adaptation candidates.

Validation data must be produced by ``prepare_validation.py`` and must never be
added to adaptation training or replay memory.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score,
)


def load_validation_data(path: str, feature_columns: Sequence[str]) -> pd.DataFrame:
    """Load and validate a fixed CSV containing canonical features and label."""
    if not path:
        raise ValueError("validation_data_path is required when validation is enabled.")
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Validation dataset not found: {source}")
    frame = pd.read_csv(source)
    required = list(feature_columns) + ["label"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Validation dataset is missing required columns: {missing}")
    frame = frame.loc[:, required].copy()
    frame[list(feature_columns)] = frame[list(feature_columns)].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(frame[list(feature_columns)].to_numpy(dtype=float)).all():
        raise ValueError("Validation features must contain only finite numeric values.")
    labels = pd.to_numeric(frame["label"], errors="coerce")
    if labels.isna().any() or not set(labels.unique()).issubset({0, 1}):
        raise ValueError("Validation labels must contain only 0=legitimate and 1=phishing.")
    if set(labels.unique()) != {0, 1}:
        raise ValueError("Validation data must contain both classes 0 and 1.")
    frame["label"] = labels.astype(int)
    return frame


def _model_metrics(model: Any, X: pd.DataFrame, y_true: np.ndarray) -> Dict[str, Any]:
    if not hasattr(model, "predict_proba"):
        raise ValueError("Validation model must expose predict_proba().")
    classes = np.asarray(getattr(model, "classes_", []))
    if classes.ndim != 1 or set(classes.tolist()) != {0, 1}:
        raise ValueError("Validation model classes_ must contain exactly labels [0, 1].")

    probabilities = np.asarray(model.predict_proba(X), dtype=float)
    if probabilities.shape != (len(X), len(classes)):
        raise ValueError(
            f"predict_proba returned shape {probabilities.shape}; expected {(len(X), len(classes))}."
        )
    if not np.isfinite(probabilities).all():
        raise ValueError("Model produced non-finite validation probabilities.")
    if (probabilities < 0.0).any() or (probabilities > 1.0).any():
        raise ValueError("Model produced probabilities outside [0, 1].")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-3):
        raise ValueError("Model probability rows must sum to 1.")

    predictions = classes[np.argmax(probabilities, axis=1)].astype(int)
    precisions = precision_score(y_true, predictions, labels=[0, 1], average=None, zero_division=0)
    recalls = recall_score(y_true, predictions, labels=[0, 1], average=None, zero_division=0)
    class_f1 = f1_score(y_true, predictions, labels=[0, 1], average=None, zero_division=0)
    per_class = {
        "legitimate": {
            "precision": float(precisions[0]), "recall": float(recalls[0]),
            "f1": float(class_f1[0]), "support": int(np.sum(y_true == 0)),
        },
        "phishing": {
            "precision": float(precisions[1]), "recall": float(recalls[1]),
            "f1": float(class_f1[1]), "support": int(np.sum(y_true == 1)),
        },
    }
    return {
        "macro_f1": float(f1_score(y_true, predictions, labels=[0, 1], average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "legitimate_precision": float(precisions[0]),
        "legitimate_recall": float(recalls[0]),
        "legitimate_f1": float(class_f1[0]),
        "phishing_precision": float(precisions[1]),
        "phishing_recall": float(recalls[1]),
        "phishing_f1": float(class_f1[1]),
        "per_class": per_class,
        "accuracy": float(accuracy_score(y_true, predictions)),
    }


def evaluate_candidate(
    incumbent: Any,
    candidate: Any,
    validation_frame: pd.DataFrame,
    feature_columns: Sequence[str],
    min_macro_f1_improvement: float = 0.01,
    max_recall_drop: float = 0.02,
    drift_validation_frame: Optional[pd.DataFrame] = None,
    baseline_fixed_macro_f1: Optional[float] = None,
    fixed_macro_f1_tolerance: float = 0.0025,
) -> Dict[str, Any]:
    """Compare incumbent and candidate on the same untouched validation rows."""
    columns = list(feature_columns)
    if "label" not in validation_frame.columns:
        raise ValueError("Validation frame must contain a 'label' column.")
    missing = [column for column in columns if column not in validation_frame.columns]
    if missing:
        raise ValueError(f"Validation frame is missing features: {missing}")
    y_true = validation_frame["label"].to_numpy(dtype=int)
    if set(np.unique(y_true).tolist()) != {0, 1}:
        raise ValueError("Validation data must contain both classes 0 and 1.")
    X = validation_frame.loc[:, columns]

    incumbent_metrics = _model_metrics(incumbent, X, y_true)
    candidate_metrics = _model_metrics(candidate, X, y_true)
    deltas = {
        key: candidate_metrics[key] - incumbent_metrics[key]
        for key in ("macro_f1", "balanced_accuracy", "legitimate_recall", "phishing_recall", "accuracy")
    }
    checks = {
        "balanced_accuracy_not_regressed": deltas["balanced_accuracy"] >= -float(max_recall_drop),
        "legitimate_recall_preserved": deltas["legitimate_recall"] >= -float(max_recall_drop),
        "phishing_recall_preserved": deltas["phishing_recall"] >= -float(max_recall_drop),
    }
    drift_metrics = None
    if drift_validation_frame is not None and baseline_fixed_macro_f1 is not None:
        y_drift = drift_validation_frame["label"].to_numpy(dtype=int)
        X_drift = drift_validation_frame.loc[:, columns]
        inc_drift = _model_metrics(incumbent, X_drift, y_drift)
        cand_drift = _model_metrics(candidate, X_drift, y_drift)
        drift_metrics = {"incumbent": inc_drift, "candidate": cand_drift}
        checks["drift_macro_f1_improved"] = cand_drift["macro_f1"] > inc_drift["macro_f1"]
        checks["fixed_macro_f1_anchored"] = (
            candidate_metrics["macro_f1"]
            >= float(baseline_fixed_macro_f1) - float(fixed_macro_f1_tolerance)
        )
    else:
        checks["macro_f1_improved"] = deltas["macro_f1"] >= float(min_macro_f1_improvement)
    accepted = all(checks.values())
    failed = [name for name, passed in checks.items() if not passed]
    reason = (
        "Candidate passed the independent validation gate."
        if accepted else "Candidate rejected by validation gate: " + ", ".join(failed) + "."
    )
    return {
        "accepted": accepted,
        "reason": reason,
        "incumbent_metrics": incumbent_metrics,
        "candidate_metrics": candidate_metrics,
        "deltas": deltas,
        "checks": checks,
        "drift_metrics": drift_metrics,
        "validation_samples": int(len(validation_frame)),
    }
