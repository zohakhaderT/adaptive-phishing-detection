# Offline evaluation metrics; oracle-label helpers must not enter adaptation training.

from typing import Any, Dict, Iterable

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score


def evaluate_pseudo_label_quality(
    pseudo_labels: Iterable[int],
    oracle_labels: Iterable[int],
) -> Dict[str, Any]:
    # Call only from an offline evaluation harness. Never pass oracle_labels to
    # AdaptationPipeline, ModelUpdater, or ReplayBuffer.
    predicted = np.asarray(list(pseudo_labels), dtype=int)
    oracle = np.asarray(list(oracle_labels), dtype=int)
    if predicted.ndim != 1 or oracle.ndim != 1 or len(predicted) != len(oracle):
        raise ValueError("pseudo_labels and oracle_labels must be 1-D arrays of equal length.")
    if len(oracle) == 0:
        raise ValueError("Cannot evaluate pseudo-label quality on an empty batch.")
    if not set(np.unique(predicted).tolist()).issubset({0, 1}):
        raise ValueError("pseudo_labels must contain only 0 and 1.")
    if not set(np.unique(oracle).tolist()).issubset({0, 1}):
        raise ValueError("oracle_labels must contain only 0 and 1.")
    if set(np.unique(oracle).tolist()) != {0, 1}:
        raise ValueError("oracle_labels must contain both classes for a balanced audit.")

    recalls = recall_score(oracle, predicted, labels=[0, 1], average=None, zero_division=0)
    return {
        "pseudo_label_accuracy": float(accuracy_score(oracle, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(oracle, predicted)),
        "macro_f1": float(f1_score(oracle, predicted, labels=[0, 1], average="macro", zero_division=0)),
        "correct_count": int(np.sum(predicted == oracle)),
        "sample_count": int(len(oracle)),
        "per_class_recall": {"legitimate": float(recalls[0]), "phishing": float(recalls[1])},
    }
