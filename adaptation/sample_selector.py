"""Sample validation, deduplication, and confidence-filtered pseudo-label selection.

Supports label-free windows (labels=None) by generating model probabilities
using Member 1's shared feature representation, applying a configurable
confidence threshold, rejecting uncertain predictions, and mapping classes via
model.classes_ with the convention 0 = Legitimate, 1 = Phishing.
"""

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import numpy as np

from .feature_adapter import resolve_feature_columns, samples_to_dataframe
from .verification import LABEL_LEGITIMATE, LABEL_PHISHING


def is_valid_url(url: Any) -> bool:
    """Validate that input is a non-empty, parseable URL string without whitespace."""
    if not isinstance(url, str):
        return False
    cleaned = url.strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        return False

    try:
        parsed = urlparse(cleaned)
        _ = parsed.hostname
    except ValueError:
        return False

    if not (parsed.netloc or (parsed.scheme and parsed.path)):
        if "." not in cleaned:
            return False
    return True


def validate_probability(prob: Any) -> float:
    """Validate that a probability value is a finite float in [0.0, 1.0]."""
    if prob is None or isinstance(prob, bool):
        raise ValueError("Probability value cannot be None or bool.")
    try:
        val = float(prob)
    except (TypeError, ValueError) as err:
        raise ValueError(f"Invalid probability value {prob!r}: must be numeric.") from err

    if math.isnan(val) or not math.isfinite(val) or val < 0.0 or val > 1.0:
        raise ValueError(f"Probability must be between 0.0 and 1.0, got {val}.")
    return val


def _extract_class_probs(
    raw_probs: Any,
    pipeline: Optional[Any],
    expected_count: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert predict_proba output into aligned (p_legitimate, p_phishing) arrays.

    Respects model.classes_ ordering so 0 = Legitimate and 1 = Phishing regardless
    of class column order.
    """
    arr = np.asarray(raw_probs, dtype=float)
    if arr.ndim == 1:
        if len(arr) != expected_count:
            raise ValueError(
                f"predict_proba returned {len(arr)} rows, expected {expected_count}."
            )
        p_phish = np.array([validate_probability(v) for v in arr], dtype=float)
        return 1.0 - p_phish, p_phish

    if arr.ndim != 2 or arr.shape[0] != expected_count:
        raise ValueError(
            f"Unexpected predict_proba output shape {arr.shape} for {expected_count} samples."
        )

    classes = getattr(pipeline, "classes_", None)
    if classes is None and pipeline is not None and hasattr(pipeline, "steps") and pipeline.steps:
        classes = getattr(pipeline.steps[-1][1], "classes_", None)

    if classes is not None:
        class_list = [int(c) for c in classes]
        if LABEL_PHISHING not in class_list or LABEL_LEGITIMATE not in class_list:
            raise ValueError(
                f"Model classes_ {class_list} must contain both 0 (Legitimate) and 1 (Phishing)."
            )
        legit_idx = class_list.index(LABEL_LEGITIMATE)
        phish_idx = class_list.index(LABEL_PHISHING)
    elif arr.shape[1] >= 2:
        legit_idx = 0
        phish_idx = 1
    else:
        raise ValueError(
            f"Cannot infer binary class probabilities from shape {arr.shape} without classes_."
        )

    p_legit = np.array([validate_probability(v) for v in arr[:, legit_idx]], dtype=float)
    p_phish = np.array([validate_probability(v) for v in arr[:, phish_idx]], dtype=float)
    return p_legit, p_phish


def compute_class_probabilities(
    samples: List[Dict[str, Any]],
    pipeline: Optional[Any] = None,
    predict_proba: Optional[Callable[..., Any]] = None,
    feature_columns: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute (p_legitimate, p_phishing) for samples using pipeline/predict_proba."""
    if not samples:
        return np.empty(0, dtype=float), np.empty(0, dtype=float)

    fn = predict_proba if predict_proba is not None else getattr(pipeline, "predict_proba", None)
    if fn is None or not callable(fn):
        raise ValueError("A callable predict_proba or pipeline with predict_proba is required.")

    cols = list(feature_columns) if feature_columns is not None else resolve_feature_columns(pipeline)
    X_df = samples_to_dataframe(samples, cols)

    # Bound model.predict_proba expects the feature matrix; custom callables may
    # accept either X_df or raw URL strings.
    bound_method = getattr(pipeline, "predict_proba", None)
    if predict_proba is None or fn == bound_method:
        raw_probs = fn(X_df)
    else:
        try:
            raw_probs = fn(X_df)
        except (TypeError, AttributeError, KeyError, ValueError):
            urls = [s.get("url", "") for s in samples]
            raw_probs = fn(urls)

    return _extract_class_probs(raw_probs, pipeline, len(samples))


def deduplicate_valid_samples(samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep valid, deduplicated sample dicts (checking URL validity when URL is present)."""
    unique: List[Dict[str, Any]] = []
    seen_urls = set()

    for item in samples:
        if not isinstance(item, dict):
            continue

        record = dict(item)
        raw_url = record.get("url")
        if raw_url is not None:
            if not is_valid_url(raw_url):
                continue
            cleaned_url = raw_url.strip()
            if cleaned_url in seen_urls:
                continue
            seen_urls.add(cleaned_url)
            record["url"] = cleaned_url
        elif "features" not in record or record["features"] is None:
            continue

        unique.append(record)

    return unique


def select_confident_pseudo_labels(
    samples: List[Dict[str, Any]],
    pipeline: Optional[Any] = None,
    predict_proba: Optional[Callable[..., Any]] = None,
    confidence_threshold: float = 0.85,
    feature_columns: Optional[Sequence[str]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Generate and confidence-filter pseudo-labels for label-free samples.

    Samples with max(P(0), P(1)) >= confidence_threshold are accepted with
    verified=False, is_pseudo_label=True, label_source="pseudo".
    Uncertain samples below the threshold are rejected and never assigned training labels.
    """
    thresh = validate_probability(confidence_threshold)
    if thresh <= 0.5:
        raise ValueError(
            f"Pseudo-label confidence_threshold must be > 0.5, got {thresh}."
        )

    valid_samples = deduplicate_valid_samples(samples)
    if not valid_samples:
        return [], []

    cols = list(feature_columns) if feature_columns is not None else resolve_feature_columns(pipeline)
    X_df = samples_to_dataframe(valid_samples, cols)
    p_legit, p_phish = compute_class_probabilities(
        valid_samples, pipeline=pipeline, predict_proba=predict_proba, feature_columns=cols
    )

    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    for idx, sample in enumerate(valid_samples):
        p0 = float(p_legit[idx])
        p1 = float(p_phish[idx])
        predicted_label = LABEL_PHISHING if p1 >= p0 else LABEL_LEGITIMATE
        confidence = max(p0, p1)

        enriched = dict(sample)
        enriched["features"] = X_df.iloc[idx].tolist()
        enriched["feature_columns"] = list(cols)
        enriched["p_legitimate"] = p0
        enriched["p_phishing"] = p1
        enriched["confidence"] = confidence

        if confidence >= thresh:
            enriched["label"] = predicted_label
            enriched["pseudo_label"] = predicted_label
            enriched["verified"] = False
            enriched["is_pseudo_label"] = True
            enriched["label_source"] = "pseudo"
            enriched["sample_type"] = "incoming_pseudo"
            enriched["confidence_threshold"] = thresh
            accepted.append(enriched)
        else:
            enriched["label"] = None
            enriched["pseudo_label"] = None
            enriched["verified"] = False
            enriched["is_pseudo_label"] = False
            enriched["label_source"] = "uncertain_rejected"
            enriched["sample_type"] = "rejected_uncertain"
            rejected.append(enriched)

    return accepted, rejected


def select_samples(
    samples: List[Dict[str, Any]],
    confidence_threshold: Optional[float] = None,
    uncertainty_threshold: Optional[float] = None,
    pipeline: Optional[Any] = None,
    predict_proba: Optional[Callable[..., Any]] = None,
    feature_columns: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Validate, deduplicate, and optionally filter samples by confidence or uncertainty."""
    valid_samples = deduplicate_valid_samples(samples)
    if not valid_samples:
        return []

    if confidence_threshold is not None:
        accepted, _ = select_confident_pseudo_labels(
            valid_samples,
            pipeline=pipeline,
            predict_proba=predict_proba,
            confidence_threshold=confidence_threshold,
            feature_columns=feature_columns,
        )
        return accepted

    # Optional uncertainty mode when a caller explicitly passes uncertainty_threshold
    if uncertainty_threshold is not None:
        thresh = validate_probability(uncertainty_threshold)
        need_pred = any("confidence" not in s or s["confidence"] is None for s in valid_samples)
        if need_pred and (predict_proba is not None or pipeline is not None):
            _, p_phish = compute_class_probabilities(
                valid_samples,
                pipeline=pipeline,
                predict_proba=predict_proba,
                feature_columns=feature_columns,
            )
            for idx, s in enumerate(valid_samples):
                if s.get("confidence") is None:
                    s["confidence"] = float(p_phish[idx])

        selected: List[Dict[str, Any]] = []
        for s in valid_samples:
            conf = s.get("confidence")
            if conf is None:
                selected.append(s)
                continue
            conf_val = validate_probability(conf)
            s["confidence"] = conf_val
            if (0.5 - thresh) <= conf_val <= (0.5 + thresh):
                selected.append(s)
        return selected

    return valid_samples
