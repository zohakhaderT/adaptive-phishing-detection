"""Label validation and verification-provenance utilities.

Enforces the project-wide label convention:
    0 = Legitimate
    1 = Phishing

Strictly separates verified ground-truth labels from pseudo-labels and
unverified samples.
"""

import math
from typing import Any, Dict, List, Tuple

LABEL_LEGITIMATE = 0
LABEL_PHISHING = 1
VALID_LABELS = (LABEL_LEGITIMATE, LABEL_PHISHING)


def validate_label(label: Any) -> int:
    """Validate and normalize a binary label to 0 (Legitimate) or 1 (Phishing)."""
    if label is None or isinstance(label, bool):
        raise ValueError(f"Invalid label {label!r}: expected 0 (Legitimate) or 1 (Phishing).")

    if isinstance(label, float):
        if math.isnan(label) or not math.isfinite(label) or not label.is_integer():
            raise ValueError(f"Invalid label {label!r}: expected 0 or 1.")
        val = int(label)
    elif isinstance(label, int):
        val = label
    elif isinstance(label, str):
        stripped = label.strip().lower()
        if stripped in ("0", "legitimate", "benign"):
            val = LABEL_LEGITIMATE
        elif stripped in ("1", "phishing"):
            val = LABEL_PHISHING
        else:
            raise ValueError(f"Invalid label string {label!r}: expected 0 or 1.")
    else:
        try:
            fval = float(label)
            if math.isnan(fval) or not fval.is_integer():
                raise ValueError
            val = int(fval)
        except Exception as exc:
            raise ValueError(f"Invalid label {label!r}: expected 0 or 1.") from exc

    if val not in VALID_LABELS:
        raise ValueError(f"Label must be 0 (Legitimate) or 1 (Phishing), got {val}.")
    return val


def is_sample_verified(sample: Dict[str, Any]) -> bool:
    """Return True only when a sample carries an explicit verified ground-truth label."""
    if not isinstance(sample, dict):
        return False

    if sample.get("is_pseudo_label", False) or sample.get("label_source") == "pseudo":
        return False

    is_verified = (sample.get("verified") is True) or (
        sample.get("verification_status") == "verified"
    )
    if not is_verified:
        return False

    try:
        validate_label(sample.get("label"))
    except ValueError:
        return False
    return True


def is_accepted_pseudo_label(sample: Dict[str, Any]) -> bool:
    """Return True when a sample carries a confidence-filtered pseudo-label."""
    if not isinstance(sample, dict):
        return False
    if sample.get("verified") is True:
        return False
    if not (
        sample.get("is_pseudo_label") is True
        and sample.get("label_source") == "pseudo"
    ):
        return False
    try:
        validate_label(sample.get("label"))
    except ValueError:
        return False
    return True


def separate_verified_samples(
    samples: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Separate verified ground-truth samples from unverified/pseudo samples."""
    verified: List[Dict[str, Any]] = []
    unverified: List[Dict[str, Any]] = []

    for item in samples:
        if not isinstance(item, dict):
            continue

        record = dict(item)
        if is_sample_verified(record):
            record["label"] = validate_label(record["label"])
            record["verified"] = True
            record["is_pseudo_label"] = False
            record["label_source"] = "verified"
            verified.append(record)
        else:
            record["verified"] = False
            unverified.append(record)

    return verified, unverified
