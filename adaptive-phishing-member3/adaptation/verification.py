"""Label verification handling module.

Separates verified samples from unverified samples. Ensures that uncertain or newly
observed URLs are never automatically labeled or inferred from model confidence.
Only human- or oracle-verified samples are allowed for training.
"""

from typing import Any, Dict, List, Tuple


def is_sample_verified(sample: Dict[str, Any]) -> bool:
    """Check if a sample record has a verified label.

    A sample is considered verified only if it explicitly contains a verified flag
    (e.g., `verified=True` or `verification_status="verified"`) AND a valid label.

    Args:
        sample: URL sample record.

    Returns:
        bool: True if verified with an existing label, False otherwise.
    """
    if not isinstance(sample, dict):
        return False

    # Check explicit verification flag
    verified_flag = sample.get("verified")
    status_flag = sample.get("verification_status")

    is_verified = (verified_flag is True) or (status_flag == "verified")

    # A verified sample must also have an explicitly supplied label (0, 1, or category)
    # Labels must NOT be None, and must NEVER be inferred from confidence scores.
    has_label = ("label" in sample) and (sample["label"] is not None)

    return is_verified and has_label


def separate_verified_samples(
    samples: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Separate a batch of incoming samples into verified and unverified collections.

    Unverified samples are kept intact for review or manual labeling. No automatic
    phishing labels are assigned to uncertain or unverified entries.

    Args:
        samples: List of sample dictionaries.

    Returns:
        Tuple[List[Dict], List[Dict]]: (verified_samples, unverified_samples)
    """
    verified: List[Dict[str, Any]] = []
    unverified: List[Dict[str, Any]] = []

    for item in samples:
        if not isinstance(item, dict):
            continue

        sample_record = dict(item)

        if is_sample_verified(sample_record):
            # Ensure verification metadata is normalized
            sample_record["verified"] = True
            verified.append(sample_record)
        else:
            # Explicitly mark unverified so downstream trainers reject it if passed
            sample_record["verified"] = False
            unverified.append(sample_record)

    return verified, unverified
