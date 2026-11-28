"""Sample selection component for identifying informative URL samples after drift.

Selects uncertain samples for verification and training, validates probability values,
removes duplicate URLs, and discards invalid URL entries without assigning labels.
"""

from typing import Any, Dict, List, Optional
from urllib.parse import urlparse


def is_valid_url(url: Any) -> bool:
    """Validate that input is a non-empty, well-formed URL string.

    Args:
        url: URL candidate to check.

    Returns:
        bool: True if URL is valid string with domain/scheme, False otherwise.
    """
    if not isinstance(url, str):
        return False
    url = url.strip()
    if not url:
        return False
    if " " in url:
        return False

    parsed = urlparse(url)
    # Require either a netloc (e.g., http://example.com) or a scheme with path
    if not (parsed.netloc or (parsed.scheme and parsed.path)):
        # Check basic domain-like string fallback (e.g. "example.com/login")
        if "." not in url:
            return False
    return True


def validate_probability(prob: Any) -> float:
    """Validate that a probability value is a float between 0.0 and 1.0.

    Args:
        prob: Probability value to validate.

    Returns:
        float: Validated probability.

    Raises:
        ValueError: If prob is outside [0.0, 1.0] or cannot be parsed as a float.
    """
    if prob is None:
        raise ValueError("Probability value cannot be None.")
    try:
        val = float(prob)
    except (TypeError, ValueError) as err:
        raise ValueError(f"Invalid probability value '{prob}': must be numeric.") from err

    if val < 0.0 or val > 1.0:
        raise ValueError(f"Probability must be between 0.0 and 1.0, got {val}.")
    return val


def select_samples(
    samples: List[Dict[str, Any]],
    uncertainty_threshold: Optional[float] = 0.15,
    model: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Filter incoming URL samples by validity, uniqueness, and predictive uncertainty.

    This selector does not assign labels and does not assume uncertainty indicates phishing.

    Args:
        samples: List of sample dictionaries containing at least a 'url' key,
                 and optionally 'confidence' or 'features'.
        uncertainty_threshold: Distance around 0.5 considered uncertain
                               (i.e., confidence in [0.5 - thresh, 0.5 + thresh]).
                               If None, uncertainty filtering is disabled.
        model: Optional trained model with a `predict_proba` interface. If provided,
               it can be used to generate confidence scores for samples with 'features'.
               If None, the selector relies on existing sample['confidence'] or retains
               valid samples.

    Returns:
        List[Dict[str, Any]]: Filtered list of informative, unique, valid samples.

    Raises:
        ValueError: If any sample contains an invalid probability value (< 0.0 or > 1.0).
    """
    selected: List[Dict[str, Any]] = []
    seen_urls = set()

    for item in samples:
        if not isinstance(item, dict):
            continue

        raw_url = item.get("url")
        if not is_valid_url(raw_url):
            continue

        cleaned_url = raw_url.strip()
        if cleaned_url in seen_urls:
            continue

        # Create shallow copy to avoid mutating caller's dictionary
        sample_copy = dict(item)
        sample_copy["url"] = cleaned_url

        # Determine confidence score
        confidence = sample_copy.get("confidence")

        # Compute confidence from model if available and features present
        if model is not None and "features" in sample_copy and confidence is None:
            try:
                features = [sample_copy["features"]]
                probas = model.predict_proba(features)
                # Binary classification: assume column 1 is phishing probability
                confidence = float(probas[0][1]) if len(probas[0]) > 1 else float(probas[0][0])
                sample_copy["confidence"] = confidence
            except Exception:
                # If prediction fails, proceed with existing confidence or pass
                pass

        # Validate probability if confidence is present
        if confidence is not None:
            confidence = validate_probability(confidence)
            sample_copy["confidence"] = confidence

            # Uncertainty selection: confidence near 0.5
            if uncertainty_threshold is not None:
                uncertainty_thresh = validate_probability(uncertainty_threshold)
                lower_bound = 0.5 - uncertainty_thresh
                upper_bound = 0.5 + uncertainty_thresh
                if not (lower_bound <= confidence <= upper_bound):
                    # Confident sample: exclude from uncertain selection
                    continue

        seen_urls.add(cleaned_url)
        selected.append(sample_copy)

    return selected
