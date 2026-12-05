"""Offline URL transformation utilities for robustness analysis.

NOTE: These synthetic URL string transformations are provided solely for offline
robustness experimentation. They are NOT incorporated into online replay storage
or model retraining because synthetic mutations are not guaranteed to preserve
ground-truth labels.
"""

from typing import Any, Dict, List, Optional
from urllib.parse import urlparse, urlunparse


def apply_subdomain_injection(url: str) -> str:
    """Inject a benign synthetic subdomain (auth-sim.) into the URL hostname."""
    parsed = urlparse(url)
    if not parsed.netloc:
        parts = url.split("/", 1)
        new_host = f"auth-sim.{parts[0]}"
        return f"{new_host}/{parts[1]}" if len(parts) > 1 else new_host

    new_netloc = f"auth-sim.{parsed.netloc}"
    return urlunparse(parsed._replace(netloc=new_netloc))


def apply_param_padding(url: str) -> str:
    """Append a synthetic query parameter to simulate URL tracking padding."""
    separator = "&" if "?" in url else "?"
    return f"{url}{separator}sim_track=experiment_token_01"


def apply_hyphen_substitution(url: str) -> str:
    """Append a hyphenated segment to path to simulate token obfuscation."""
    parsed = urlparse(url)
    if not parsed.netloc:
        return f"{url}-verify"

    new_path = f"{parsed.path}-verify" if parsed.path else "/sec-verify"
    return urlunparse(parsed._replace(path=new_path))


TRANSFORMERS = {
    "subdomain_injection": apply_subdomain_injection,
    "param_padding": apply_param_padding,
    "hyphen_substitution": apply_hyphen_substitution,
}


def transform_url_sample(
    sample: Dict[str, Any],
    transformation_type: str = "param_padding",
    assume_label_preservation: bool = False,
) -> Dict[str, Any]:
    """Generate a synthetic URL variant without assuming label preservation."""
    if transformation_type not in TRANSFORMERS:
        raise ValueError(
            f"Unsupported transformation '{transformation_type}'. "
            f"Supported: {list(TRANSFORMERS.keys())}"
        )

    orig_url = sample.get("url", "")
    transformed_url = TRANSFORMERS[transformation_type](orig_url)

    transformed_sample = dict(sample)
    transformed_sample["url"] = transformed_url
    transformed_sample["original_url"] = orig_url
    transformed_sample["features"] = None  # Force re-extraction on the mutated URL
    transformed_sample["transformation_metadata"] = {
        "transformation_type": transformation_type,
        "is_synthetic": True,
        "label_preserved": assume_label_preservation,
        "original_url": orig_url,
    }

    if not assume_label_preservation:
        transformed_sample["verified"] = False
        transformed_sample["is_pseudo_label"] = False
        transformed_sample["label_source"] = "unverified_transformation"
        transformed_sample["verification_status"] = "unverified_transformation"

    return transformed_sample


def generate_transformations(
    samples: List[Dict[str, Any]],
    transformation_types: Optional[List[str]] = None,
    assume_label_preservation: bool = False,
) -> List[Dict[str, Any]]:
    """Generate offline URL transformations for robustness testing."""
    if transformation_types is None:
        transformation_types = list(TRANSFORMERS.keys())

    transformed_batch: List[Dict[str, Any]] = []
    for sample in samples:
        for t_type in transformation_types:
            if t_type in TRANSFORMERS:
                transformed_batch.append(
                    transform_url_sample(
                        sample,
                        transformation_type=t_type,
                        assume_label_preservation=assume_label_preservation,
                    )
                )
    return transformed_batch
