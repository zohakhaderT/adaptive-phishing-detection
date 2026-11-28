"""Controlled adversarial and obfuscation sample generator for robustness experiments.

Provides safe, offline URL string transformations for research evaluations.
Does NOT generate real attack payloads, webpages, or deployment instructions.
Preserves original sample metadata while recording transformation details.
"""

from typing import Any, Dict, List, Optional
from urllib.parse import urlparse, urlunparse


def apply_subdomain_injection(url: str) -> str:
    """Inject a benign synthetic subdomain (e.g. test-cdn. or auth-sim.) into the URL hostname."""
    parsed = urlparse(url)
    if not parsed.netloc:
        # If url lacks scheme, handle plain hostname/path
        parts = url.split("/", 1)
        new_host = f"auth-sim.{parts[0]}"
        return f"{new_host}/{parts[1]}" if len(parts) > 1 else new_host

    new_netloc = f"auth-sim.{parsed.netloc}"
    return urlunparse(parsed._replace(netloc=new_netloc))


def apply_param_padding(url: str) -> str:
    """Append a harmless research query parameter to simulate benign tracking obfuscation."""
    separator = "&" if "?" in url else "?"
    return f"{url}{separator}sim_track=experiment_token_01"


def apply_hyphen_substitution(url: str) -> str:
    """Add a synthetic hyphenated segment to path to simulate URL token obfuscation."""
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
    """Transform a single URL sample using a safe, controlled method.

    Preserves original metadata while attaching transformation history.

    Args:
        sample: Original sample dictionary.
        transformation_type: One of 'subdomain_injection', 'param_padding', 'hyphen_substitution'.
        assume_label_preservation: Whether the transformation is assumed to preserve the ground-truth
                                   label. Defaults to False for scientific caution.

    Returns:
        Dict[str, Any]: New sample dictionary with transformed URL and transformation metadata.

    Raises:
        ValueError: If transformation_type is not supported.
    """
    if transformation_type not in TRANSFORMERS:
        raise ValueError(
            f"Unsupported transformation '{transformation_type}'. "
            f"Supported: {list(TRANSFORMERS.keys())}"
        )

    orig_url = sample.get("url", "")
    transform_fn = TRANSFORMERS[transformation_type]
    transformed_url = transform_fn(orig_url)

    # Deep copy / clone sample to preserve original metadata
    transformed_sample = dict(sample)
    transformed_sample["url"] = transformed_url
    transformed_sample["original_url"] = orig_url

    # Transformation metadata
    transformed_sample["transformation_metadata"] = {
        "transformation_type": transformation_type,
        "is_synthetic": True,
        "label_preserved": assume_label_preservation,
        "original_url": orig_url,
    }

    # If label preservation cannot be verified, ensure verified flag reflects it
    if not assume_label_preservation:
        transformed_sample["verified"] = False
        transformed_sample["verification_status"] = "unverified_transformation"

    return transformed_sample


def generate_transformations(
    samples: List[Dict[str, Any]],
    transformation_types: Optional[List[str]] = None,
    assume_label_preservation: bool = False,
) -> List[Dict[str, Any]]:
    """Generate controlled URL transformations for a batch of research samples.

    Args:
        samples: List of URL samples.
        transformation_types: Specific transformations to apply. Defaults to all supported.
        assume_label_preservation: If True, retains original verification and label. Defaults to False.

    Returns:
        List[Dict[str, Any]]: Collection of newly synthesized, transformed samples.
    """
    if transformation_types is None:
        transformation_types = list(TRANSFORMERS.keys())

    transformed_batch: List[Dict[str, Any]] = []
    for sample in samples:
        for t_type in transformation_types:
            if t_type in TRANSFORMERS:
                new_sample = transform_url_sample(
                    sample,
                    transformation_type=t_type,
                    assume_label_preservation=assume_label_preservation,
                )
                transformed_batch.append(new_sample)

    return transformed_batch
