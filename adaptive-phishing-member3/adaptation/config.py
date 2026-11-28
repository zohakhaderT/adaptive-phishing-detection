"""Configuration module for the adaptive phishing URL detection framework.

Centralizes all configurable parameters for sample selection, label verification,
adversarial transformations, replay buffer management, and model updates.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class AdaptationConfig:
    """Central configuration parameters for Member 3's adaptation module."""

    # Uncertainty threshold around 0.5 for sample selection
    # Samples with confidence in [0.5 - threshold, 0.5 + threshold] are selected
    uncertainty_threshold: float = 0.15

    # Maximum number of verified samples retained in the replay buffer
    replay_buffer_capacity: int = 1000

    # Directory where model versions (v0, v1, etc.) are saved
    model_storage_dir: str = "models"

    # File path for local replay buffer persistence (JSON format)
    replay_buffer_path: str = "data/replay_buffer.json"

    # Supported safe transformation types for controlled robustness experimentation
    supported_transformations: List[str] = field(
        default_factory=lambda: [
            "subdomain_injection",
            "param_padding",
            "hyphen_substitution",
        ]
    )

    # Minimum verified samples required to trigger a model update
    min_samples_for_update: int = 2


# Global default configuration instance
DEFAULT_CONFIG = AdaptationConfig()
