"""Adaptation module for the Drift-Aware Adaptive Phishing URL Detection Framework.

Responsible for:
- Informative sample selection
- Label verification handling
- Controlled experimental URL transformations
- Replay buffer maintenance
- Model update and versioning
- End-to-end drift-triggered adaptation pipeline
"""

from .config import AdaptationConfig, DEFAULT_CONFIG
from .sample_selector import select_samples, validate_probability
from .verification import separate_verified_samples
from .adversarial_generator import generate_transformations
from .replay_buffer import ReplayBuffer
from .model_updater import ModelUpdater, PlaceholderFeatureExtractor
from .adaptation_pipeline import AdaptationPipeline

__all__ = [
    "AdaptationConfig",
    "DEFAULT_CONFIG",
    "select_samples",
    "validate_probability",
    "separate_verified_samples",
    "generate_transformations",
    "ReplayBuffer",
    "ModelUpdater",
    "PlaceholderFeatureExtractor",
    "AdaptationPipeline",
]
