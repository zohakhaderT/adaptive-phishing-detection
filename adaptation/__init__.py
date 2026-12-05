"""Root-level adaptation package for Member 3.

Provides the team-agreed public entry point:
    from adaptation import run_adaptation
"""

from .adaptation_pipeline import (
    AdaptationPipeline,
    get_default_pipeline,
    reset_default_pipeline,
    run_adaptation,
)
from .adversarial_generator import generate_transformations, transform_url_sample
from .config import AdaptationConfig, DEFAULT_CONFIG, load_config_from_yaml
from .feature_adapter import (
    extract_sample_features,
    extract_url_feature_dict,
    resolve_feature_columns,
    samples_to_dataframe,
)
from .model_updater import ModelUpdater
from .replay_buffer import ReplayBuffer
from .sample_selector import (
    compute_class_probabilities,
    is_valid_url,
    select_confident_pseudo_labels,
    select_samples,
    validate_probability,
)
from .verification import (
    LABEL_LEGITIMATE,
    LABEL_PHISHING,
    is_accepted_pseudo_label,
    is_sample_verified,
    separate_verified_samples,
    validate_label,
)

__all__ = [
    "AdaptationConfig",
    "DEFAULT_CONFIG",
    "load_config_from_yaml",
    "AdaptationPipeline",
    "get_default_pipeline",
    "reset_default_pipeline",
    "run_adaptation",
    "ModelUpdater",
    "ReplayBuffer",
    "select_samples",
    "select_confident_pseudo_labels",
    "compute_class_probabilities",
    "is_valid_url",
    "validate_probability",
    "separate_verified_samples",
    "is_sample_verified",
    "is_accepted_pseudo_label",
    "validate_label",
    "LABEL_LEGITIMATE",
    "LABEL_PHISHING",
    "resolve_feature_columns",
    "extract_url_feature_dict",
    "extract_sample_features",
    "samples_to_dataframe",
    "generate_transformations",
    "transform_url_sample",
]
