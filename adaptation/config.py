"""Configuration for Member 3's drift-aware adaptation module."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class AdaptationConfig:
    """Central configuration parameters for drift-triggered adaptation."""

    # Minimum confidence max(P(legit), P(phish)) required to accept a pseudo-label
    # when labels=None. Must be strictly in (0.5, 1.0].
    confidence_threshold: float = 0.85

    # Optional uncertainty window around 0.5 for oracle/verified selection mode.
    # Kept None by default so it does not conflict with confidence filtering.
    uncertainty_threshold: Optional[float] = None

    # Maximum number of samples retained in the replay buffer.
    replay_buffer_capacity: int = 1000

    # Maximum number of replay samples retrieved per adaptation step (None = all).
    replay_sample_limit: Optional[int] = 500

    # Whether high-confidence pseudo-labeled samples may be stored in replay.
    allow_pseudo_labels_in_replay: bool = True

    # Minimum newly accepted incoming samples required to trigger an update.
    min_new_samples_for_update: int = 1

    # Minimum total samples (new + replay) required to trigger an update.
    min_samples_for_update: int = 2

    # Number of additional boosting trees when continuing an existing XGBClassifier.
    extra_trees: int = 50

    # If False and the estimator is a fitted XGBClassifier, continue boosting from
    # its existing booster; if True, refit a fresh clone on combined data.
    retrain_from_scratch: bool = False

    # Optional paths for artifact persistence (None disables disk writes by default).
    model_storage_dir: Optional[str] = None
    replay_buffer_path: Optional[str] = None

    # Offline experimental URL transformation types (not used in training).
    supported_transformations: List[str] = field(
        default_factory=lambda: [
            "subdomain_injection",
            "param_padding",
            "hyphen_substitution",
        ]
    )

    random_seed: int = 42

    def __post_init__(self) -> None:
        if not (0.5 < float(self.confidence_threshold) <= 1.0):
            raise ValueError(
                f"confidence_threshold must be in (0.5, 1.0], got {self.confidence_threshold}"
            )
        if self.uncertainty_threshold is not None and not (
            0.0 <= float(self.uncertainty_threshold) <= 0.5
        ):
            raise ValueError(
                f"uncertainty_threshold must be in [0.0, 0.5], got {self.uncertainty_threshold}"
            )
        if self.replay_buffer_capacity <= 0:
            raise ValueError(
                f"replay_buffer_capacity must be positive, got {self.replay_buffer_capacity}"
            )
        if self.min_new_samples_for_update < 1:
            raise ValueError("min_new_samples_for_update must be >= 1")
        if self.min_samples_for_update < 2:
            raise ValueError("min_samples_for_update must be >= 2")
        if self.extra_trees < 1:
            raise ValueError("extra_trees must be >= 1")


def load_config_from_yaml(yaml_path: str = "config.yaml") -> AdaptationConfig:
    """Create an AdaptationConfig, reading replay.buffer_size from config.yaml if present."""
    cfg = AdaptationConfig()
    path = Path(yaml_path)
    if not path.exists():
        return cfg

    try:
        import yaml

        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if isinstance(raw, dict):
            replay_cfg = raw.get("replay") or {}
            if isinstance(replay_cfg, dict) and "buffer_size" in replay_cfg:
                cfg.replay_buffer_capacity = int(replay_cfg["buffer_size"])
            proj_cfg = raw.get("project") or {}
            if isinstance(proj_cfg, dict) and "random_seed" in proj_cfg:
                cfg.random_seed = int(proj_cfg["random_seed"])
    except Exception:
        pass
    return cfg


DEFAULT_CONFIG = AdaptationConfig()
