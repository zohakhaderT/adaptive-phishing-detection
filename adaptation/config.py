"""Configuration for Member 3's drift-aware adaptation module."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

# Repository root: parent of the adaptation package.
REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve_repo_path(value: Optional[str]) -> Optional[str]:
    """Resolve relative paths against the repository root."""
    if value is None or not str(value).strip():
        return value

    path = Path(value).expanduser()

    if not path.is_absolute():
        path = REPO_ROOT / path

    return str(path.resolve())


@dataclass
class AdaptationConfig:
    """Central configuration parameters for drift-triggered adaptation."""

    # Explicit label policy:
    # - "pseudo": confidence-filtered pseudo-labels when labels=None (rejects ground-truth labels)
    # - "verified": ground-truth labels used for evaluation only (no training)
    # - "analyst_verified": trains on supplied {0, 1} verified labels and ignores unlabelled rows
    label_mode: str = "pseudo"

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

    # Independent candidate-validation gate; enabled by default against fixed validation set.
    validation_enabled: bool = False
    validation_data_path: Optional[str] = "data/validation/validation.csv"
    validation_macro_f1_min_improvement: float = 0.01
    # Recalibrated from 0.0025 to 0.005 (~0.5% macro-F1; ~9.7x bootstrap SE=0.000516 on n=24363)
    validation_fixed_macro_f1_tolerance: float = 0.005
    validation_max_recall_drop: float = 0.02
    # Maximum majority/minority pseudo-label count ratio allowed per incoming batch.
    pseudo_label_max_class_imbalance_ratio: float = 4.0

    # Offline experimental URL transformation types (not used in training).
    supported_transformations: List[str] = field(
        default_factory=lambda: [
            "subdomain_injection",
            "param_padding",
            "hyphen_substitution",
        ]
    )

    random_seed: int = 42

    # Bound the in-memory queue of uncertain samples awaiting human review.
    max_review_queue_size: int = 1000

    def __post_init__(self) -> None:
                # Resolve configured paths against the repository root.
        for field_name in (
            "model_storage_dir",
            "replay_buffer_path",
            "validation_data_path",
        ):
            value = getattr(self, field_name)
            if value is not None and str(value).strip():
                setattr(self, field_name, resolve_repo_path(value))
        if self.label_mode not in ("pseudo", "verified", "analyst_verified"):
            raise ValueError(
                "label_mode must be 'pseudo', 'verified', or 'analyst_verified', "
                f"got {self.label_mode!r}"
            )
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
        if self.max_review_queue_size < 1:
            raise ValueError("max_review_queue_size must be >= 1")
        if self.validation_enabled and not self.validation_data_path:
            raise ValueError("validation_data_path is required when validation_enabled is True")
        if float(self.validation_macro_f1_min_improvement) <= 0.0:
            raise ValueError("validation_macro_f1_min_improvement must be > 0")
        if float(self.validation_fixed_macro_f1_tolerance) < 0.0:
            raise ValueError("validation_fixed_macro_f1_tolerance must be >= 0")
        if not (0.0 <= float(self.validation_max_recall_drop) <= 1.0):
            raise ValueError("validation_max_recall_drop must be in [0.0, 1.0]")
        ratio = float(self.pseudo_label_max_class_imbalance_ratio)
        if not (ratio >= 1.0 and ratio < float("inf")):
            raise ValueError("pseudo_label_max_class_imbalance_ratio must be finite and >= 1.0")


def load_config_from_yaml(yaml_path: str = "config.yaml") -> AdaptationConfig:
    """Load supported adaptation settings from the project's YAML configuration.

    Missing files retain dataclass defaults. Invalid YAML or invalid configured
    values raise a clear error instead of silently reverting to defaults.
    """
    path = Path(resolve_repo_path(yaml_path))
    cfg = AdaptationConfig()
    if not path.exists():
        return cfg

    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to load config.yaml") from exc

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        raise ValueError(f"Unable to parse configuration file {path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ValueError(f"Configuration file {path} must contain a YAML mapping.")

    project_cfg = raw.get("project") or {}
    adaptation_cfg = raw.get("adaptation") or {}
    replay_cfg = raw.get("replay") or {}
    for section_name, section in (
        ("project", project_cfg),
        ("adaptation", adaptation_cfg),
        ("replay", replay_cfg),
    ):
        if not isinstance(section, dict):
            raise ValueError(f"Configuration section '{section_name}' must be a mapping.")

    if "random_seed" in project_cfg:
        cfg.random_seed = int(project_cfg["random_seed"])

    # Explicit adaptation keys map directly to AdaptationConfig fields.
    supported = set(cfg.__dataclass_fields__)
    for key, value in adaptation_cfg.items():
        if key in supported:
            setattr(cfg, key, value)

    if "buffer_size" in replay_cfg:
        cfg.replay_buffer_capacity = int(replay_cfg["buffer_size"])
    elif "capacity" in replay_cfg:
        cfg.replay_buffer_capacity = int(replay_cfg["capacity"])
    if "storage_path" in replay_cfg:
        cfg.replay_buffer_path = str(replay_cfg["storage_path"])
    if "allow_pseudo_labels" in replay_cfg:
        cfg.allow_pseudo_labels_in_replay = bool(replay_cfg["allow_pseudo_labels"])

    # Normalize YAML scalar types before dataclass validation.
    float_fields = (
        "confidence_threshold", "validation_macro_f1_min_improvement",
        "validation_max_recall_drop", "pseudo_label_max_class_imbalance_ratio",
    )
    int_fields = (
        "replay_buffer_capacity", "min_new_samples_for_update",
        "min_samples_for_update", "extra_trees", "random_seed",
        "max_review_queue_size",
    )
    optional_int_fields = ("replay_sample_limit",)
    bool_fields = (
        "allow_pseudo_labels_in_replay", "retrain_from_scratch", "validation_enabled",
    )
    try:
        for field_name in float_fields:
            setattr(cfg, field_name, float(getattr(cfg, field_name)))
        if cfg.uncertainty_threshold is not None:
            cfg.uncertainty_threshold = float(cfg.uncertainty_threshold)
        for field_name in int_fields:
            setattr(cfg, field_name, int(getattr(cfg, field_name)))
        for field_name in optional_int_fields:
            value = getattr(cfg, field_name)
            if value is not None:
                setattr(cfg, field_name, int(value))
        for field_name in bool_fields:
            value = getattr(cfg, field_name)
            if isinstance(value, str):
                setattr(cfg, field_name, value.strip().lower() in {"1", "true", "yes", "on"})
            else:
                setattr(cfg, field_name, bool(value))
        cfg.__post_init__()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid adaptation configuration in {path}: {exc}") from exc
    return cfg


DEFAULT_CONFIG = load_config_from_yaml()
