"""
Configuration Loader and Validator for Member 2 (Drift Detection & Stream Generation).

Loads and validates settings from `config.yaml` (or an injected dictionary /
YAML path) using the repository's existing YAML keys:
- `project.random_seed`
- `stream.window_size`
- `drift.enabled`
- `drift.psi_feature_threshold`
- `drift.drift_score_threshold`
- `drift.bins`
- `drift.epsilon`
- `drift.aggregation_method`
- `drift.monitored_features`
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import logging
import math
from pathlib import Path
from typing import Any
import yaml

from drift.schema import FEATURE_COLUMNS, validate_feature_list

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.yaml"
VALID_AGGREGATION_METHODS = frozenset({"fraction_shifted", "mean", "max"})
ALLOWED_PROJECT_KEYS = frozenset({"name", "random_seed"})
ALLOWED_STREAM_KEYS = frozenset({"window_size"})
ALLOWED_DRIFT_KEYS = frozenset({
    "enabled",
    "psi_feature_threshold",
    "drift_score_threshold",
    "bins",
    "epsilon",
    "aggregation_method",
    "monitored_features",
})


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


@dataclass
class DriftConfig:
    """Validated configuration for Member 2 drift detection and stream generation."""

    enabled: bool = True
    psi_feature_threshold: float = 0.20
    drift_score_threshold: float = 0.25
    bins: int = 10
    epsilon: float = 1e-6
    aggregation_method: str = "fraction_shifted"
    monitored_features: list[str] = field(default_factory=lambda: list(FEATURE_COLUMNS))
    window_size: int = 500
    random_seed: int = 42

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError(f"drift.enabled must be a boolean, got {type(self.enabled).__name__}.")

        if not _is_number(self.psi_feature_threshold) or float(self.psi_feature_threshold) < 0.0:
            raise ValueError("drift.psi_feature_threshold must be a finite number >= 0.")
        self.psi_feature_threshold = float(self.psi_feature_threshold)

        if not _is_number(self.drift_score_threshold) or not (0.0 < float(self.drift_score_threshold) <= 1.0):
            raise ValueError(
                "drift.drift_score_threshold must be a finite number between 0 and 1 "
                "(strictly > 0; 0 would trigger drift on every window)."
            )
        self.drift_score_threshold = float(self.drift_score_threshold)

        if not _is_int(self.bins) or self.bins < 2:
            raise ValueError("drift.bins must be an integer >= 2.")

        if not _is_number(self.epsilon) or float(self.epsilon) <= 0.0:
            raise ValueError("drift.epsilon must be a finite positive number.")
        self.epsilon = float(self.epsilon)

        if not isinstance(self.aggregation_method, str) or self.aggregation_method not in VALID_AGGREGATION_METHODS:
            raise ValueError(
                f"drift.aggregation_method must be one of {sorted(VALID_AGGREGATION_METHODS)}, "
                f"got {self.aggregation_method!r}."
            )

        self.monitored_features = validate_feature_list(
            list(self.monitored_features),
            allow_custom_subset=False,
        )
        if set(self.monitored_features) != set(FEATURE_COLUMNS):
            omitted = [col for col in FEATURE_COLUMNS if col not in self.monitored_features]
            logger.warning(
                "drift.monitored_features is a subset of canonical FEATURE_COLUMNS (%d/%d); omitted=%s",
                len(self.monitored_features),
                len(FEATURE_COLUMNS),
                omitted,
            )

        if not _is_int(self.window_size) or self.window_size <= 0:
            raise ValueError("stream.window_size must be an integer > 0.")

        if not _is_int(self.random_seed) or self.random_seed < 0:
            raise ValueError("project.random_seed must be an integer >= 0.")


def _parse_config_mapping(raw: Mapping[str, Any]) -> DriftConfig:
    """Build and validate a DriftConfig from a parsed YAML/dict mapping."""
    if not isinstance(raw, Mapping):
        raise TypeError("Configuration root must be a mapping/dictionary.")

    project_section = raw.get("project", {})
    stream_section = raw.get("stream", {})
    drift_section = raw.get("drift", {})

    for sec_name, sec_val in (("project", project_section), ("stream", stream_section), ("drift", drift_section)):
        if sec_val is None:
            raise ValueError(f"Configuration section '{sec_name}' must not be null.")
        if not isinstance(sec_val, Mapping):
            raise TypeError(f"Configuration section '{sec_name}' must be a mapping/dictionary.")

    for sec_name, sec_val, allowed in (
        ("project", project_section, ALLOWED_PROJECT_KEYS),
        ("stream", stream_section, ALLOWED_STREAM_KEYS),
        ("drift", drift_section, ALLOWED_DRIFT_KEYS),
    ):
        unknown_keys = sorted(set(sec_val.keys()) - allowed)
        if unknown_keys:
            raise ValueError(
                f"Unknown key(s) in '{sec_name}' configuration section: {unknown_keys}"
            )

    defaults = DriftConfig()

    return DriftConfig(
        enabled=drift_section.get("enabled", defaults.enabled),
        psi_feature_threshold=drift_section.get("psi_feature_threshold", defaults.psi_feature_threshold),
        drift_score_threshold=drift_section.get("drift_score_threshold", defaults.drift_score_threshold),
        bins=drift_section.get("bins", defaults.bins),
        epsilon=drift_section.get("epsilon", defaults.epsilon),
        aggregation_method=drift_section.get("aggregation_method", defaults.aggregation_method),
        monitored_features=drift_section.get("monitored_features", defaults.monitored_features),
        window_size=stream_section.get("window_size", defaults.window_size),
        random_seed=project_section.get("random_seed", defaults.random_seed),
    )


def load_drift_config(
    config: DriftConfig | Mapping[str, Any] | str | Path | None = None,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> DriftConfig:
    """
    Load and validate Member 2 configuration from a DriftConfig, dict, or YAML path.

    When `config` is None, loads `<repo_root>/config.yaml` if it exists; otherwise
    falls back to validated `DriftConfig()` defaults. When an explicit path is passed,
    raises `FileNotFoundError` if missing, and never swallows YAML syntax/schema errors.
    """
    if isinstance(config, DriftConfig):
        cfg = DriftConfig(
            enabled=config.enabled,
            psi_feature_threshold=config.psi_feature_threshold,
            drift_score_threshold=config.drift_score_threshold,
            bins=config.bins,
            epsilon=config.epsilon,
            aggregation_method=config.aggregation_method,
            monitored_features=list(config.monitored_features),
            window_size=config.window_size,
            random_seed=config.random_seed,
        )
    elif isinstance(config, Mapping):
        # Support either nested YAML structure ({drift: {...}, stream: {...}})
        # or flat DriftConfig field dictionary for convenience in tests.
        if any(k in config for k in ("drift", "stream", "project")):
            cfg = _parse_config_mapping(config)
        else:
            known_fields = {
                "enabled",
                "psi_feature_threshold",
                "drift_score_threshold",
                "bins",
                "epsilon",
                "aggregation_method",
                "monitored_features",
                "window_size",
                "random_seed",
            }
            unknown = sorted(set(config.keys()) - known_fields)
            if unknown:
                raise ValueError(f"Unknown drift configuration keys: {unknown}")
            cfg = DriftConfig(**config)
    elif isinstance(config, (str, Path)) or config is None:
        if config is None:
            path = DEFAULT_CONFIG_PATH
            if not path.exists():
                cfg = DriftConfig()
            else:
                with open(path, "r", encoding="utf-8") as fh:
                    parsed = yaml.safe_load(fh)
                if not isinstance(parsed, Mapping):
                    raise ValueError(f"YAML configuration at '{path}' must define a mapping at root.")
                cfg = _parse_config_mapping(parsed)
        else:
            path = Path(config)
            if not path.exists():
                raise FileNotFoundError(f"Configuration file not found: '{path}'.")
            with open(path, "r", encoding="utf-8") as fh:
                parsed = yaml.safe_load(fh)
            if not isinstance(parsed, Mapping):
                raise ValueError(f"YAML configuration at '{path}' must define a mapping at root.")
            cfg = _parse_config_mapping(parsed)
    else:
        raise TypeError(
            "config must be a DriftConfig, mapping, file path (str/Path), or None."
        )

    if overrides:
        merged = {
            "enabled": cfg.enabled,
            "psi_feature_threshold": cfg.psi_feature_threshold,
            "drift_score_threshold": cfg.drift_score_threshold,
            "bins": cfg.bins,
            "epsilon": cfg.epsilon,
            "aggregation_method": cfg.aggregation_method,
            "monitored_features": list(cfg.monitored_features),
            "window_size": cfg.window_size,
            "random_seed": cfg.random_seed,
        }
        for key, val in overrides.items():
            if val is not None:
                if key not in merged:
                    raise ValueError(f"Unknown configuration override key: '{key}'.")
                merged[key] = val
        cfg = DriftConfig(**merged)

    return cfg
