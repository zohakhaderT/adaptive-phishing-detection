"""Thread-safe model loader and registry for the phishing URL backend.

Supports loading:
1. Active adapted model described by ``models/active.json`` (written atomically
   by Member 5's pipeline; read-only here).
2. Base XGBoost JSON model from ``MODEL_PATH`` (default ``models/xgboost_grouped.json``).

Security note:
    ``active.json`` may point to ``.joblib`` files, which use Python pickle
    deserialization. Only relative paths resolving strictly inside the
    repository's ``models/`` directory are accepted, and those artifacts must
    only be produced by the trusted training/adaptation pipeline.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"


class ModelNotLoadedError(RuntimeError):
    """Raised when prediction is requested while no valid model is loaded."""


class ModelValidationError(ValueError):
    """Raised when a model artifact or active.json manifest fails validation."""


@dataclass(frozen=True)
class _ModelSnapshot:
    loaded: bool
    model: Any
    version: Optional[str]
    format: Optional[str]
    source: Optional[str]
    loaded_at: Optional[str]
    feature_columns: Tuple[str, ...]
    feature_importances: Optional[Tuple[float, ...]]
    error: Optional[str]


def _empty_snapshot(error: Optional[str] = None) -> _ModelSnapshot:
    return _ModelSnapshot(
        loaded=False,
        model=None,
        version=None,
        format=None,
        source=None,
        loaded_at=None,
        feature_columns=(),
        feature_importances=None,
        error=error,
    )


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_feature_extractor():
    """Return ``(FEATURE_COLUMNS, extract_features)`` from Member 1, or ``(None, None)``."""
    try:
        import features.feature_extractor as fe

        cols = getattr(fe, "FEATURE_COLUMNS", None)
        fn = getattr(fe, "extract_features", None)
        if isinstance(cols, (list, tuple)) and len(cols) > 0 and callable(fn):
            return list(cols), fn
    except Exception:
        pass
    return None, None


def _validate_model(model: Any, expected_columns: list[str]) -> None:
    model_features = getattr(model, "feature_names_in_", None)
    if model_features is None or list(model_features) != list(expected_columns):
        raise ModelValidationError(
            "Model feature_names_in_ does not match shared FEATURE_COLUMNS"
        )
    classes = getattr(model, "classes_", None)
    if classes is None or 1 not in list(classes):
        raise ModelValidationError("Model classes_ does not contain phishing class 1")
    if not callable(getattr(model, "predict_proba", None)):
        raise ModelValidationError("Model does not implement predict_proba")


def _extract_importances(model: Any, n_features: int) -> Optional[Tuple[float, ...]]:
    imp = getattr(model, "feature_importances_", None)
    if imp is None and hasattr(model, "steps") and getattr(model, "steps", None):
        imp = getattr(model.steps[-1][1], "feature_importances_", None)
    if imp is None:
        return None
    try:
        arr = np.asarray(imp, dtype=float)
    except (TypeError, ValueError):
        return None
    if arr.shape != (n_features,) or not np.isfinite(arr).all():
        return None
    return tuple(round(float(x), 6) for x in arr)


def _resolve_safe_model_path(models_dir: Path, rel_path: str) -> Path:
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ModelValidationError("Invalid active.json: path must be a non-empty string")

    normalized = rel_path.strip()
    if (
        os.path.isabs(normalized)
        or Path(normalized).is_absolute()
        or normalized.startswith(("/", "\\"))
        or (len(normalized) >= 2 and normalized[1] == ":")
    ):
        raise ModelValidationError("Invalid active.json path: absolute paths are rejected")

    parts = Path(normalized).parts
    if ".." in parts or ".." in normalized.replace("\\", "/").split("/"):
        raise ModelValidationError("Invalid active.json path: '..' traversal is rejected")

    models_root = models_dir.resolve()
    candidate = (models_root / normalized).resolve()
    if not candidate.is_relative_to(models_root) or candidate == models_root:
        raise ModelValidationError("Invalid active.json path: resolves outside models directory")
    if not candidate.exists() or not candidate.is_file():
        raise ModelValidationError("Model file referenced by active.json was not found")
    return candidate


def _load_model_artifact(path: Path, fmt: str) -> Any:
    if fmt == "json":
        model = xgb.XGBClassifier()
        if not hasattr(model, "_estimator_type"):
            model._estimator_type = "classifier"
        model.load_model(str(path))
        return model
    if fmt == "joblib":
        return joblib.load(path)
    raise ModelValidationError("Invalid active.json format: expected 'joblib' or 'json'")


def _short_error(exc: Exception) -> str:
    if isinstance(exc, ModelValidationError):
        return str(exc)
    return f"Model load failed ({type(exc).__name__})"


class ModelRegistry:
    """Thread-safe registry holding the currently active phishing classifier."""

    def __init__(self, models_dir: Optional[Path] = None, auto_load: bool = False) -> None:
        self._models_dir_override = Path(models_dir) if models_dir is not None else None
        self._lock = threading.Lock()
        self._snapshot: _ModelSnapshot = _empty_snapshot(error="Model not loaded yet")
        self._last_mtime_check: float = 0.0
        self._last_active_mtime: Optional[float] = None
        if auto_load:
            self.load()

    def _models_dir(self) -> Path:
        return self._models_dir_override if self._models_dir_override is not None else MODELS_DIR

    def _active_json_path(self) -> Path:
        return self._models_dir() / "active.json"

    def _current_active_mtime(self) -> Optional[float]:
        active = self._active_json_path()
        try:
            return active.stat().st_mtime if active.exists() else None
        except OSError:
            return None

    def _load_from_disk(self) -> _ModelSnapshot:
        feature_columns, _ = get_feature_extractor()
        if feature_columns is None:
            raise ModelValidationError("Feature extractor is not available")

        models_dir = self._models_dir()
        active_path = models_dir / "active.json"
        if active_path.exists():
            try:
                manifest = json.loads(active_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ModelValidationError("Failed to parse active.json") from exc

            if not isinstance(manifest, dict):
                raise ModelValidationError("Invalid active.json: expected JSON object")

            version = manifest.get("version")
            if not isinstance(version, str) or not version.strip():
                raise ModelValidationError("Invalid active.json: missing version")

            fmt = manifest.get("format")
            if fmt not in ("joblib", "json"):
                raise ModelValidationError("Invalid active.json: format must be 'joblib' or 'json'")

            updated_at = manifest.get("updated_at")
            if updated_at is not None and not isinstance(updated_at, str):
                raise ModelValidationError("Invalid active.json: updated_at must be a string")

            target = _resolve_safe_model_path(models_dir, manifest.get("path", ""))
            model = _load_model_artifact(target, fmt)
            _validate_model(model, feature_columns)
            importances = _extract_importances(model, len(feature_columns))
            return _ModelSnapshot(
                loaded=True,
                model=model,
                version=version.strip(),
                format=fmt,
                source="active.json",
                loaded_at=_now_iso(),
                feature_columns=tuple(feature_columns),
                feature_importances=importances,
                error=None,
            )

        env_model_path = os.environ.get("MODEL_PATH", "").strip()
        target = Path(env_model_path) if env_model_path else (models_dir / "xgboost_grouped.json")
        if not target.exists() or not target.is_file():
            raise ModelValidationError("Base model file not found")

        model = _load_model_artifact(target, "json")
        _validate_model(model, feature_columns)
        importances = _extract_importances(model, len(feature_columns))
        return _ModelSnapshot(
            loaded=True,
            model=model,
            version="base",
            format="json",
            source="base",
            loaded_at=_now_iso(),
            feature_columns=tuple(feature_columns),
            feature_importances=importances,
            error=None,
        )

    def load(self) -> dict:
        """Load the model cleanly from disk, clearing any previous model on failure."""
        with self._lock:
            self._last_active_mtime = self._current_active_mtime()
            self._last_mtime_check = time.monotonic()
            try:
                self._snapshot = self._load_from_disk()
            except Exception as exc:
                msg = _short_error(exc)
                logger.warning("Model load failed: %s", msg)
                self._snapshot = _empty_snapshot(error=msg)
            return self._snapshot_to_info(self._snapshot)

    def reload(self) -> dict:
        """Reload from disk; keep the previously loaded model if reload fails."""
        with self._lock:
            self._last_active_mtime = self._current_active_mtime()
            self._last_mtime_check = time.monotonic()
            try:
                self._snapshot = self._load_from_disk()
            except Exception as exc:
                msg = _short_error(exc)
                logger.warning("Model reload failed: %s", msg)
                if self._snapshot.loaded:
                    self._snapshot = replace(self._snapshot, error=msg)
                else:
                    self._snapshot = _empty_snapshot(error=msg)
            return self._snapshot_to_info(self._snapshot)

    def maybe_reload_if_changed(self) -> None:
        """Reload automatically if ``active.json`` mtime changed (checked at most once/sec)."""
        now = time.monotonic()
        if now - self._last_mtime_check < 1.0:
            return
        with self._lock:
            now = time.monotonic()
            if now - self._last_mtime_check < 1.0:
                return
            self._last_mtime_check = now
            current_mtime = self._current_active_mtime()
            if current_mtime == self._last_active_mtime:
                return
            self._last_active_mtime = current_mtime
            try:
                self._snapshot = self._load_from_disk()
            except Exception as exc:
                msg = _short_error(exc)
                logger.warning("Auto-reload on active.json change failed: %s", msg)
                if self._snapshot.loaded:
                    self._snapshot = replace(self._snapshot, error=msg)
                else:
                    self._snapshot = _empty_snapshot(error=msg)

    @staticmethod
    def _snapshot_to_info(snap: _ModelSnapshot) -> dict:
        return {
            "loaded": snap.loaded,
            "version": snap.version,
            "format": snap.format,
            "source": snap.source,
            "loadedAt": snap.loaded_at,
            "featureCount": len(snap.feature_columns) if snap.loaded else 0,
            "error": snap.error,
        }

    def info(self) -> dict:
        """Return metadata about the currently loaded model."""
        self.maybe_reload_if_changed()
        with self._lock:
            return self._snapshot_to_info(self._snapshot)

    def predict_with_snapshot(self, feature_df: pd.DataFrame) -> tuple[np.ndarray, _ModelSnapshot]:
        """Return ``(P(phishing) array, snapshot)`` atomically using the current model."""
        self.maybe_reload_if_changed()
        with self._lock:
            snap = self._snapshot
        if not snap.loaded or snap.model is None:
            raise ModelNotLoadedError("Model not available")

        cols = list(snap.feature_columns)
        missing = [c for c in cols if c not in feature_df.columns]
        if missing:
            raise ValueError(f"Missing required feature columns: {missing}")
        X = feature_df.loc[:, cols]
        classes = list(snap.model.classes_)
        if 1 not in classes:
            raise ModelNotLoadedError("Model not available")
        phishing_idx = classes.index(1)
        probs = snap.model.predict_proba(X)[:, phishing_idx].astype(float)
        return probs, snap

    def predict_proba_phishing(self, feature_df: pd.DataFrame) -> np.ndarray:
        """Return P(phishing) for each row in ``feature_df``."""
        probs, _ = self.predict_with_snapshot(feature_df)
        return probs


registry = ModelRegistry()
registry.load()
