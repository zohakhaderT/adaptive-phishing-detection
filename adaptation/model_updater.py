"""Model updater for drift-aware adaptation using Member 1's feature schema.

Supports updating an existing XGBClassifier (via booster continuation when
already fitted), sklearn Pipeline, or standard scikit-learn classifier without
mutating or corrupting the previous working model on failure.
"""

from copy import deepcopy
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

from .feature_adapter import resolve_feature_columns, samples_to_dataframe
from .verification import is_accepted_pseudo_label, is_sample_verified, validate_label


class InsufficientTrainingDataError(ValueError):
    """Raised when training data is valid but lacks enough samples or both classes."""


def _is_fitted(estimator: Any) -> bool:
    return hasattr(estimator, "classes_") or (
        hasattr(estimator, "steps")
        and bool(estimator.steps)
        and hasattr(estimator.steps[-1][1], "classes_")
    )


def _is_xgb_classifier(estimator: Any) -> bool:
    return (
        estimator is not None
        and estimator.__class__.__name__ == "XGBClassifier"
        and hasattr(estimator, "get_booster")
    )


class ModelUpdater:
    """Validates training inputs, updates models safely, and tracks versions."""

    def __init__(
        self,
        base_estimator: Optional[Any] = None,
        model_storage_dir: Optional[str] = None,
        baseline_version: str = "v0",
        extra_trees: int = 50,
        retrain_from_scratch: bool = False,
        pseudo_label_weight: float = 0.75,
    ):
        self.model_storage_dir = Path(model_storage_dir) if model_storage_dir else None
        if self.model_storage_dir is not None:
            self.model_storage_dir.mkdir(parents=True, exist_ok=True)

        self.current_version = baseline_version
        self.version_counter = self._parse_version_counter(baseline_version)
        self.extra_trees = int(extra_trees)
        self.retrain_from_scratch = bool(retrain_from_scratch)
        self.pseudo_label_weight = float(pseudo_label_weight)
        self.sample_counts: Dict[str, int] = {}

        if base_estimator is not None:
            self.model = base_estimator
        else:
            self.model = self._build_default_estimator()

        self.baseline_model = deepcopy(self.model)
        if self.model_storage_dir is not None:
            self._save_model_version(self.current_version, self.model)

    @staticmethod
    def _parse_version_counter(version: str) -> int:
        if isinstance(version, str) and version.startswith("v") and version[1:].isdigit():
            return int(version[1:])
        return 0

    @staticmethod
    def _build_default_estimator() -> Any:
        try:
            from xgboost import XGBClassifier

            return XGBClassifier(
                n_estimators=50,
                max_depth=4,
                learning_rate=0.1,
                eval_metric="logloss",
                random_state=42,
            )
        except ImportError:
            from sklearn.linear_model import LogisticRegression

            return LogisticRegression(random_state=42, max_iter=500)

    def _next_version_name(self, current_version: Optional[str] = None) -> str:
        if current_version and isinstance(current_version, str):
            if current_version.startswith("v") and current_version[1:].isdigit():
                next_num = max(self.version_counter + 1, int(current_version[1:]) + 1)
            else:
                next_num = self.version_counter + 1
        else:
            next_num = self.version_counter + 1

        # Never overwrite an existing artifact: a later pipeline rollback must
        # be able to remove only the artifact created by this transaction.
        while (
            self.model_storage_dir is not None
            and (self.model_storage_dir / f"model_v{next_num}.joblib").exists()
        ):
            next_num += 1
        return f"v{next_num}"

    def _stage_model_version(self, version_name: str, model_obj: Any) -> Tuple[str, str]:
        """Serialize a candidate model to a temporary file without committing it."""
        if self.model_storage_dir is None:
            return "", ""
        filename = self.model_storage_dir / f"model_{version_name}.joblib"
        temp_name = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=str(self.model_storage_dir),
                prefix=f".{filename.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temp_name = handle.name
            joblib.dump(model_obj, temp_name)
            return temp_name, str(filename)
        except Exception:
            if temp_name and os.path.exists(temp_name):
                os.unlink(temp_name)
            raise

    def _save_model_version(self, version_name: str, model_obj: Any) -> str:
        temp_name, target_path = self._stage_model_version(version_name, model_obj)
        if not target_path:
            return ""
        try:
            os.replace(temp_name, target_path)
            temp_name = ""
        finally:
            if temp_name and os.path.exists(temp_name):
                os.unlink(temp_name)
        return target_path

    def validate_training_data(
        self,
        new_samples: List[Dict[str, Any]],
        replay_samples: Optional[List[Dict[str, Any]]] = None,
        feature_columns: Optional[Sequence[str]] = None,
        allow_pseudo_labels: bool = True,
    ) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, Dict[str, int]]:
        """Validate incoming and replay samples and build aligned (X_df, y, weights)."""
        replay_list = list(replay_samples or [])
        combined = list(new_samples) + replay_list
        if not combined:
            raise InsufficientTrainingDataError("Training data cannot be empty.")

        cols = (
            list(feature_columns)
            if feature_columns is not None
            else resolve_feature_columns(self.model)
        )

        labels: List[int] = []
        weights: List[float] = []
        verified_count = 0
        pseudo_count = 0

        for idx, item in enumerate(combined):
            if not isinstance(item, dict):
                raise ValueError(f"Sample at index {idx} must be a dictionary.")

            verified = is_sample_verified(item)
            accepted_pseudo = allow_pseudo_labels and is_accepted_pseudo_label(item)
            if not verified and not accepted_pseudo:
                raise ValueError(
                    f"Refusing unverified/uncertain sample at index {idx} ({item.get('url')})."
                )

            label_val = validate_label(item.get("label"))
            labels.append(label_val)

            if verified:
                verified_count += 1
                weights.append(1.0)
            else:
                pseudo_count += 1
                conf = float(item.get("confidence") or 1.0)
                weights.append(max(0.1, min(1.0, self.pseudo_label_weight * conf)))

        y_arr = np.asarray(labels, dtype=np.int32)
        distinct = np.unique(y_arr)
        if len(distinct) < 2:
            raise InsufficientTrainingDataError(
                f"Model update requires both classes [0, 1], found only {distinct.tolist()}."
            )

        X_df = samples_to_dataframe(combined, cols)
        w_arr = np.asarray(weights, dtype=float)
        counts = {
            "new_samples_used": len(new_samples),
            "replay_samples_used": len(replay_list),
            "verified_used": verified_count,
            "pseudo_used": pseudo_count,
        }
        return X_df, y_arr, w_arr, counts

    def _fit_candidate(
        self,
        prev_model: Any,
        X_df: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray,
    ) -> Any:
        """Fit a cloned candidate model without mutating prev_model."""
        if _is_xgb_classifier(prev_model) and _is_fitted(prev_model) and not self.retrain_from_scratch:
            params = prev_model.get_params()
            params["n_estimators"] = self.extra_trees
            candidate = prev_model.__class__(**params)
            candidate.fit(
                X_df,
                y,
                sample_weight=sample_weight,
                xgb_model=prev_model.get_booster(),
            )
            return candidate

        candidate = deepcopy(prev_model)
        if hasattr(candidate, "steps") and candidate.steps:
            last_name, last_est = candidate.steps[-1]
            if _is_xgb_classifier(last_est) and _is_fitted(last_est) and not self.retrain_from_scratch:
                # Transform features through earlier pipeline steps and continue XGBoost booster
                X_trans = X_df
                for _, transformer in candidate.steps[:-1]:
                    X_trans = transformer.transform(X_trans)
                params = last_est.get_params()
                params["n_estimators"] = self.extra_trees
                new_xgb = last_est.__class__(**params)
                new_xgb.fit(
                    X_trans,
                    y,
                    sample_weight=sample_weight,
                    xgb_model=last_est.get_booster(),
                )
                candidate.steps[-1] = (last_name, new_xgb)
                return candidate

        try:
            candidate.fit(X_df, y, sample_weight=sample_weight)
        except TypeError:
            candidate.fit(X_df, y)
        return candidate

    @staticmethod
    def _verify_fitted_model(model_obj: Any, X_probe: pd.DataFrame) -> None:
        if not hasattr(model_obj, "predict_proba"):
            raise ValueError("Updated model does not expose predict_proba().")
        probs = np.asarray(model_obj.predict_proba(X_probe))
        if probs.ndim != 2 or probs.shape[0] != len(X_probe) or probs.shape[1] < 2:
            raise ValueError(f"Updated model returned unexpected predict_proba shape {probs.shape}.")
        if not np.all(np.isfinite(probs)):
            raise ValueError("Updated model produced non-finite probabilities.")

    def prepare_update(
        self,
        new_samples: List[Dict[str, Any]],
        replay_samples: Optional[List[Dict[str, Any]]] = None,
        current_model: Optional[Any] = None,
        feature_columns: Optional[Sequence[str]] = None,
        allow_pseudo_labels: bool = True,
        trainer: Optional[Callable[..., Any]] = None,
        current_version: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build, validate, and stage a candidate model without modifying active state."""
        prev_model = current_model if current_model is not None else self.model
        prev_version = current_version or self.current_version

        try:
            X_df, y, sample_weight, counts = self.validate_training_data(
                new_samples=new_samples,
                replay_samples=replay_samples,
                feature_columns=feature_columns,
                allow_pseudo_labels=allow_pseudo_labels,
            )
        except InsufficientTrainingDataError as err:
            return {
                "success": False,
                "status": "skipped",
                "model": prev_model,
                "previous_version": prev_version,
                "current_version": prev_version,
                "new_samples_used": 0,
                "replay_samples_used": 0,
                "samples_used": 0,
                "verified_used": 0,
                "pseudo_used": 0,
                "model_path": "",
                "reason": str(err),
                "error": None,
            }
        except Exception as err:
            return {
                "success": False,
                "status": "failed",
                "model": prev_model,
                "previous_version": prev_version,
                "current_version": prev_version,
                "new_samples_used": 0,
                "replay_samples_used": 0,
                "samples_used": 0,
                "verified_used": 0,
                "pseudo_used": 0,
                "model_path": "",
                "reason": f"Training-data validation failed ({err}).",
                "error": str(err),
            }

        new_version = self._next_version_name(prev_version)
        temp_path = ""
        try:
            fit_base = prev_model if prev_model is not None else self._build_default_estimator()

            if trainer is not None:
                combined = list(new_samples) + list(replay_samples or [])
                candidate = trainer(deepcopy(fit_base), combined)
            else:
                candidate = self._fit_candidate(fit_base, X_df, y, sample_weight)

            self._verify_fitted_model(candidate, X_df.iloc[:1])
            temp_path, target_path = self._stage_model_version(new_version, candidate)

            return {
                "success": True,
                "status": "staged",
                "candidate": candidate,
                "prev_model": prev_model,
                "previous_version": prev_version,
                "new_version": new_version,
                "temp_path": temp_path,
                "target_path": target_path,
                "counts": counts,
                "total_samples": len(X_df),
                "reason": "Candidate model staged.",
                "error": None,
            }
        except Exception as err:
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)
            return {
                "success": False,
                "status": "failed",
                "model": prev_model,
                "previous_version": prev_version,
                "current_version": prev_version,
                "new_samples_used": 0,
                "replay_samples_used": 0,
                "samples_used": 0,
                "verified_used": 0,
                "pseudo_used": 0,
                "model_path": "",
                "reason": f"Model update failed safely; previous model preserved ({err}).",
                "error": str(err),
            }

    def commit_staged_update(self, staged: Dict[str, Any]) -> Dict[str, Any]:
        """Atomically move staged model artifact into place and commit updater state."""
        temp_path = staged.get("temp_path") or ""
        target_path = staged.get("target_path") or ""
        if temp_path and target_path:
            os.replace(temp_path, target_path)
            staged["temp_path"] = ""

        candidate = staged["candidate"]
        new_version = staged["new_version"]
        counts = staged["counts"]

        self.model = candidate
        self.current_version = new_version
        self.version_counter = self._parse_version_counter(new_version)
        self.sample_counts[new_version] = int(staged["total_samples"])

        return {
            "success": True,
            "status": "performed",
            "model": candidate,
            "previous_version": staged["previous_version"],
            "current_version": new_version,
            "new_samples_used": counts["new_samples_used"],
            "replay_samples_used": counts["replay_samples_used"],
            "samples_used": counts["new_samples_used"] + counts["replay_samples_used"],
            "verified_used": counts["verified_used"],
            "pseudo_used": counts["pseudo_used"],
            "model_path": target_path,
            "reason": "Model updated successfully.",
            "error": None,
        }

    @staticmethod
    def abort_staged_update(staged: Optional[Dict[str, Any]]) -> None:
        """Remove any temporary model artifact left by an aborted staged update."""
        if not isinstance(staged, dict):
            return
        temp_path = staged.get("temp_path")
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)
        staged["temp_path"] = ""

    def update(
        self,
        new_samples: List[Dict[str, Any]],
        replay_samples: Optional[List[Dict[str, Any]]] = None,
        current_model: Optional[Any] = None,
        feature_columns: Optional[Sequence[str]] = None,
        allow_pseudo_labels: bool = True,
        trainer: Optional[Callable[..., Any]] = None,
        current_version: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Prepare and commit a model update without mutating the prior model on failure."""
        staged = self.prepare_update(
            new_samples=new_samples,
            replay_samples=replay_samples,
            current_model=current_model,
            feature_columns=feature_columns,
            allow_pseudo_labels=allow_pseudo_labels,
            trainer=trainer,
            current_version=current_version,
        )
        if not staged["success"]:
            return staged

        prev_model = staged["prev_model"]
        prev_version = staged["previous_version"]
        try:
            return self.commit_staged_update(staged)
        except Exception as err:
            self.abort_staged_update(staged)
            return {
                "success": False,
                "status": "failed",
                "model": prev_model,
                "previous_version": prev_version,
                "current_version": prev_version,
                "new_samples_used": 0,
                "replay_samples_used": 0,
                "samples_used": 0,
                "verified_used": 0,
                "pseudo_used": 0,
                "model_path": "",
                "reason": f"Model update failed safely; previous model preserved ({err}).",
                "error": str(err),
            }

    def predict_proba(self, samples: List[Dict[str, Any]]) -> np.ndarray:
        """Generate class probabilities using Member 1's shared feature ordering."""
        cols = resolve_feature_columns(self.model)
        X_df = samples_to_dataframe(samples, cols)
        return self.model.predict_proba(X_df)
