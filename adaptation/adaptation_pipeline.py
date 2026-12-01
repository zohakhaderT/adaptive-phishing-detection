"""End-to-end drift-triggered adaptation pipeline and public entry point.

Exposes the team-agreed interface:
    run_adaptation(drift_event, window_data, pipeline=None, predict_proba=None)

Supports:
- Label-free streaming windows (`labels=None`) via confidence-filtered pseudo-labeling
  using Member 1's shared URL feature extractor (`features.feature_extractor`).
- Explicit ground-truth label windows (0 = Legitimate, 1 = Phishing) when provided.
- Bounded experience replay with duplicate handling, class diversity support, and
  evaluation-leakage prevention.
- Safe skipping when drift is absent or accepted samples/classes are insufficient.
- Safe failure handling that preserves the prior working model/pipeline.
"""

import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import AdaptationConfig, DEFAULT_CONFIG
from .feature_adapter import extract_sample_features, resolve_feature_columns
from .model_updater import ModelUpdater
from .replay_buffer import ReplayBuffer
from .sample_selector import deduplicate_valid_samples, select_confident_pseudo_labels
from .verification import separate_verified_samples, validate_label


def _is_missing_label(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    return False


class AdaptationPipeline:
    """Coordinates drift-aware adaptation, replay memory, and model versioning."""

    def __init__(
        self,
        config: Optional[AdaptationConfig] = None,
        model_updater: Optional[ModelUpdater] = None,
        replay_buffer: Optional[ReplayBuffer] = None,
        trainer: Optional[Callable[..., Any]] = None,
    ):
        self.config = config or AdaptationConfig()
        self.model_updater = model_updater or ModelUpdater(
            model_storage_dir=self.config.model_storage_dir,
            extra_trees=self.config.extra_trees,
            retrain_from_scratch=self.config.retrain_from_scratch,
        )
        self.replay_buffer = replay_buffer or ReplayBuffer(
            capacity=self.config.replay_buffer_capacity,
            storage_path=self.config.replay_buffer_path,
            allow_pseudo_labels=self.config.allow_pseudo_labels_in_replay,
        )
        self.trainer = trainer
        self.unverified_review_queue: List[Dict[str, Any]] = []

    def _build_result(
        self,
        *,
        status: str,
        model: Any,
        model_version: str,
        previous_version: Optional[str],
        samples_used: int,
        new_samples_used: int,
        replay_samples_used: int,
        start_time: float,
        window_id: Any,
        drift_detected: bool,
        accepted_pseudo_labels: int = 0,
        accepted_verified_labels: int = 0,
        rejected_uncertain_samples: int = 0,
        selected_samples: int = 0,
        reason: str = "",
        error: Optional[str] = None,
    ) -> Dict[str, Any]:
        elapsed = round(time.perf_counter() - start_time, 6)
        updated = status == "performed"
        return {
            "status": status,
            "updated": updated,
            "model": model,
            "pipeline": model,
            "model_version": model_version,
            "previous_version": previous_version,
            "samples_used": samples_used,
            "new_samples_used": new_samples_used,
            "replay_samples_used": replay_samples_used,
            "adaptation_time": elapsed,
            "adaptation_seconds": elapsed,
            "window_id": window_id,
            "drift_detected": drift_detected,
            "accepted_pseudo_labels": accepted_pseudo_labels,
            "accepted_verified_labels": accepted_verified_labels,
            "rejected_uncertain_samples": rejected_uncertain_samples,
            "selected_samples": selected_samples,
            "replay_sample_count": len(self.replay_buffer),
            "reason": reason,
            "error": error,
        }

    @staticmethod
    def _parse_drift_flag(drift_event: Any) -> bool:
        if isinstance(drift_event, bool):
            return drift_event
        if isinstance(drift_event, dict):
            return bool(
                drift_event.get("drift_detected", drift_event.get("drift", False))
            )
        return False

    @staticmethod
    def _extract_feature_rows(features: Any) -> List[Any]:
        if hasattr(features, "to_numpy"):
            return features.to_numpy(dtype=float).tolist()
        if isinstance(features, np.ndarray):
            return features.tolist()
        if isinstance(features, list):
            return features
        raise ValueError(f"Unsupported features container in window_data: {type(features).__name__}")

    def _prepare_incoming_records(
        self,
        window_data: Dict[str, Any],
        feature_columns: Sequence[str],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Build normalized labeled vs unlabeled incoming records from window_data."""
        if "labeled_samples" in window_data and window_data.get("urls") is None and window_data.get("features") is None:
            labeled = list(window_data.get("labeled_samples") or [])
            verified, unverified = separate_verified_samples(labeled)
            for rec in verified:
                if "features" not in rec or rec["features"] is None:
                    rec["features"] = extract_sample_features(rec, feature_columns)
                    rec["feature_columns"] = list(feature_columns)
            return verified, unverified

        urls = window_data.get("urls")
        features = window_data.get("features")
        labels = window_data.get("labels")
        window_id = window_data.get("window_id")

        if urls is not None and not isinstance(urls, (list, tuple)):
            raise ValueError("window_data['urls'] must be a list or tuple when provided.")

        feat_rows = self._extract_feature_rows(features) if features is not None else None
        if urls is not None and feat_rows is not None and len(urls) != len(feat_rows):
            raise ValueError("Number of URLs must match number of feature rows.")

        n_rows = len(urls) if urls is not None else (len(feat_rows) if feat_rows is not None else 0)
        if n_rows == 0:
            return [], []

        if labels is not None:
            label_seq = list(labels)
            if len(label_seq) != n_rows:
                raise ValueError("Number of labels must match number of incoming samples.")
        else:
            label_seq = [None] * n_rows

        verified_records: List[Dict[str, Any]] = []
        unlabeled_records: List[Dict[str, Any]] = []

        for idx in range(n_rows):
            rec: Dict[str, Any] = {"window_id": window_id}
            if urls is not None:
                rec["url"] = urls[idx]
            if feat_rows is not None:
                rec["features"] = feat_rows[idx]
                rec["feature_columns"] = list(feature_columns)

            raw_label = label_seq[idx]
            if _is_missing_label(raw_label):
                unlabeled_records.append(rec)
            else:
                rec["label"] = validate_label(raw_label)
                rec["verified"] = True
                rec["is_pseudo_label"] = False
                rec["label_source"] = "verified"
                rec["sample_type"] = "incoming_verified"
                verified_records.append(rec)

        return verified_records, unlabeled_records

    def run_adaptation(
        self,
        drift_event: Any,
        window_data: Dict[str, Any],
        pipeline: Optional[Any] = None,
        predict_proba: Optional[Callable[..., Any]] = None,
    ) -> Dict[str, Any]:
        """Run drift-triggered adaptation using the agreed team contract."""
        start_time = time.perf_counter()
        active_model = pipeline if pipeline is not None else self.model_updater.model
        current_version = getattr(
            active_model, "model_version", self.model_updater.current_version
        )
        window_id = window_data.get("window_id") if isinstance(window_data, dict) else None
        drift_detected = self._parse_drift_flag(drift_event)

        if not drift_detected:
            return self._build_result(
                status="skipped",
                model=active_model,
                model_version=current_version,
                previous_version=current_version,
                samples_used=0,
                new_samples_used=0,
                replay_samples_used=0,
                start_time=start_time,
                window_id=window_id,
                drift_detected=False,
                reason="No concept drift detected.",
            )

        if not isinstance(window_data, dict):
            return self._build_result(
                status="failed",
                model=active_model,
                model_version=current_version,
                previous_version=current_version,
                samples_used=0,
                new_samples_used=0,
                replay_samples_used=0,
                start_time=start_time,
                window_id=None,
                drift_detected=True,
                reason="window_data must be a dictionary.",
                error="Invalid window_data type.",
            )

        try:
            feature_columns = resolve_feature_columns(active_model)
            verified_new, unlabeled_raw = self._prepare_incoming_records(
                window_data, feature_columns
            )
            verified_new = deduplicate_valid_samples(verified_new)
            for item in verified_new:
                if "features" not in item or item["features"] is None:
                    item["features"] = extract_sample_features(item, feature_columns)
                    item["feature_columns"] = list(feature_columns)

            accepted_pseudo: List[Dict[str, Any]] = []
            rejected_uncertain: List[Dict[str, Any]] = []

            if unlabeled_raw:
                has_predictor = predict_proba is not None or (
                    active_model is not None and hasattr(active_model, "predict_proba")
                )
                if not has_predictor:
                    if not verified_new:
                        return self._build_result(
                            status="skipped",
                            model=active_model,
                            model_version=current_version,
                            previous_version=current_version,
                            samples_used=0,
                            new_samples_used=0,
                            replay_samples_used=0,
                            start_time=start_time,
                            window_id=window_id,
                            drift_detected=True,
                            reason=(
                                "Label-free window received without a predictor "
                                "(pipeline.predict_proba or predict_proba)."
                            ),
                        )
                else:
                    accepted_pseudo, rejected_uncertain = select_confident_pseudo_labels(
                        unlabeled_raw,
                        pipeline=active_model,
                        predict_proba=predict_proba,
                        confidence_threshold=self.config.confidence_threshold,
                        feature_columns=feature_columns,
                    )
                    self.unverified_review_queue.extend(rejected_uncertain)

            accepted_new = verified_new + accepted_pseudo
            selected_count = len(accepted_new) + len(rejected_uncertain)

            if len(accepted_new) < self.config.min_new_samples_for_update:
                return self._build_result(
                    status="skipped",
                    model=active_model,
                    model_version=current_version,
                    previous_version=current_version,
                    samples_used=0,
                    new_samples_used=0,
                    replay_samples_used=0,
                    start_time=start_time,
                    window_id=window_id,
                    drift_detected=True,
                    accepted_pseudo_labels=len(accepted_pseudo),
                    accepted_verified_labels=len(verified_new),
                    rejected_uncertain_samples=len(rejected_uncertain),
                    selected_samples=selected_count,
                    reason=(
                        f"Insufficient accepted samples ({len(accepted_new)}) "
                        f"above confidence threshold {self.config.confidence_threshold:.2f}."
                    ),
                )

            # Retrieve historical replay samples BEFORE adding current-window samples
            # to keep incoming and replay pools strictly separate.
            incoming_urls = {
                s["url"] for s in accepted_new if isinstance(s.get("url"), str)
            }
            replay_samples = self.replay_buffer.get_samples(
                limit=self.config.replay_sample_limit,
                exclude_urls=incoming_urls,
                feature_columns=feature_columns,
            )

            total_candidates = len(accepted_new) + len(replay_samples)
            if total_candidates < self.config.min_samples_for_update:
                # Retain verified ground-truth samples in replay for future windows
                if verified_new:
                    self.replay_buffer.add_samples(verified_new)
                return self._build_result(
                    status="skipped",
                    model=active_model,
                    model_version=current_version,
                    previous_version=current_version,
                    samples_used=0,
                    new_samples_used=0,
                    replay_samples_used=0,
                    start_time=start_time,
                    window_id=window_id,
                    drift_detected=True,
                    accepted_pseudo_labels=len(accepted_pseudo),
                    accepted_verified_labels=len(verified_new),
                    rejected_uncertain_samples=len(rejected_uncertain),
                    selected_samples=selected_count,
                    reason=(
                        f"Insufficient combined samples ({total_candidates}) for update; "
                        f"minimum required is {self.config.min_samples_for_update}."
                    ),
                )

            update_res = self.model_updater.update(
                new_samples=accepted_new,
                replay_samples=replay_samples,
                current_model=active_model,
                feature_columns=feature_columns,
                allow_pseudo_labels=True,
                trainer=self.trainer,
                current_version=current_version,
            )

            if update_res["success"]:
                updated_model = update_res["model"]
                try:
                    setattr(updated_model, "model_version", update_res["current_version"])
                except Exception:
                    pass

                # Admit accepted incoming samples into replay AFTER training on prior replay
                self.replay_buffer.add_samples(accepted_new)
                if self.replay_buffer.storage_path:
                    self.replay_buffer.save()

                return self._build_result(
                    status="performed",
                    model=updated_model,
                    model_version=update_res["current_version"],
                    previous_version=update_res["previous_version"],
                    samples_used=update_res["samples_used"],
                    new_samples_used=update_res["new_samples_used"],
                    replay_samples_used=update_res["replay_samples_used"],
                    start_time=start_time,
                    window_id=window_id,
                    drift_detected=True,
                    accepted_pseudo_labels=len(accepted_pseudo),
                    accepted_verified_labels=len(verified_new),
                    rejected_uncertain_samples=len(rejected_uncertain),
                    selected_samples=selected_count,
                    reason=update_res["reason"],
                )

            # Update either skipped (e.g. single class) or failed safely
            if verified_new and update_res["status"] == "skipped":
                self.replay_buffer.add_samples(verified_new)

            return self._build_result(
                status=update_res["status"],
                model=active_model,
                model_version=current_version,
                previous_version=current_version,
                samples_used=0,
                new_samples_used=0,
                replay_samples_used=0,
                start_time=start_time,
                window_id=window_id,
                drift_detected=True,
                accepted_pseudo_labels=len(accepted_pseudo),
                accepted_verified_labels=len(verified_new),
                rejected_uncertain_samples=len(rejected_uncertain),
                selected_samples=selected_count,
                reason=update_res["reason"],
                error=update_res["error"],
            )
        except Exception as exc:
            return self._build_result(
                status="failed",
                model=active_model,
                model_version=current_version,
                previous_version=current_version,
                samples_used=0,
                new_samples_used=0,
                replay_samples_used=0,
                start_time=start_time,
                window_id=window_id,
                drift_detected=True,
                reason=f"Adaptation failed safely; previous model preserved ({exc}).",
                error=str(exc),
            )

    def run(
        self,
        samples: List[Dict[str, Any]],
        drift_detected: bool = False,
        window_id: Optional[str] = None,
        pipeline: Optional[Any] = None,
        predict_proba: Optional[Callable[..., Any]] = None,
    ) -> Dict[str, Any]:
        """Convenience wrapper accepting a list of sample dicts."""
        urls = [s.get("url") for s in samples] if samples else []
        labels = [s.get("label") if s.get("verified") is True else None for s in samples]
        if all(lbl is None for lbl in labels):
            labels_arg: Optional[List[Any]] = None
        else:
            labels_arg = labels
        features_arg = (
            [s["features"] for s in samples]
            if samples and all("features" in s and s["features"] is not None for s in samples)
            else None
        )
        return self.run_adaptation(
            drift_event={"drift_detected": drift_detected, "window_id": window_id},
            window_data={
                "window_id": window_id,
                "urls": urls,
                "labels": labels_arg,
                "features": features_arg,
            },
            pipeline=pipeline,
            predict_proba=predict_proba,
        )


_default_pipeline = AdaptationPipeline()


def get_default_pipeline() -> AdaptationPipeline:
    """Return the module-level stateful AdaptationPipeline instance."""
    return _default_pipeline


def reset_default_pipeline(config: Optional[AdaptationConfig] = None) -> AdaptationPipeline:
    """Reset the module-level AdaptationPipeline state (useful for tests/new runs)."""
    global _default_pipeline
    _default_pipeline = AdaptationPipeline(config=config)
    return _default_pipeline


def run_adaptation(
    drift_event: Any,
    window_data: Dict[str, Any],
    pipeline: Optional[Any] = None,
    predict_proba: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Public team entry point for drift-triggered adaptation.

    Args:
        drift_event: Dict containing `drift_detected` or `drift` (or bool).
        window_data: Dict with `window_id`, `urls`, and `labels` (typically None).
        pipeline: Current trained model or scikit-learn Pipeline.
        predict_proba: Optional callable returning class probabilities.

    Returns:
        Dict with consistent keys including `status` ('performed'|'skipped'|'failed'),
        `model`, `pipeline`, `model_version`, `samples_used`, `adaptation_time`, etc.
    """
    return _default_pipeline.run_adaptation(
        drift_event=drift_event,
        window_data=window_data,
        pipeline=pipeline,
        predict_proba=predict_proba,
    )
