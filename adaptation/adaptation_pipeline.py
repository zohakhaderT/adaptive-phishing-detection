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
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import AdaptationConfig, load_config_from_yaml
from .feature_adapter import (
    extract_sample_features,
    resolve_feature_columns,
    samples_to_dataframe,
)
from .model_updater import ModelUpdater
from .replay_buffer import ReplayBuffer
from .validation import evaluate_candidate, load_validation_data
from .sample_selector import (
    compute_class_probabilities,
    deduplicate_valid_samples,
    select_confident_pseudo_labels,
)
from .verification import LABEL_PHISHING, separate_verified_samples, validate_label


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
        self.config = config if config is not None else load_config_from_yaml()
        if self.config.label_mode == "pseudo" and float(self.config.confidence_threshold) < 0.85:
            raise ValueError(
                f"Pseudo-label confidence_threshold must be >= 0.85, got {self.config.confidence_threshold}"
            )
        self.model_updater = model_updater or ModelUpdater(
            model_storage_dir=self.config.model_storage_dir,
            extra_trees=self.config.extra_trees,
            retrain_from_scratch=self.config.retrain_from_scratch,
        )
        self.replay_buffer = (
    replay_buffer
    if replay_buffer is not None
    else ReplayBuffer(
        capacity=self.config.replay_buffer_capacity,
        storage_path=self.config.replay_buffer_path,
        allow_pseudo_labels=self.config.allow_pseudo_labels_in_replay,
    )
)
        self.trainer = trainer
        self.validation_data = None
        # Defer loading until the first call, when the active model's feature schema is known.
        if self.replay_buffer.storage_path:
            # Restore bounded experience across process restarts; malformed persisted
            # state is surfaced instead of silently starting with an empty buffer.
            self.replay_buffer.load()
        self.unverified_review_queue: List[Dict[str, Any]] = []

    def _commit_replay_samples(self, samples: List[Dict[str, Any]]) -> int:
        """Add and persist replay samples as one rollback-capable operation."""
        snapshot = self.replay_buffer.snapshot_state()
        try:
            added = self.replay_buffer.add_samples(samples)
            if self.replay_buffer.storage_path:
                self.replay_buffer.save()
            return added
        except Exception:
            self.replay_buffer.restore_state(snapshot)
            raise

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
        unlabeled_ignored: int = 0,
        selected_samples: int = 0,
        label_mode: Optional[str] = None,
        evaluation_accuracy: Optional[float] = None,
        validation_result: Optional[Dict[str, Any]] = None,
        pseudo_label_metrics: Optional[Dict[str, Any]] = None,
        rejected_pseudo_labels: int = 0,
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
            "label_mode": label_mode or self.config.label_mode,
            "evaluation_accuracy": evaluation_accuracy,
            "validation_result": validation_result,
            "accepted_pseudo_labels": accepted_pseudo_labels,
            "accepted_verified_labels": accepted_verified_labels,
            "rejected_uncertain_samples": rejected_uncertain_samples,
            "rejected_pseudo_labels": rejected_pseudo_labels,
            "pseudo_label_metrics": pseudo_label_metrics,
            "unlabeled_ignored": unlabeled_ignored,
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
    def _extract_feature_rows(
        features: Any,
        feature_columns: Sequence[str],
        declared_columns: Optional[Sequence[str]] = None,
    ) -> List[Any]:
        expected = list(feature_columns)
        if hasattr(features, "columns") and hasattr(features, "reindex"):
            actual = list(features.columns)
            if len(actual) != len(set(actual)):
                raise ValueError(f"Feature DataFrame contains duplicate columns: {actual}")
            missing = [col for col in expected if col not in actual]
            if missing:
                raise ValueError(
                    f"Feature DataFrame is missing required columns {missing}; expected {expected}."
                )
            extra = [col for col in actual if col not in expected]
            if extra:
                warnings.warn(
                    f"Ignoring unexpected extra feature columns: {extra}",
                    UserWarning,
                    stacklevel=2,
                )
            return features.reindex(columns=expected).to_numpy(dtype=float).tolist()
        if isinstance(features, np.ndarray) or isinstance(features, list):
            rows = features.tolist() if isinstance(features, np.ndarray) else features
            if declared_columns is not None:
                actual = list(declared_columns)
                if len(actual) != len(set(actual)):
                    raise ValueError(f"Declared feature_columns contains duplicates: {actual}")
                missing = [col for col in expected if col not in actual]
                if missing:
                    raise ValueError(
                        f"Declared feature_columns missing required columns {missing}; expected {expected}."
                    )
                extra = [col for col in actual if col not in expected]
                if extra:
                    warnings.warn(
                        f"Ignoring unexpected extra declared feature columns: {extra}",
                        UserWarning,
                        stacklevel=2,
                    )
                if actual != expected:
                    indices = [actual.index(col) for col in expected]
                    rows = [
                        [row[i] for i in indices] if not isinstance(row, dict) else row
                        for row in rows
                    ]
            return rows
        raise ValueError(
            f"Unsupported features container in window_data: {type(features).__name__}"
        )

    @staticmethod
    def _validate_window_payload(window_data: Dict[str, Any]) -> Dict[str, Any]:
        """Require canonical payload keys (window_id, features, urls, labels)."""
        if "data" in window_data:
            raise ValueError(
                "Unsupported window_data key 'data': pass canonical payload keys "
                "('window_id', 'features', 'urls', 'labels') instead."
            )
        if ReplayBuffer._is_eval_sample(window_data):
            raise ValueError(
                "Refusing evaluation/test window in adaptation to prevent leakage."
            )
        return window_data

    def _prepare_incoming_records(
        self,
        window_data: Dict[str, Any],
        feature_columns: Sequence[str],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Build normalized labeled vs unlabeled incoming records from window_data."""
        if "labeled_samples" in window_data and window_data.get("urls") is None and window_data.get("features") is None:
            labeled = list(window_data.get("labeled_samples") or [])
            for rec in labeled:
                if isinstance(rec, dict) and ReplayBuffer._is_eval_sample(rec):
                    raise ValueError(
                        f"Refusing evaluation/test sample in adaptation to prevent leakage: {rec.get('url')}"
                    )
            verified, unverified = separate_verified_samples(labeled)
            normalized_unlabeled: List[Dict[str, Any]] = []
            for rec in verified:
                rec.setdefault("window_id", window_data.get("window_id"))
                if "features" not in rec or rec["features"] is None:
                    rec["features"] = extract_sample_features(rec, feature_columns)
                else:
                    rec["features"] = extract_sample_features(rec, feature_columns)
                rec["feature_columns"] = list(feature_columns)
            for rec in unverified:
                rec.setdefault("window_id", window_data.get("window_id"))
                if rec.get("url") or rec.get("features") is not None:
                    rec["features"] = extract_sample_features(rec, feature_columns)
                    rec["feature_columns"] = list(feature_columns)
                    normalized_unlabeled.append(rec)
            return verified, normalized_unlabeled

        urls = window_data.get("urls")
        features = window_data.get("features")
        labels = window_data.get("labels")
        window_id = window_data.get("window_id")

        if urls is not None and not isinstance(urls, (list, tuple)):
            raise ValueError("window_data['urls'] must be a list or tuple when provided.")

        feat_rows = (
            self._extract_feature_rows(
                features,
                feature_columns,
                declared_columns=window_data.get("feature_columns"),
            )
            if features is not None else None
        )
        if urls is not None and feat_rows is not None and len(urls) != len(feat_rows):
            raise ValueError("Number of URLs must match number of feature rows.")

        n_rows = len(urls) if urls is not None else (len(feat_rows) if feat_rows is not None else 0)
        if n_rows == 0:
            raise ValueError(
                "window_data must contain at least one URL, feature row, or sample record."
            )

        if labels is not None:
            label_seq = list(labels)
            if len(label_seq) != n_rows:
                raise ValueError("Number of labels must match number of incoming samples.")
        else:
            label_seq = [None] * n_rows

        splits_seq = window_data.get("splits")
        if splits_seq is not None:
            splits_list = list(splits_seq)
            if len(splits_list) != n_rows:
                raise ValueError("Number of splits must match number of incoming samples.")
        else:
            splits_list = [None] * n_rows

        is_eval_seq = window_data.get("is_eval")
        if isinstance(is_eval_seq, (list, tuple)):
            eval_list = list(is_eval_seq)
            if len(eval_list) != n_rows:
                raise ValueError("Number of is_eval flags must match number of incoming samples.")
        else:
            eval_list = [False] * n_rows

        # Provenance metadata may be supplied once for the whole window or per row.
        label_source_value = window_data.get("label_source")
        if isinstance(label_source_value, (list, tuple)):
            label_source_list = list(label_source_value)
            if len(label_source_list) != n_rows:
                raise ValueError("Number of label_source values must match number of incoming samples.")
        else:
            label_source_list = [label_source_value] * n_rows

        verification_method_value = window_data.get("verification_method")
        if isinstance(verification_method_value, (list, tuple)):
            verification_method_list = list(verification_method_value)
            if len(verification_method_list) != n_rows:
                raise ValueError("Number of verification_method values must match number of incoming samples.")
        else:
            verification_method_list = [verification_method_value] * n_rows

        verified_records: List[Dict[str, Any]] = []
        unlabeled_records: List[Dict[str, Any]] = []

        for idx in range(n_rows):
            rec: Dict[str, Any] = {"window_id": window_id}
            if urls is not None:
                rec["url"] = urls[idx]
            if feat_rows is not None:
                rec["features"] = feat_rows[idx]
                rec["feature_columns"] = list(feature_columns)
            if splits_list[idx] is not None:
                rec["split"] = splits_list[idx]
            if eval_list[idx]:
                rec["is_eval"] = True
            if ReplayBuffer._is_eval_sample(rec):
                raise ValueError(
                    f"Refusing evaluation/test sample in adaptation to prevent leakage: {rec.get('url')}"
                )

            raw_label = label_seq[idx]
            if _is_missing_label(raw_label):
                unlabeled_records.append(rec)
            else:
                rec["label"] = validate_label(raw_label)
                rec["verified"] = True
                rec["is_pseudo_label"] = False
                rec["label_source"] = label_source_list[idx] or "unspecified"
                if verification_method_list[idx] is not None:
                    rec["verification_method"] = verification_method_list[idx]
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
            if self.config.validation_enabled and self.validation_data is None:
                self.validation_data = load_validation_data(
                    self.config.validation_data_path, feature_columns
                )
            normalized_window = self._validate_window_payload(window_data)
            verified_new, unlabeled_raw = self._prepare_incoming_records(
                normalized_window, feature_columns
            )
            verified_new = deduplicate_valid_samples(verified_new)
            for item in verified_new:
                if "features" not in item or item["features"] is None:
                    item["features"] = extract_sample_features(item, feature_columns)
                    item["feature_columns"] = list(feature_columns)

            eval_acc: Optional[float] = None
            has_predictor = predict_proba is not None or (
                active_model is not None and hasattr(active_model, "predict_proba")
            )
            if verified_new and has_predictor:
                p_legit, p_phish = compute_class_probabilities(
                    verified_new,
                    pipeline=active_model,
                    predict_proba=predict_proba,
                    feature_columns=feature_columns,
                )
                preds = [1 if float(p1) >= float(p0) else 0 for p0, p1 in zip(p_legit, p_phish)]
                truths = [int(s["label"]) for s in verified_new]
                eval_acc = float(sum(p == y for p, y in zip(preds, truths)) / len(truths))

            if self.config.label_mode == "verified":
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
                    label_mode="verified",
                    evaluation_accuracy=eval_acc,
                    accepted_verified_labels=len(verified_new),
                    selected_samples=len(verified_new) + len(unlabeled_raw),
                    reason=(
                        "label_mode='verified' uses ground-truth labels for evaluation only; "
                        "model training is disabled."
                    ),
                )

            accepted_pseudo: List[Dict[str, Any]] = []
            rejected_uncertain: List[Dict[str, Any]] = []
            unlabeled_ignored = 0
            pseudo_label_metrics: Optional[Dict[str, Any]] = None
            rejected_pseudo_count = 0

            if self.config.label_mode == "analyst_verified":
                unlabeled_ignored = len(unlabeled_raw)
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
                        label_mode="analyst_verified",
                        evaluation_accuracy=eval_acc,
                        accepted_verified_labels=0,
                        accepted_pseudo_labels=0,
                        rejected_uncertain_samples=0,
                        unlabeled_ignored=unlabeled_ignored,
                        selected_samples=unlabeled_ignored,
                        reason=(
                            "label_mode='analyst_verified' received no verified labels "
                            "in window; skipping update."
                        ),
                    )
                accepted_new = verified_new
                accepted_verified_count = len(verified_new)
                accepted_pseudo_count = 0
                selected_count = len(verified_new) + unlabeled_ignored
            else:
                if verified_new:
                    raise ValueError(
                        "label_mode='pseudo' rejects supplied ground-truth labels; pass labels=None."
                    )

                if unlabeled_raw:
                    if not has_predictor:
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
                            label_mode="pseudo",
                            reason=(
                                "Label-free window received without a predictor "
                                "(pipeline.predict_proba or predict_proba)."
                            ),
                        )
                    accepted_pseudo, rejected_uncertain = select_confident_pseudo_labels(
                        unlabeled_raw,
                        pipeline=active_model,
                        predict_proba=predict_proba,
                        confidence_threshold=self.config.confidence_threshold,
                        feature_columns=feature_columns,
                    )
                    self.unverified_review_queue.extend(rejected_uncertain)
                    self.unverified_review_queue = self.unverified_review_queue[
                        -self.config.max_review_queue_size:
                    ]


                accepted_new = accepted_pseudo
                accepted_verified_count = 0
                accepted_pseudo_count = len(accepted_pseudo)
                selected_count = len(accepted_new) + len(rejected_uncertain)

            effective_label_mode = self.config.label_mode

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
                    label_mode=effective_label_mode,
                    evaluation_accuracy=eval_acc,
                    accepted_pseudo_labels=accepted_pseudo_count,
                    accepted_verified_labels=accepted_verified_count,
                    rejected_uncertain_samples=len(rejected_uncertain),
                    rejected_pseudo_labels=rejected_pseudo_count,
                    pseudo_label_metrics=pseudo_label_metrics,
                    unlabeled_ignored=unlabeled_ignored,
                    selected_samples=selected_count,
                    reason=(
                        f"Insufficient accepted samples ({len(accepted_new)}) "
                        f"above confidence threshold {self.config.confidence_threshold:.2f}."
                    ),
                )

            # Retrieve historical replay samples BEFORE staging current-window samples
            # to keep incoming and replay pools strictly separate.
            incoming_urls = {
                s["url"] for s in accepted_new if isinstance(s.get("url"), str)
            }
            replay_samples = self.replay_buffer.get_samples(
                limit=self.config.replay_sample_limit,
                exclude_urls=incoming_urls,
                feature_columns=feature_columns,
                verified_only=(self.config.label_mode == "analyst_verified"),
                require_both_classes=(self.config.label_mode == "analyst_verified"),
            )

            # Apply class-balance guard to incoming pseudo-labels + replay samples.
            if self.config.label_mode == "pseudo":
                incoming_counts = {
                    0: sum(int(item["label"]) == 0 for item in accepted_pseudo),
                    1: sum(int(item["label"]) == 1 for item in accepted_pseudo),
                }

                replay_counts = {
                    0: sum(int(item["label"]) == 0 for item in replay_samples),
                    1: sum(int(item["label"]) == 1 for item in replay_samples),
                }

                combined_counts = {
                    cls: incoming_counts[cls] + replay_counts[cls]
                    for cls in (0, 1)
                }

                minority = min(combined_counts.values())
                majority = max(combined_counts.values())

                imbalance_ratio = (
                    float(majority) / float(minority)
                    if minority > 0 else None
                )

                guard_passed = (
                    bool(accepted_pseudo)
                    and minority > 0
                    and imbalance_ratio <= self.config.pseudo_label_max_class_imbalance_ratio
                )

                pseudo_label_metrics = {
                    "confidence_accepted_count": len(accepted_pseudo),
                    "confidence_rejected_count": len(rejected_uncertain),
                    "accepted_for_training_count": len(accepted_pseudo) if guard_passed else 0,
                    "rejected_count": (
                        len(rejected_uncertain)
                        + (len(accepted_pseudo) if not guard_passed else 0)
                    ),
                    "incoming_class_counts": {
                        str(k): int(v) for k, v in incoming_counts.items()
                    },
                    "replay_class_counts": {
                        str(k): int(v) for k, v in replay_counts.items()
                    },
                    "class_counts": {
                        str(k): int(v) for k, v in combined_counts.items()
                    },
                    "imbalance_ratio": imbalance_ratio,
                    "max_imbalance_ratio": float(
                        self.config.pseudo_label_max_class_imbalance_ratio
                    ),
                    "balance_guard_passed": guard_passed,
                }

                if not guard_passed:
                    rejected_pseudo_count = len(accepted_pseudo)

                    for item in accepted_pseudo:
                        review_item = dict(item)
                        review_item.update({
                            "label": None,
                            "pseudo_label": None,
                            "verified": False,
                            "is_pseudo_label": False,
                            "label_source": "balance_guard_rejected",
                            "sample_type": "rejected_class_imbalance",
                        })
                        self.unverified_review_queue.append(review_item)

                    self.unverified_review_queue = self.unverified_review_queue[
                        -self.config.max_review_queue_size:
                    ]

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
                        label_mode="pseudo",
                        accepted_pseudo_labels=accepted_pseudo_count,
                        accepted_verified_labels=0,
                        rejected_uncertain_samples=len(rejected_uncertain),
                        rejected_pseudo_labels=rejected_pseudo_count,
                        selected_samples=selected_count,
                        pseudo_label_metrics=pseudo_label_metrics,
                        reason=(
                            "Combined incoming and replay samples rejected by class-balance "
                            f"guard: class counts={combined_counts}, "
                            f"ratio={imbalance_ratio}, "
                            f"maximum={self.config.pseudo_label_max_class_imbalance_ratio}."
                        ),
                    )

            total_candidates = len(accepted_new) + len(replay_samples)
            if total_candidates < self.config.min_samples_for_update:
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
                    label_mode=effective_label_mode,
                    evaluation_accuracy=eval_acc,
                    accepted_pseudo_labels=accepted_pseudo_count,
                    accepted_verified_labels=accepted_verified_count,
                    rejected_uncertain_samples=len(rejected_uncertain),
                    rejected_pseudo_labels=rejected_pseudo_count,
                    pseudo_label_metrics=pseudo_label_metrics,
                    unlabeled_ignored=unlabeled_ignored,
                    selected_samples=selected_count,
                    reason=(
                        f"Insufficient combined samples ({total_candidates}) for update; "
                        f"minimum required is {self.config.min_samples_for_update}."
                    ),
                )

            fit_new = accepted_new
            drift_val_frame = None
            if self.config.validation_enabled and self.validation_data is not None:
                if getattr(self, "_baseline_fixed_macro_f1", None) is None:
                    from sklearn.metrics import f1_score
                    val_X = self.validation_data.loc[:, list(feature_columns)]
                    val_y = self.validation_data["label"].to_numpy(dtype=int)
                    val_probs = np.asarray(active_model.predict_proba(val_X), dtype=float)
                    val_classes = np.asarray(getattr(active_model, "classes_", [0, 1]))
                    val_preds = val_classes[np.argmax(val_probs, axis=1)].astype(int)
                    self._baseline_fixed_macro_f1 = float(
                        f1_score(val_y, val_preds, labels=[0, 1], average="macro", zero_division=0)
                    )
                labels_list = [int(row["label"]) for row in accepted_new]
                if len(accepted_new) >= 10 and len(set(labels_list)) == 2 and min(labels_list.count(0), labels_list.count(1)) >= 2:
                    from sklearn.model_selection import train_test_split
                    import pandas as pd
                    fit_new, drift_val_list = train_test_split(
                        accepted_new,
                        test_size=0.2,
                        stratify=labels_list,
                        random_state=self.config.random_seed,
                    )
                    drift_val_frame = pd.DataFrame(
                        [
                            {
                                **(
                                    dict(row["features"])
                                    if isinstance(row["features"], dict)
                                    else dict(zip(feature_columns, row["features"]))
                                ),
                                "label": int(row["label"]),
                            }
                            for row in drift_val_list
                        ]
                    )

            updater_snapshot = {
                "model": self.model_updater.model,
                "current_version": self.model_updater.current_version,
                "version_counter": self.model_updater.version_counter,
                "sample_counts": dict(self.model_updater.sample_counts),
            }
            replay_snapshot = self.replay_buffer.snapshot_state()

            staged_model = self.model_updater.prepare_update(
                new_samples=fit_new,
                replay_samples=replay_samples,
                current_model=active_model,
                feature_columns=feature_columns,
                allow_pseudo_labels=(self.config.label_mode == "pseudo"),
                trainer=self.trainer,
                current_version=current_version,
            )

            if not staged_model["success"]:
                return self._build_result(
                    status=staged_model["status"],
                    model=active_model,
                    model_version=current_version,
                    previous_version=current_version,
                    samples_used=0,
                    new_samples_used=0,
                    replay_samples_used=0,
                    start_time=start_time,
                    window_id=window_id,
                    drift_detected=True,
                    label_mode=effective_label_mode,
                    evaluation_accuracy=eval_acc,
                    accepted_pseudo_labels=accepted_pseudo_count,
                    accepted_verified_labels=accepted_verified_count,
                    rejected_uncertain_samples=len(rejected_uncertain),
                    rejected_pseudo_labels=rejected_pseudo_count,
                    pseudo_label_metrics=pseudo_label_metrics,
                    unlabeled_ignored=unlabeled_ignored,
                    selected_samples=selected_count,
                    reason=staged_model["reason"],
                    error=staged_model["error"],
                )

            validation_result = None
            if self.config.validation_enabled:
                try:
                    validation_result = evaluate_candidate(
                        incumbent=active_model,
                        candidate=staged_model["candidate"],
                        validation_frame=self.validation_data,
                        feature_columns=feature_columns,
                        min_macro_f1_improvement=self.config.validation_macro_f1_min_improvement,
                        max_recall_drop=self.config.validation_max_recall_drop,
                        drift_validation_frame=drift_val_frame,
                        baseline_fixed_macro_f1=getattr(self, "_baseline_fixed_macro_f1", None),
                        fixed_macro_f1_tolerance=self.config.validation_fixed_macro_f1_tolerance,
                    )
                except Exception:
                    self.model_updater.abort_staged_update(staged_model)
                    raise

                if not validation_result["accepted"]:
                    self.model_updater.abort_staged_update(staged_model)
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
                        label_mode=effective_label_mode,
                        evaluation_accuracy=eval_acc,
                        validation_result=validation_result,
                        accepted_pseudo_labels=accepted_pseudo_count,
                        accepted_verified_labels=accepted_verified_count,
                        rejected_uncertain_samples=len(rejected_uncertain),
                        rejected_pseudo_labels=rejected_pseudo_count,
                        pseudo_label_metrics=pseudo_label_metrics,
                        unlabeled_ignored=unlabeled_ignored,
                        selected_samples=selected_count,
                        reason=validation_result["reason"],
                    )


            staged_replay: Optional[Tuple[str, Path]] = None
            committed_model_path = ""
            try:
                self.replay_buffer.add_samples(accepted_new)
                if self.replay_buffer.storage_path:
                    staged_replay = self.replay_buffer.stage_save()
            except Exception:
                self.replay_buffer.restore_state(replay_snapshot)
                self.replay_buffer.abort_staged_save(staged_replay)
                self.model_updater.abort_staged_update(staged_model)
                raise

            try:
                commit_res = self.model_updater.commit_staged_update(staged_model)
                committed_model_path = commit_res.get("model_path") or ""
                if staged_replay is not None:
                    self.replay_buffer.commit_staged_save(*staged_replay)
                    staged_replay = None
                updated_model = commit_res["model"]
                try:
                    setattr(updated_model, "model_version", commit_res["current_version"])
                except Exception:
                    pass
            except Exception:
                self.model_updater.model = updater_snapshot["model"]
                self.model_updater.current_version = updater_snapshot["current_version"]
                self.model_updater.version_counter = updater_snapshot["version_counter"]
                self.model_updater.sample_counts = updater_snapshot["sample_counts"]
                if committed_model_path:
                    Path(committed_model_path).unlink(missing_ok=True)
                self.model_updater.abort_staged_update(staged_model)
                self.replay_buffer.abort_staged_save(staged_replay)
                self.replay_buffer.restore_state(replay_snapshot)
                raise

            return self._build_result(
                status="performed",
                model=updated_model,
                model_version=commit_res["current_version"],
                previous_version=commit_res["previous_version"],
                samples_used=commit_res["samples_used"],
                new_samples_used=commit_res["new_samples_used"],
                replay_samples_used=commit_res["replay_samples_used"],
                start_time=start_time,
                window_id=window_id,
                drift_detected=True,
                label_mode=effective_label_mode,
                evaluation_accuracy=eval_acc,
                validation_result=validation_result,
                accepted_pseudo_labels=accepted_pseudo_count,
                accepted_verified_labels=accepted_verified_count,
                rejected_uncertain_samples=len(rejected_uncertain),
                rejected_pseudo_labels=rejected_pseudo_count,
                pseudo_label_metrics=pseudo_label_metrics,
                unlabeled_ignored=unlabeled_ignored,
                selected_samples=selected_count,
                reason=commit_res["reason"],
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
