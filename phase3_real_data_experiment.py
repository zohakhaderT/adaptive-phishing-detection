"""
Real-data Phase 3 adaptation experiment.

Uses:
- baseline model trained on the development partition
- verified simulated feedback sampled ONLY from development rows
- development-only replay seed
- the reserved validation CSV solely as the candidate acceptance gate

The untouched test partition is checked for partition counts but never loaded into
training/adaptation or evaluation.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features.feature_extractor import FEATURE_COLUMNS
from adaptation.adaptation_pipeline import AdaptationPipeline
from adaptation.config import AdaptationConfig
from adaptation.model_updater import ModelUpdater
from adaptation.replay_buffer import ReplayBuffer


ROOT = Path(__file__).resolve().parent
FEATURES_PATH = ROOT / "data" / "processed" / "features.csv"
SPLITS_PATH = ROOT / "data" / "validation" / "split_indices.csv"
BASELINE_PATH = ROOT / "data" / "validation" / "baseline_validation_safe.joblib"
VALIDATION_PATH = ROOT / "data" / "validation" / "validation.csv"
SEED_PATH = ROOT / "data" / "replay" / "development_seed.json"
REPORT_PATH = ROOT / "phase3_real_data_experiment_results.json"

RANDOM_SEED = 42
NEW_PER_CLASS = 100


def require_files() -> None:
    required = [FEATURES_PATH, SPLITS_PATH, BASELINE_PATH, VALIDATION_PATH, SEED_PATH]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required Phase 3 artifacts missing: " + ", ".join(missing))


def feature_key(values) -> str:
    return ",".join(f"{float(value):.17g}" for value in values)


def main() -> None:
    require_files()

    # Read only the feature table and partition index. No validation/test feature
    # rows are selected as incoming adaptation samples.
    frame = pd.read_csv(FEATURES_PATH)
    splits = pd.read_csv(SPLITS_PATH)

    required_features = FEATURE_COLUMNS + ["label"]
    missing_features = [col for col in required_features if col not in frame.columns]
    if missing_features:
        raise ValueError(f"features.csv is missing columns: {missing_features}")
    if not {"row_index", "validation_split"}.issubset(splits.columns):
        raise ValueError("split_indices.csv must contain row_index and validation_split.")
    if len(frame) != len(splits):
        raise ValueError("features.csv and split_indices.csv row counts do not match.")
    if not np.array_equal(
        pd.to_numeric(splits["row_index"], errors="raise").to_numpy(),
        np.arange(len(frame)),
    ):
        raise ValueError("row_index does not match features.csv row order.")

    partition = splits["validation_split"].astype(str).str.strip().str.lower()
    partition_counts = Counter(partition.tolist())
    if not partition.eq("development").any():
        raise ValueError("No development rows found.")

    # PhiUSIIL raw labels: 0=phishing, 1=legitimate.
    # Project labels: 0=legitimate, 1=phishing.
    raw_labels = pd.to_numeric(frame["label"], errors="coerce")
    if raw_labels.isna().any() or set(raw_labels.unique()) != {0, 1}:
        raise ValueError("Raw dataset labels must contain exactly 0 and 1.")
    labels = (raw_labels == 0).astype(int).to_numpy()

    X = frame[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Feature table contains non-finite values.")

    seed_records = json.loads(SEED_PATH.read_text(encoding="utf-8"))
    if not isinstance(seed_records, list) or len(seed_records) != 522:
        raise ValueError("Expected the verified 522-row development replay seed.")
    seed_counts = Counter(int(item["label"]) for item in seed_records)
    if seed_counts != Counter({0: 261, 1: 261}):
        raise ValueError(f"Replay seed is not balanced as expected: {dict(seed_counts)}")
    if any(
        str(item.get("split", "")).lower() != "development"
        or str(item.get("validation_split", "")).lower() != "development"
        or not item.get("verified")
        or item.get("is_pseudo_label")
        for item in seed_records
    ):
        raise ValueError("Replay seed contains non-development, unverified, or pseudo-labelled samples.")

    # Exclude feature vectors already present in the seed, then choose a balanced,
    # deterministic set of additional development rows only.
    seen = {feature_key(item["features"]) for item in seed_records}
    candidates = {0: [], 1: []}
    development_indices = np.flatnonzero(partition.eq("development").to_numpy())
    for idx in development_indices:
        values = X.iloc[idx].astype(float).tolist()
        signature = feature_key(values)
        if signature in seen:
            continue
        cls = int(labels[idx])
        candidates[cls].append((int(idx), values, signature))
        seen.add(signature)

    rng = np.random.default_rng(RANDOM_SEED)
    incoming = []
    incoming_counts = {}
    for cls in (0, 1):
        pool = candidates[cls]
        if len(pool) < NEW_PER_CLASS:
            raise ValueError(
                f"Not enough unique development samples for class {cls}: "
                f"need {NEW_PER_CLASS}, found {len(pool)}."
            )
        chosen_positions = rng.choice(len(pool), size=NEW_PER_CLASS, replace=False)
        for pos in chosen_positions:
            row_index, values, _ = pool[int(pos)]
            incoming.append({
                "features": values,
                "feature_columns": list(FEATURE_COLUMNS),
                "label": cls,
                "verified": True,
                "is_pseudo_label": False,
                "label_source": "dataset_ground_truth",
                "verification_method": "simulated_analyst_verification_for_experiment",
                "split": "development",
                "validation_split": "development",
                "sample_id": f"development-row-{row_index}",
                "source": "PhiUSIIL_processed_features",
            })
        incoming_counts[str(cls)] = NEW_PER_CLASS

    # Stable order for reproducibility.
    rng.shuffle(incoming)
    if Counter(int(item["label"]) for item in incoming) != Counter({0: 100, 1: 100}):
        raise AssertionError("Incoming development feedback is not balanced.")

    baseline = joblib.load(BASELINE_PATH)
    if not hasattr(baseline, "predict_proba") or not hasattr(baseline, "classes_"):
        raise TypeError("Baseline artifact is not a fitted probability classifier.")

    config = AdaptationConfig(
        label_mode="analyst_verified",
        uncertainty_threshold=None,
        replay_buffer_capacity=1000,
        replay_sample_limit=500,
        allow_pseudo_labels_in_replay=False,
        min_new_samples_for_update=1,
        min_samples_for_update=2,
        extra_trees=50,
        retrain_from_scratch=False,
        model_storage_dir=None,
        validation_enabled=True,
        validation_data_path=str(VALIDATION_PATH),
        validation_macro_f1_min_improvement=0.001,
        validation_max_recall_drop=0.02,
        random_seed=RANDOM_SEED,
    )

    # Use a temporary runtime copy so the original development seed is never changed.
    with tempfile.TemporaryDirectory(prefix="m3_phase3_real_") as temp_dir:
        runtime_replay_path = Path(temp_dir) / "runtime_replay.json"
        shutil.copy2(SEED_PATH, runtime_replay_path)

        replay = ReplayBuffer(
            capacity=config.replay_buffer_capacity,
            storage_path=str(runtime_replay_path),
            allow_pseudo_labels=False,
            feature_columns=FEATURE_COLUMNS,
        )
        loaded_count = replay.load()
        if loaded_count != 522 or len(replay) != 522:
            raise RuntimeError(f"Could not load all 522 seed rows; loaded={loaded_count}, size={len(replay)}")

        updater = ModelUpdater(
            base_estimator=baseline,
            baseline_version="v0",
            extra_trees=config.extra_trees,
            retrain_from_scratch=config.retrain_from_scratch,
        )
        pipeline = AdaptationPipeline(
            config=config,
            model_updater=updater,
            replay_buffer=replay,
        )

        window_data = {
            "window_id": "phase3-real-development-feedback",
            "features": [item["features"] for item in incoming],
            "feature_columns": list(FEATURE_COLUMNS),
            "labels": [int(item["label"]) for item in incoming],
            "splits": ["development"] * len(incoming),
        }

        result = pipeline.run_adaptation(
            drift_event={"drift_detected": True, "source": "controlled_development_experiment"},
            window_data=window_data,
            pipeline=baseline,
        )

        validation_result = result.get("validation_result")
        report = {
            "experiment": "real-data adaptation with reserved validation gate",
            "scope": {
                "development_rows_available": int(partition_counts.get("development", 0)),
                "validation_rows_reserved": int(partition_counts.get("validation", 0)),
                "untouched_test_rows_reserved": int(partition_counts.get("untouched_test", 0)),
                "incoming_feedback_rows": len(incoming),
                "incoming_feedback_class_counts": incoming_counts,
                "incoming_feedback_partition": "development only",
                "incoming_feedback_label_source": "PhiUSIIL dataset ground truth used as simulated analyst verification",
                "replay_seed_rows": len(seed_records),
                "replay_seed_class_counts": {str(k): int(v) for k, v in seed_counts.items()},
                "validation_csv": str(VALIDATION_PATH.relative_to(ROOT)),
                "validation_used_only_as_acceptance_gate": True,
                "untouched_test_loaded_or_used": False,
                "original_replay_seed_modified": False,
                "baseline_model_file_modified": False,
            },
            "result": {
                "status": result.get("status"),
                "updated": result.get("updated"),
                "reason": result.get("reason"),
                "model_version": result.get("model_version"),
                "previous_version": result.get("previous_version"),
                "new_samples_used": result.get("new_samples_used"),
                "replay_samples_used": result.get("replay_samples_used"),
                "samples_used": result.get("samples_used"),
                "replay_sample_count_after": result.get("replay_sample_count"),
                "accepted_verified_labels": result.get("accepted_verified_labels"),
                "accepted_pseudo_labels": result.get("accepted_pseudo_labels"),
                "validation_result": validation_result,
                "incoming_training_batch_accuracy_not_generalization": result.get("evaluation_accuracy"),
                "error": result.get("error"),
            },
            "interpretation": [
                "All incoming adaptation samples came from the development partition.",
                "The reserved validation CSV was loaded only by the independent acceptance gate, never added to training or replay.",
                "The untouched test partition was not loaded or used.",
                "Dataset ground-truth labels simulate analyst verification; this is not a live human-review experiment.",
                "A rejected candidate is a valid outcome: it means the independent gate did not approve the update.",
                "Validation metrics are dataset-specific and do not establish real-world generalization.",
            ],
        }

        REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        print(f"\nSaved report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
