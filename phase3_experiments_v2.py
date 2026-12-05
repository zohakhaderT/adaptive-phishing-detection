"""
Phase 3 control-flow experiments (revised).

Run from the repository root:
    python phase3_experiments.py

This script:
- Loads the development-only replay seed and confirms it is non-empty.
- Uses an 8-row synthetic validation fixture ONLY to test pipeline control flow.
- Does not use the reserved validation CSV to manufacture an acceptance result.
- Does not load or use the untouched test partition.
- Tests acceptance/commit, no-improvement rejection, recall protection,
  and rollback after an intentional commit failure.

Synthetic validation scores are test-fixture results, NOT model-performance results.
"""

from __future__ import annotations

import json
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from features.feature_extractor import FEATURE_COLUMNS
from adaptation.adaptation_pipeline import AdaptationPipeline
from adaptation.config import AdaptationConfig
from adaptation.model_updater import ModelUpdater
from adaptation.replay_buffer import ReplayBuffer
from adaptation.validation import evaluate_candidate


ROOT = Path(__file__).resolve().parent
SEED_PATH = ROOT / "data" / "replay" / "development_seed.json"
VALIDATION_PATH = ROOT / "data" / "validation" / "validation.csv"
REPORT_PATH = ROOT / "phase3_experiment_results.json"
COLUMNS = list(FEATURE_COLUMNS)


def row_key(row: Any) -> tuple[float, ...]:
    return tuple(float(value) for value in row)


class ConstantBaseline:
    """Minimal fitted-model fixture: predicts class 0 for every row."""

    def __init__(self, columns: list[str]):
        self.classes_ = np.asarray([0, 1])
        self.feature_names_in_ = np.asarray(columns, dtype=object)
        self.n_features_in_ = len(columns)

    def predict_proba(self, X: Any) -> np.ndarray:
        n = len(X)
        return np.tile(np.asarray([[0.99, 0.01]], dtype=float), (n, 1))


class LookupCandidate:
    """Synthetic candidate that predicts known labels on a tiny toy validation set."""

    def __init__(self, fallback: Any, validation_frame: pd.DataFrame):
        self.fallback = fallback
        self.classes_ = np.asarray([0, 1])
        self.feature_names_in_ = np.asarray(COLUMNS, dtype=object)
        self.n_features_in_ = len(COLUMNS)
        self.lookup = {
            row_key(row): int(label)
            for row, label in zip(
                validation_frame[COLUMNS].to_numpy(dtype=float),
                validation_frame["label"].to_numpy(dtype=int),
            )
        }

    def predict_proba(self, X: Any) -> np.ndarray:
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=COLUMNS)
        probabilities = self.fallback.predict_proba(frame).copy()
        for index, row in enumerate(frame[COLUMNS].to_numpy(dtype=float)):
            label = self.lookup.get(row_key(row))
            if label == 0:
                probabilities[index] = [1.0, 0.0]
            elif label == 1:
                probabilities[index] = [0.0, 1.0]
        return probabilities


class FailingCommitUpdater(ModelUpdater):
    """Raises before model commit to exercise transaction rollback."""

    def commit_staged_update(self, staged: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("intentional commit failure for rollback test")


def make_toy_validation() -> pd.DataFrame:
    # Deterministic, independent synthetic vectors; four rows per class.
    matrix = np.arange(8 * len(COLUMNS), dtype=float).reshape(8, len(COLUMNS))
    matrix = matrix / 1000.0 + 0.123
    frame = pd.DataFrame(matrix, columns=COLUMNS)
    frame["label"] = [0, 0, 0, 0, 1, 1, 1, 1]
    return frame


def make_config() -> AdaptationConfig:
    return AdaptationConfig(
        label_mode="analyst_verified",
        uncertainty_threshold=None,
        replay_buffer_capacity=1000,
        replay_sample_limit=500,
        allow_pseudo_labels_in_replay=False,
        min_new_samples_for_update=1,
        min_samples_for_update=2,
        validation_enabled=True,
        # The pipeline's validation frame is explicitly replaced with a tiny
        # synthetic fixture for these control-flow tests.
        validation_data_path=str(VALIDATION_PATH),
        validation_macro_f1_min_improvement=0.001,
        validation_max_recall_drop=0.02,
    )


def run_pipeline_case(
    case_name: str,
    seed_samples: list[dict[str, Any]],
    toy_validation: pd.DataFrame,
    fail_commit: bool = False,
) -> dict[str, Any]:
    # Take one incoming verified sample from each class. Keep the remaining
    # development-only samples in historical replay.
    incoming = []
    for label in (0, 1):
        incoming.append(next(item for item in seed_samples if int(item["label"]) == label))
    incoming_ids = {item["sample_id"] for item in incoming}
    replay_rows = [item for item in seed_samples if item["sample_id"] not in incoming_ids]

    with tempfile.TemporaryDirectory(prefix=f"phase3_{case_name}_") as directory:
        replay_path = Path(directory) / "replay.json"
        replay_path.write_text(json.dumps(replay_rows), encoding="utf-8")

        replay = ReplayBuffer(
            capacity=1000,
            storage_path=str(replay_path),
            allow_pseudo_labels=False,
            feature_columns=COLUMNS,
        )
        # IMPORTANT: load before passing it to AdaptationPipeline. ReplayBuffer
        # implements __len__, so an empty instance is falsey and older pipeline
        # constructors using `replay_buffer or ReplayBuffer(...)` replace it.
        replay.load()
        if len(replay) == 0:
            raise RuntimeError(
                "Development replay did not load. Check replay-buffer deduplication "
                "precision and the local ReplayBuffer implementation."
            )

        baseline = ConstantBaseline(COLUMNS)
        updater_type = FailingCommitUpdater if fail_commit else ModelUpdater
        updater = updater_type(
            base_estimator=baseline,
            model_storage_dir=None,
            baseline_version="v0",
            extra_trees=50,
            retrain_from_scratch=False,
        )

        def trainer(fit_base: Any, combined_samples: list[dict[str, Any]]) -> Any:
            return LookupCandidate(fit_base, toy_validation)

        pipeline = AdaptationPipeline(
            config=make_config(),
            model_updater=updater,
            replay_buffer=replay,
            trainer=trainer,
        )
        # Avoid loading the real validation CSV for this explicitly synthetic
        # control-flow test.
        pipeline.validation_data = toy_validation.copy()

        model_before = updater.model
        version_before = updater.current_version
        replay_before = pipeline.replay_buffer.snapshot_state()
        replay_count_before = len(pipeline.replay_buffer)
        replay_file_before = replay_path.read_bytes()

        window = {
            "window_id": f"phase3-{case_name}",
            "features": [item["features"] for item in incoming],
            "feature_columns": COLUMNS,
            "labels": [int(item["label"]) for item in incoming],
            "splits": ["development", "development"],
        }
        result = pipeline.run_adaptation(
            drift_event={"drift_detected": True},
            window_data=window,
        )

        unchanged = (
            updater.model is model_before
            and updater.current_version == version_before
            and pipeline.replay_buffer.snapshot_state() == replay_before
            and replay_path.read_bytes() == replay_file_before
        )

        outcome = {
            "status": result.get("status"),
            "updated": result.get("updated"),
            "reason": result.get("reason"),
            "validation_result": result.get("validation_result"),
            "replay_count_before": replay_count_before,
            "replay_count_after": len(pipeline.replay_buffer),
            "model_version_before": version_before,
            "model_version_after": updater.current_version,
            "model_and_replay_unchanged": unchanged,
            "error": result.get("error"),
        }

        if fail_commit:
            outcome["rollback_assertion_passed"] = (
                result.get("status") == "failed" and unchanged
            )
        else:
            outcome["acceptance_assertion_passed"] = (
                result.get("status") == "performed"
                and updater.current_version != version_before
                and len(pipeline.replay_buffer) == replay_count_before + len(incoming)
            )
        return outcome


def run_no_improvement_case(
    seed_samples: list[dict[str, Any]],
    toy_validation: pd.DataFrame,
) -> dict[str, Any]:
    incoming = []
    for label in (0, 1):
        incoming.append(next(item for item in seed_samples if int(item["label"]) == label))
    incoming_ids = {item["sample_id"] for item in incoming}
    replay_rows = [item for item in seed_samples if item["sample_id"] not in incoming_ids]

    with tempfile.TemporaryDirectory(prefix="phase3_no_improvement_") as directory:
        replay_path = Path(directory) / "replay.json"
        replay_path.write_text(json.dumps(replay_rows), encoding="utf-8")
        replay = ReplayBuffer(
            capacity=1000, storage_path=str(replay_path),
            allow_pseudo_labels=False, feature_columns=COLUMNS,
        )
        replay.load()
        if len(replay) == 0:
            raise RuntimeError("Development replay did not load for no-improvement test.")

        baseline = ConstantBaseline(COLUMNS)
        updater = ModelUpdater(
            base_estimator=baseline, model_storage_dir=None,
            baseline_version="v0", extra_trees=50,
        )
        pipeline = AdaptationPipeline(
            config=make_config(), model_updater=updater,
            replay_buffer=replay,
            trainer=lambda fit_base, combined: fit_base,
        )
        pipeline.validation_data = toy_validation.copy()

        model_before = updater.model
        version_before = updater.current_version
        replay_before = pipeline.replay_buffer.snapshot_state()
        count_before = len(pipeline.replay_buffer)
        result = pipeline.run_adaptation(
            drift_event={"drift_detected": True},
            window_data={
                "window_id": "phase3-no-improvement",
                "features": [item["features"] for item in incoming],
                "feature_columns": COLUMNS,
                "labels": [int(item["label"]) for item in incoming],
                "splits": ["development", "development"],
            },
        )
        unchanged = (
            updater.model is model_before
            and updater.current_version == version_before
            and pipeline.replay_buffer.snapshot_state() == replay_before
            and len(pipeline.replay_buffer) == count_before
        )
        return {
            "status": result.get("status"),
            "reason": result.get("reason"),
            "validation_result": result.get("validation_result"),
            "replay_count_before": count_before,
            "replay_count_after": len(pipeline.replay_buffer),
            "model_and_replay_unchanged": unchanged,
            "assertion_passed": result.get("status") == "skipped" and unchanged,
        }


def run_recall_regression_test() -> dict[str, Any]:
    toy = pd.DataFrame({
        "toy_feature": np.arange(8, dtype=float),
        "label": [0, 0, 0, 0, 1, 1, 1, 1],
    })

    class ProbModel:
        classes_ = np.asarray([0, 1])

        def __init__(self, rows: list[list[float]]):
            self.rows = np.asarray(rows, dtype=float)

        def predict_proba(self, X: Any) -> np.ndarray:
            if len(X) != len(self.rows):
                raise ValueError("Unexpected synthetic validation row count.")
            return self.rows.copy()

    incumbent = ProbModel([[0.01, 0.99]] * 8)
    candidate = ProbModel([
        [0.99, 0.01], [0.99, 0.01], [0.99, 0.01], [0.99, 0.01],
        [0.01, 0.99], [0.99, 0.01], [0.99, 0.01], [0.99, 0.01],
    ])
    result = evaluate_candidate(
        incumbent, candidate, toy, ["toy_feature"],
        min_macro_f1_improvement=0.001, max_recall_drop=0.02,
    )
    return {
        "accepted": result["accepted"],
        "reason": result["reason"],
        "checks": result["checks"],
        "deltas": result["deltas"],
        "assertion_passed": (
            not result["accepted"]
            and result["checks"]["macro_f1_improved"]
            and not result["checks"]["phishing_recall_preserved"]
        ),
        "note": "Synthetic recall-guard test only; not dataset performance.",
    }


def main() -> None:
    for path in (SEED_PATH, VALIDATION_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required artifact missing: {path}")

    seed_samples = json.loads(SEED_PATH.read_text(encoding="utf-8"))
    label_counts = Counter(int(item["label"]) for item in seed_samples)
    if label_counts.get(0, 0) < 2 or label_counts.get(1, 0) < 2:
        raise ValueError(f"Replay seed needs at least two samples per class: {label_counts}")
    if any(str(item.get("split", "")).lower() != "development" for item in seed_samples):
        raise ValueError("Replay seed contains a non-development sample.")
    if any(not item.get("verified") or item.get("is_pseudo_label") for item in seed_samples):
        raise ValueError("Replay seed must contain verified, non-pseudo samples.")

    toy_validation = make_toy_validation()
    e1 = run_pipeline_case("acceptance_commit", seed_samples, toy_validation)
    e2 = run_no_improvement_case(seed_samples, toy_validation)
    e3 = run_recall_regression_test()
    e4 = run_pipeline_case("commit_failure_rollback", seed_samples, toy_validation, fail_commit=True)

    report = {
        "scope": {
            "replay_seed_rows": len(seed_samples),
            "replay_seed_class_counts": {str(k): v for k, v in sorted(label_counts.items())},
            "validation_fixture_rows": len(toy_validation),
            "validation_fixture_type": "synthetic control-flow fixture",
            "reserved_validation_csv_used_for_training": False,
            "untouched_test_used": False,
        },
        "experiments": {
            "E1_acceptance_and_commit": e1,
            "E2_no_improvement_rejection": e2,
            "E3_recall_regression_guard": e3,
            "E4_commit_failure_rollback": e4,
        },
        "interpretation": [
            "All candidate acceptance/rejection scores in E1, E2 and E4 use a tiny synthetic validation fixture solely to test pipeline control flow.",
            "E3 uses a separate synthetic fixture to test the phishing-recall safeguard.",
            "These results are not model-performance evidence and must not be reported as dataset accuracy or real-world generalization.",
            "The real 24,363-row validation dataset remains reserved and untouched by these experiments.",
            "No untouched-test rows or labels were loaded or used.",
        ],
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nSaved report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
