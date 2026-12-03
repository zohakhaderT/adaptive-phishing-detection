"""
Drift Threshold & Aggregation Calibration Script (F-29).

Measures Detection Rate (TPR) and False Alarm Rate (FAR) across aggregation methods
('fraction_shifted', 'mean', 'max') and candidate thresholds on held-out real
PhiUSIIL data, comparing:
- Stationary baseline windows (False Alarm Rate, plus per-feature false alarms such as query_length)
- Controlled 3-feature covariate shift (url_length, path_length, num_digits)
- Controlled 8-feature default covariate shift

Does not modify config.yaml defaults; emits recommendations and summary JSON/CSV.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drift.config import DriftConfig, load_drift_config
from drift.drift_detector import detect_drift
from drift.stream_generator import generate_stream
from experiments.validate_phiusiil_drift import (
    DEFAULT_SPLIT_INDICES_PATH,
    load_held_out_test_indices,
    validate_feature_schema,
)


DEFAULT_CANDIDATES: list[tuple[str, float]] = [
    ("fraction_shifted", 0.25),
    ("fraction_shifted", 0.1875),
    ("fraction_shifted", 0.15),
    ("mean", 0.10),
    ("mean", 0.15),
    ("mean", 0.20),
    ("mean", 0.25),
    ("max", 0.25),
    ("max", 0.50),
    ("max", 1.00),
]


def _score_for_method(res: Mapping[str, Any], method: str) -> float:
    if method == "fraction_shifted":
        return float(res["drift_score"])
    if method == "mean":
        return float(res["mean_psi"])
    if method == "max":
        return float(res["max_psi"])
    raise ValueError(f"Unsupported aggregation method: {method!r}")


def run_calibration(
    data_path: str | Path,
    *,
    split_indices_path: str | Path | None = None,
    split_variant: str = "grouped",
    output_dir: str | Path = "evaluation/results",
    reference_size: int = 2000,
    window_size: int | None = None,
    max_windows: int = 96,
    shift_magnitude: float = 1.5,
    random_seed: int | None = None,
    config: DriftConfig | Mapping[str, Any] | str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate aggregation methods and thresholds on held-out real URL feature data."""
    cfg = load_drift_config(
        config,
        overrides={"window_size": window_size, "random_seed": random_seed},
    )
    path = Path(data_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not path.exists():
        report = {
            "status": "pending_dataset",
            "message": f"Dataset not found at '{path}'.",
            "expected_path": str(path),
        }
        with open(out_dir / "drift_calibration_report.json", "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        return report

    raw_df = pd.read_csv(path)
    cleaned_df, missing = validate_feature_schema(raw_df)
    if missing:
        raise ValueError(f"Dataset missing canonical features: {missing}")

    resolved_split = Path(split_indices_path) if split_indices_path is not None else DEFAULT_SPLIT_INDICES_PATH
    if resolved_split.exists():
        test_indices, _ = load_held_out_test_indices(
            resolved_split,
            total_rows=len(cleaned_df),
            split_variant=split_variant,
        )
        eval_df = cleaned_df.iloc[test_indices].copy()
    else:
        eval_df = cleaned_df.copy()

    monitored = list(cfg.monitored_features)
    shuffled = eval_df[monitored].sample(frac=1.0, random_state=cfg.random_seed).reset_index(drop=True)

    if len(shuffled) < reference_size + cfg.window_size:
        raise ValueError(
            f"Evaluation pool has {len(shuffled)} rows; need at least {reference_size + cfg.window_size}."
        )

    ref_df = shuffled.iloc[:reference_size].copy()
    max_stream_rows = max_windows * cfg.window_size
    stream_src = shuffled.iloc[reference_size : reference_size + max_stream_rows].copy()

    def _collect_windows(drift_type: str, features_to_shift: list[str] | None) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for w in generate_stream(
            stream_src,
            window_size=cfg.window_size,
            drift_type=drift_type,
            drift_start_window=1,
            features_to_shift=features_to_shift,
            shift_magnitude=shift_magnitude,
            random_seed=cfg.random_seed,
            config=cfg,
        ):
            if len(w["data"]) < cfg.window_size:
                continue
            results.append(
                detect_drift(
                    ref_df,
                    w["data"],
                    window_id=w["window_id"],
                    aggregation_method="fraction_shifted",
                    config=cfg,
                )
            )
        return results

    stationary_res = _collect_windows("none", None)
    shift_3_res = _collect_windows("sudden", ["url_length", "path_length", "num_digits"])
    shift_8_res = _collect_windows("sudden", None)
    n_win = len(stationary_res)

    per_feature_far = {
        feat: round(sum(feat in r["shifted_features"] for r in stationary_res) / n_win, 4)
        for feat in monitored
    }

    rows: list[dict[str, Any]] = []
    for method, threshold in DEFAULT_CANDIDATES:
        far = sum(_score_for_method(r, method) >= threshold for r in stationary_res) / n_win
        tpr_3 = sum(_score_for_method(r, method) >= threshold for r in shift_3_res) / n_win
        tpr_8 = sum(_score_for_method(r, method) >= threshold for r in shift_8_res) / n_win
        rows.append({
            "aggregation_method": method,
            "threshold": threshold,
            "windows_evaluated": n_win,
            "false_alarm_rate": round(far, 4),
            "detection_rate_3_features": round(tpr_3, 4),
            "detection_rate_8_features": round(tpr_8, 4),
        })

    pd.DataFrame(rows).to_csv(out_dir / "drift_calibration_results.csv", index=False)
    report = {
        "status": "completed",
        "dataset_path": str(path),
        "split_variant": split_variant if resolved_split.exists() else "unsplit",
        "reference_size": reference_size,
        "window_size": cfg.window_size,
        "windows_evaluated": n_win,
        "stationary_feature_false_alarm_rates": per_feature_far,
        "calibration_table": rows,
    }
    with open(out_dir / "drift_calibration_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate drift aggregation methods and thresholds on real data.")
    parser.add_argument("--data-path", type=str, default="data/processed/features.csv")
    parser.add_argument("--split-indices", type=str, default=str(DEFAULT_SPLIT_INDICES_PATH))
    parser.add_argument("--split-variant", type=str, default="grouped", choices=["baseline", "grouped"])
    parser.add_argument("--output-dir", type=str, default="evaluation/results")
    parser.add_argument("--reference-size", type=int, default=2000)
    parser.add_argument("--window-size", type=int, default=None)
    parser.add_argument("--max-windows", type=int, default=96)
    args = parser.parse_args()

    report = run_calibration(
        data_path=args.data_path,
        split_indices_path=args.split_indices,
        split_variant=args.split_variant,
        output_dir=args.output_dir,
        reference_size=args.reference_size,
        window_size=args.window_size,
        max_windows=args.max_windows,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
