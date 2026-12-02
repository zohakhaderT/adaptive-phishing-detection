"""
Controlled Drift Simulation Experiment Script.

Executes controlled distribution shift benchmarks for Member 2 (Drift Detection):
- Scenario 1: Stable Stationary Baseline Stream (False Alarm Rate benchmark)
- Scenario 2: Sudden Tactical Drift (Abrupt shift at W=6)
- Scenario 3: Gradual Campaign Rollout (Linear mixture ramp W=5..9)
- Scenario 4: Recurring Seasonal Drift (Periodic oscillation every 3 windows)

Explicitly isolates feature drift P(X) from concept drift P(Y|X).
Produces structured experiment output logs and trajectory JSON for evaluation.
"""

import argparse
from collections.abc import Mapping
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Add repo root to python path if run directly
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drift.config import DriftConfig, load_drift_config
from drift.drift_detector import FEATURE_COLUMNS, detect_drift
from drift.stream_generator import generate_stream


def generate_baseline_dataset(n_samples: int = 10000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a representative baseline dataset matching FEATURE_COLUMNS schema.
    Distributions model typical benign and early-campaign phishing lexical features.
    """
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "url_length": rng.integers(18, 75, n_samples),
        "hostname_length": rng.integers(10, 28, n_samples),
        "path_length": rng.integers(5, 35, n_samples),
        "query_length": rng.integers(0, 25, n_samples),
        "num_digits": rng.integers(0, 8, n_samples),
        "num_dots": rng.integers(1, 4, n_samples),
        "num_hyphens": rng.integers(0, 3, n_samples),
        "num_underscores": rng.integers(0, 2, n_samples),
        "num_at_symbols": rng.choice([0, 1], p=[0.98, 0.02], size=n_samples),
        "num_percent_symbols": rng.choice([0, 1, 2], p=[0.92, 0.06, 0.02], size=n_samples),
        "num_slashes": rng.integers(2, 6, n_samples),
        "num_query_parameters": rng.integers(0, 3, n_samples),
        "num_subdomains": rng.integers(0, 2, n_samples),
        "has_ip_address": rng.choice([0, 1], p=[0.97, 0.03], size=n_samples),
        "uses_https": rng.choice([0, 1], p=[0.25, 0.75], size=n_samples),
        "has_suspicious_keyword": rng.choice([0, 1], p=[0.88, 0.12], size=n_samples),
    })


def run_drift_scenario(
    scenario_name: str,
    baseline_data: pd.DataFrame,
    window_size: int | None = None,
    total_windows: int = 15,
    drift_start_window: int = 6,
    drift_end_window: int = 10,
    recurrence_period: int = 3,
    psi_feature_threshold: float | None = None,
    drift_score_threshold: float | None = None,
    aggregation_method: str | None = None,
    random_seed: int | None = None,
    *,
    config: DriftConfig | Mapping[str, Any] | str | Path | None = None,
) -> dict[str, Any]:
    """
    Execute a single controlled synthetic drift scenario over streaming windows.
    """
    cfg = load_drift_config(
        config,
        overrides={
            "window_size": window_size,
            "psi_feature_threshold": psi_feature_threshold,
            "drift_score_threshold": drift_score_threshold,
            "aggregation_method": aggregation_method,
            "random_seed": random_seed,
        },
    )

    total_samples = cfg.window_size * total_windows
    required_rows = total_samples + cfg.window_size
    if len(baseline_data) < required_rows:
        raise ValueError(
            f"baseline_data has {len(baseline_data)} rows, need at least {required_rows} "
            f"(1 reference window + {total_windows} stream windows)."
        )

    # Reference data for PSI comparison (W0: first window_size samples)
    reference_data = baseline_data.iloc[: cfg.window_size].copy()
    stream_source = baseline_data.iloc[cfg.window_size : required_rows].copy()

    # Determine stream generation settings per scenario
    if scenario_name == "stable":
        drift_type = "none"
    elif scenario_name == "sudden":
        drift_type = "sudden"
    elif scenario_name == "gradual":
        drift_type = "gradual"
    elif scenario_name == "recurring":
        drift_type = "recurring"
    else:
        raise ValueError(f"Unknown scenario_name: {scenario_name}")

    stream_iter = generate_stream(
        data=stream_source,
        window_size=cfg.window_size,
        drift_type=drift_type,
        drift_start_window=drift_start_window,
        drift_end_window=drift_end_window,
        recurrence_period=recurrence_period,
        random_seed=cfg.random_seed,
        config=cfg,
    )

    window_records = []
    for window_dict in stream_iter:
        w_id = window_dict["window_id"]
        w_data = window_dict["data"]

        drift_result = detect_drift(
            reference_data=reference_data,
            current_window=w_data,
            window_id=w_id,
            config=cfg,
        )

        record = {
            "window_id": w_id,
            "ground_truth_status": window_dict.get("drift_status", "stable"),
            "shift_ratio": window_dict.get("shift_ratio", 0.0),
            "drift_detected": drift_result["drift_detected"],
            "drift_score": drift_result["drift_score"],
            "mean_psi": drift_result["mean_psi"],
            "max_psi": drift_result["max_psi"],
            "shifted_features": drift_result["shifted_features"],
            "num_shifted_features": len(drift_result["shifted_features"]),
            "feature_psi": drift_result["feature_psi"],
        }
        window_records.append(record)

    effective_onset = (
        None
        if scenario_name == "stable"
        else (recurrence_period + 1 if scenario_name == "recurring" else drift_start_window)
    )

    return {
        "scenario": scenario_name,
        "experiment_paradigm": "synthetic_covariate_shift",
        "drift_type": drift_type,
        "window_size": cfg.window_size,
        "total_windows": total_windows,
        "drift_start_window": effective_onset,
        "drift_end_window": drift_end_window,
        "recurrence_period": recurrence_period,
        "thresholds": {
            "psi_feature_threshold": cfg.psi_feature_threshold,
            "drift_score_threshold": cfg.drift_score_threshold,
        },
        "windows": window_records,
    }


def run_all_scenarios(
    baseline_data: pd.DataFrame | None = None,
    output_dir: str = "evaluation/results",
    random_seed: int | None = None,
    window_size: int | None = None,
    total_windows: int = 15,
    *,
    config: DriftConfig | Mapping[str, Any] | str | Path | None = None,
) -> dict[str, Any]:
    """
    Run all 4 controlled drift scenarios and persist trajectory output.
    """
    cfg = load_drift_config(
        config,
        overrides={"window_size": window_size, "random_seed": random_seed},
    )
    if baseline_data is None:
        needed_rows = cfg.window_size * (total_windows + 2)
        baseline_data = generate_baseline_dataset(n_samples=max(10000, needed_rows), seed=cfg.random_seed)

    scenarios = ["stable", "sudden", "gradual", "recurring"]
    all_results = {}

    for sc in scenarios:
        res = run_drift_scenario(
            scenario_name=sc,
            baseline_data=baseline_data,
            window_size=cfg.window_size,
            total_windows=total_windows,
            drift_start_window=6,
            drift_end_window=10,
            recurrence_period=3,
            random_seed=cfg.random_seed,
            config=cfg,
        )
        all_results[sc] = res

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    json_path = out_path / "drift_simulation_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print(f"Simulation completed for {len(scenarios)} scenarios.")
    print(f"Results saved to: {json_path}")
    return all_results


def main():
    cfg = load_drift_config()
    parser = argparse.ArgumentParser(
        description="Run controlled feature drift simulations for Adaptive Phishing Detection."
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default="all",
        choices=["all", "stable", "sudden", "gradual", "recurring"],
        help="Specific scenario to execute or 'all'.",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=cfg.window_size,
        help="Number of samples per stream window (defaults to config.yaml).",
    )
    parser.add_argument(
        "--total-windows",
        type=int,
        default=15,
        help="Total number of stream windows to evaluate.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=cfg.random_seed,
        help="Random seed for reproducibility (defaults to config.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="evaluation/results",
        help="Directory to save simulation results.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to YAML configuration file.",
    )

    args = parser.parse_args()

    if args.scenario == "all":
        run_all_scenarios(
            output_dir=args.output_dir,
            random_seed=args.seed,
            window_size=args.window_size,
            total_windows=args.total_windows,
            config=args.config,
        )
    else:
        needed_rows = args.window_size * (args.total_windows + 2)
        data = generate_baseline_dataset(n_samples=max(10000, needed_rows), seed=args.seed)
        res = run_drift_scenario(
            scenario_name=args.scenario,
            baseline_data=data,
            window_size=args.window_size,
            total_windows=args.total_windows,
            random_seed=args.seed,
            config=args.config,
        )
        out_path = Path(args.output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        json_path = out_path / f"drift_simulation_{args.scenario}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({args.scenario: res}, f, indent=2)
        print(f"Scenario '{args.scenario}' completed. Saved to {json_path}")


if __name__ == "__main__":
    main()
