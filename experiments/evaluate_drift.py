"""
Drift Evaluation and Visualization Benchmark Script.

Executes quantitative evaluations of PSI-based drift detection:
- Scenario metrics: Detection Rate (TPR), False Alarm Rate (FAR), Detection Delay, F1 Score
- Threshold sensitivity analysis: grid sweep over psi_feature_threshold and drift_score_threshold
- Visualization generation:
  1. drift_trajectory_comparison.png (4-scenario trajectory comparison)
  2. feature_psi_heatmap.png (per-feature PSI evolution over windows)
  3. threshold_sensitivity.png (trade-off curves for FAR, Detection Rate, and Delay)
- Result exports: JSON and CSV metric summaries
"""

from collections.abc import Mapping
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _import_matplotlib_pyplot():
    """Lazily import matplotlib.pyplot with Agg backend and an actionable error message."""
    try:
        import matplotlib
        matplotlib.use("Agg")  # Non-interactive backend for headless execution
        import matplotlib.pyplot as plt
        return plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required to run visualizations in experiments/evaluate_drift.py. "
            "Install dependencies via: pip install -r requirements.txt"
        ) from exc

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drift.config import DriftConfig, load_drift_config
from drift.drift_detector import FEATURE_COLUMNS
from drift.stream_generator import generate_stream
from evaluation.metrics import calculate_drift_metrics, sweep_threshold_sensitivity
from experiments.simulate_drift import (
    generate_baseline_dataset,
    run_drift_scenario,
)


def evaluate_and_visualize(
    output_dir: str = "evaluation/results",
    seed: int | None = None,
    window_size: int | None = None,
    total_windows: int = 15,
    *,
    config: DriftConfig | Mapping[str, Any] | str | Path | None = None,
) -> dict[str, Any]:
    """
    Run full synthetic drift evaluation pipeline, generate charts, and save summaries.
    """
    plt = _import_matplotlib_pyplot()
    cfg = load_drift_config(
        config,
        overrides={"window_size": window_size, "random_seed": seed},
    )
    effective_seed = cfg.random_seed
    effective_window_size = cfg.window_size

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("MEMBER 2: DRIFT DETECTION BENCHMARK & EVALUATION (SYNTHETIC COVARIATE SHIFT)")
    print("=" * 70)

    # 1. Generate baseline data and execute scenarios
    needed_rows = effective_window_size * (total_windows + 2)
    baseline_data = generate_baseline_dataset(n_samples=max(10000, needed_rows), seed=effective_seed)

    scenarios = ["stable", "sudden", "gradual", "recurring"]
    scenario_runs: dict[str, dict[str, Any]] = {}
    scenario_metrics: dict[str, dict[str, Any]] = {}

    for sc in scenarios:
        print(f"[*] Running scenario: {sc.upper()}...")
        run_res = run_drift_scenario(
            scenario_name=sc,
            baseline_data=baseline_data,
            window_size=effective_window_size,
            total_windows=total_windows,
            drift_start_window=6,
            drift_end_window=10,
            recurrence_period=3,
            random_seed=effective_seed,
            config=cfg,
        )
        scenario_runs[sc] = run_res

        metrics = calculate_drift_metrics(
            window_records=run_res["windows"],
            drift_start_window=run_res["drift_start_window"] if sc != "stable" else None,
        )
        scenario_metrics[sc] = metrics

    # 2. Print Summary Table
    print("\n" + "=" * 70)
    print(f"{'Scenario':<12} | {'Det Rate':<10} | {'FAR':<8} | {'Delay':<8} | {'Precision':<10} | {'F1':<6}")
    print("-" * 70)
    for sc in scenarios:
        m = scenario_metrics[sc]
        delay_str = str(m['detection_delay']) if m['detection_delay'] is not None else "N/A"
        det_str = f"{m['detection_rate']:<10.4f}" if m['detection_rate'] is not None else f"{'N/A':<10}"
        far_str = f"{m['false_alarm_rate']:<8.4f}" if m['false_alarm_rate'] is not None else f"{'N/A':<8}"
        prec_str = f"{m['precision']:<10.4f}" if m['precision'] is not None else f"{'N/A':<10}"
        f1_str = f"{m['f1_score']:<6.4f}" if m['f1_score'] is not None else f"{'N/A':<6}"
        print(
            f"{sc.capitalize():<12} | "
            f"{det_str} | "
            f"{far_str} | "
            f"{delay_str:<8} | "
            f"{prec_str} | "
            f"{f1_str}"
        )
    print("=" * 70)

    # 3. Generate Visualization 1: 4-Scenario Trajectory Comparison
    print("\n[*] Generating Figure 1: Drift Trajectory Comparison...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
    axes_flat = axes.flatten()

    scenario_titles = {
        "stable": "Scenario 1: Stable Stream (Baseline)",
        "sudden": "Scenario 2: Sudden Tactical Shift (Onset W=6)",
        "gradual": "Scenario 3: Gradual Campaign Rollout (Ramp W=6..10)",
        "recurring": "Scenario 4: Recurring Seasonal Campaigns (Period=3)",
    }

    for idx, sc in enumerate(scenarios):
        ax = axes_flat[idx]
        run_data = scenario_runs[sc]
        windows = run_data["windows"]

        x = [w["window_id"] for w in windows]
        drift_scores = [w["drift_score"] for w in windows]
        mean_psi = [w["mean_psi"] for w in windows]
        detected = [w["drift_detected"] for w in windows]

        # Plot curves
        ax.plot(x, drift_scores, marker="o", linewidth=2, color="#1f77b4", label="Aggregate Drift Score")
        ax.plot(x, mean_psi, linestyle="--", linewidth=1.5, color="#2ca02c", label="Mean Feature PSI")

        # Threshold reference line
        ax.axhline(
            cfg.drift_score_threshold,
            color="#d62728",
            linestyle=":",
            linewidth=2,
            label=f"Drift Threshold ({cfg.drift_score_threshold})",
        )

        # Highlight detection alerts
        alert_x = [x[i] for i in range(len(x)) if detected[i]]
        alert_y = [drift_scores[i] for i in range(len(x)) if detected[i]]
        if alert_x:
            ax.scatter(alert_x, alert_y, color="#d62728", s=90, zorder=5, marker="^", label="Drift Triggered")

        # Highlight ground truth drift region
        if sc in {"sudden", "gradual"}:
            ax.axvspan(6, total_windows, color="#ffbb78", alpha=0.25, label="Drift Active Phase")
        elif sc == "recurring":
            # Highlight recurring windows
            for start_w in [4, 10]:
                ax.axvspan(start_w, start_w + 2, color="#ffbb78", alpha=0.25)

        ax.set_title(scenario_titles[sc], fontsize=12, fontweight="bold")
        ax.set_ylabel("Score / PSI", fontsize=10)
        ax.set_xlabel("Window ID", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(loc="upper left", fontsize=8)

    plt.tight_layout()
    fig1_path = out_path / "drift_trajectory_comparison.png"
    plt.savefig(fig1_path, dpi=300)
    plt.close()
    print(f"    Saved: {fig1_path}")

    # 4. Generate Visualization 2: Per-Feature PSI Heatmap
    print("[*] Generating Figure 2: Per-Feature PSI Heatmap (Sudden Shift)...")
    sudden_windows = scenario_runs["sudden"]["windows"]
    feature_matrix = []
    features_monitored = list(cfg.monitored_features)

    for feat in features_monitored:
        row = [w["feature_psi"].get(feat, 0.0) for w in sudden_windows]
        feature_matrix.append(row)

    feature_matrix = np.array(feature_matrix)

    plt.figure(figsize=(12, 8))
    im = plt.imshow(feature_matrix, cmap="YlOrRd", aspect="auto", vmin=0.0, vmax=max(1.0, float(feature_matrix.max())))
    cbar = plt.colorbar(im)
    cbar.set_label("Feature PSI Score", rotation=270, labelpad=15, fontsize=10)

    plt.xticks(ticks=range(len(sudden_windows)), labels=[f"W{w['window_id']}" for w in sudden_windows])
    plt.yticks(ticks=range(len(features_monitored)), labels=features_monitored, fontsize=9)
    plt.axvline(x=4.5, color="blue", linestyle="--", linewidth=2, label="Drift Onset (W=6)")

    # Overlay numeric annotations on top cells
    for i in range(len(features_monitored)):
        for j in range(len(sudden_windows)):
            val = feature_matrix[i, j]
            if val >= 0.20:
                plt.text(j, i, f"{val:.2f}", ha="center", va="center", color="white" if val > 0.6 else "black", fontsize=7, fontweight="bold")

    plt.title("Per-Feature PSI Evolution Across Windows (Sudden Drift Scenario)", fontsize=13, fontweight="bold")
    plt.xlabel("Streaming Window", fontsize=11)
    plt.ylabel("Monitored Lexical Feature", fontsize=11)
    plt.legend(loc="upper left")
    plt.tight_layout()
    fig2_path = out_path / "feature_psi_heatmap.png"
    plt.savefig(fig2_path, dpi=300)
    plt.close()
    print(f"    Saved: {fig2_path}")

    # 5. Threshold Sensitivity Analysis
    print("[*] Running Threshold Sensitivity Analysis Grid Sweep...")
    ref_slice = baseline_data.iloc[:effective_window_size].copy()
    stream_slice = baseline_data.iloc[
        effective_window_size : effective_window_size * (total_windows + 1)
    ].copy()

    psi_thresholds = [
        0.10, 0.15, 0.20, 0.25, 0.30,
        0.40, 0.50, 0.75, 1.00, 2.00
    ]

    drift_thresholds = [
        0.10, 0.15, 0.20, 0.25, 0.30,
        0.35, 0.40, 0.45, 0.50, 0.55,
        0.60, 0.75
    ]

    shift_magnitudes = [0.5, 0.75, 1.0, 1.5, 2.0]

    magnitude_results = []

    print("[*] Running Drift Magnitude Sensitivity Analysis...")

    for magnitude in shift_magnitudes:
        print(f"    Testing shift magnitude: {magnitude}")

        test_stream = list(
            generate_stream(
                data=stream_slice,
                window_size=effective_window_size,
                drift_type="sudden",
                drift_start_window=6,
                shift_magnitude=magnitude,
                random_seed=effective_seed,
                config=cfg,
            )
        )

        results = sweep_threshold_sensitivity(
            reference_data=ref_slice,
            stream_windows=test_stream,
            psi_thresholds=psi_thresholds,
            drift_thresholds=drift_thresholds,
            drift_start_window=6,
            config=cfg,
        )

        for result in results:
            result["shift_magnitude"] = magnitude
            magnitude_results.append(result)
        # Run the original threshold sensitivity experiment
    test_stream = list(
        generate_stream(
            data=stream_slice,
            window_size=effective_window_size,
            drift_type="sudden",
            drift_start_window=6,
            random_seed=effective_seed,
            config=cfg,
        )
    )

    sensitivity_results = sweep_threshold_sensitivity(
        reference_data=ref_slice,
        stream_windows=test_stream,
        psi_thresholds=psi_thresholds,
        drift_thresholds=drift_thresholds,
        drift_start_window=6,
        config=cfg,
    )

    sens_df = pd.DataFrame(sensitivity_results)

    sensitivity_path = out_path / "threshold_sensitivity_results.csv"
    sens_df.to_csv(sensitivity_path, index=False)

    print(f"    Saved: {sensitivity_path}")
    magnitude_df = pd.DataFrame(magnitude_results)

    magnitude_path = os.path.join(
        output_dir,
        "drift_magnitude_sensitivity.csv"
    )

    magnitude_df.to_csv(magnitude_path, index=False)

    print(f"    Saved: {magnitude_path}")

    # 6. Generate Visualization 3: Sensitivity Trade-Off Curves
    print("[*] Generating Figure 3: Threshold Sensitivity Trade-Offs...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Curve A: Detection Rate vs False Alarm Rate across psi thresholds for standard drift threshold=0.25
    subset_025 = sens_df[sens_df["drift_score_threshold"] == 0.25]
    ax1.plot(
        subset_025["psi_feature_threshold"],
        subset_025["detection_rate"],
        marker="o",
        label="Detection Rate (TPR)",
        color="#2ca02c",
        linewidth=2,
    )
    ax1.plot(
        subset_025["psi_feature_threshold"],
        subset_025["false_alarm_rate"],
        marker="s",
        label="False Alarm Rate (FAR)",
        color="#d62728",
        linewidth=2,
    )
    ax1.plot(
        subset_025["psi_feature_threshold"],
        subset_025["f1_score"],
        marker="^",
        label="F1 Score",
        color="#1f77b4",
        linestyle="--",
    )
    ax1.set_title("Performance vs PSI Feature Threshold (Drift Thresh = 0.25)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("PSI Feature Threshold (tau_feature)", fontsize=10)
    ax1.set_ylabel("Metric Rate", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="best")

    # Curve B: Detection Delay vs Aggregate Drift Score Threshold for standard psi threshold=0.20
    subset_psi_020 = sens_df[sens_df["psi_feature_threshold"] == 0.20]
    delays = [d if d is not None else 10 for d in subset_psi_020["detection_delay"]]
    ax2.plot(
        subset_psi_020["drift_score_threshold"],
        delays,
        marker="d",
        color="#9467bd",
        linewidth=2,
        label="Detection Delay (Windows)",
    )
    ax2.set_title("Detection Delay vs Aggregate Drift Threshold (PSI Thresh = 0.20)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Aggregate Drift Score Threshold (tau_drift)", fontsize=10)
    ax2.set_ylabel("Detection Delay (Windows Elapsed)", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="best")

    plt.tight_layout()
    fig3_path = out_path / "threshold_sensitivity.png"
    plt.savefig(fig3_path, dpi=300)
    plt.close()
    print(f"    Saved: {fig3_path}")

    # 7. Persist metrics summaries
    summary_path = out_path / "drift_evaluation_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(scenario_metrics, f, indent=2)
    print(f"    Saved: {summary_path}")

    # Export scenario summary CSV
    summary_rows = []
    for sc, m in scenario_metrics.items():
        row = {"scenario": sc}
        row.update({k: (v if v is not None else "N/A") for k, v in m.items() if not isinstance(v, (dict, list))})
        summary_rows.append(row)
    summary_csv_path = out_path / "drift_evaluation_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_csv_path, index=False)
    print(f"    Saved: {summary_csv_path}")

    print("\n[+] Benchmark completed successfully.")
    return {
        "scenario_metrics": scenario_metrics,
        "sensitivity_results": sensitivity_results,
    }


if __name__ == "__main__":
    evaluate_and_visualize()
