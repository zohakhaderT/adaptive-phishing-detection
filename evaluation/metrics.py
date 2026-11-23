"""
Evaluation Metrics Module for Drift Detection in Adaptive Phishing Systems.

Provides quantitative performance metrics for feature drift detectors:
- Detection Rate (True Positive Rate / Recall)
- False Alarm Rate (False Positive Rate)
- Detection Delay (Latency in stream windows from drift onset to first alert)
- Precision & F1 Score for drift alert events
- Per-feature PSI trajectory summary
- Parameter sensitivity grid sweep
"""

from typing import Any
import numpy as np
import pandas as pd


def calculate_drift_metrics(
    window_records: list[dict[str, Any]],
    drift_start_window: int | None = None,
) -> dict[str, Any]:
    """
    Calculate quantitative evaluation metrics for a stream drift detection run.

    Parameters
    ----------
    window_records : list[dict[str, Any]]
        List of window dictionaries containing at least:
        - window_id: int
        - ground_truth_status: str ("stable", "transitioning", "drifted")
        - drift_detected: bool
        - drift_score: float
        - feature_psi: dict[str, float]
    drift_start_window : int | None, default=None
        Window ID where distribution shift begins. If None, inferred from records.

    Returns
    -------
    dict[str, Any]
        Performance metrics dictionary.
    """
    if not window_records:
        raise ValueError("window_records must not be empty.")

    tp = 0
    fp = 0
    tn = 0
    fn = 0

    first_alert_window: int | None = None
    all_feature_psi: dict[str, list[float]] = {}
    drift_scores_stable: list[float] = []
    drift_scores_drifted: list[float] = []

    # Infer drift_start_window if not passed explicitly
    if drift_start_window is None:
        for r in window_records:
            if r.get("ground_truth_status") in {"drifted", "transitioning"}:
                drift_start_window = r["window_id"]
                break

    for r in window_records:
        w_id = r["window_id"]
        status = r.get("ground_truth_status", "stable")
        detected = bool(r.get("drift_detected", False))
        score = float(r.get("drift_score", 0.0))

        # Track per-feature PSI values
        for feat, psi_val in r.get("feature_psi", {}).items():
            all_feature_psi.setdefault(feat, []).append(float(psi_val))

        is_drifted_window = status in {"drifted", "transitioning"}

        if is_drifted_window:
            drift_scores_drifted.append(score)
            if detected:
                tp += 1
                if first_alert_window is None:
                    first_alert_window = w_id
            else:
                fn += 1
        else:
            drift_scores_stable.append(score)
            if detected:
                fp += 1
            else:
                tn += 1

    total_drifted = tp + fn
    total_stable = fp + tn

    detection_rate = (tp / total_drifted) if total_drifted > 0 else 0.0
    false_alarm_rate = (fp / total_stable) if total_stable > 0 else 0.0
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1 = (2 * precision * detection_rate / (precision + detection_rate)) if (precision + detection_rate) > 0 else 0.0

    # Detection delay: windows elapsed between drift onset and first true detection
    detection_delay: int | None = None
    if drift_start_window is not None and first_alert_window is not None:
        detection_delay = max(0, first_alert_window - drift_start_window)

    # Per-feature PSI summary
    per_feature_summary = {}
    for feat, scores in all_feature_psi.items():
        per_feature_summary[feat] = {
            "mean_psi": round(float(np.mean(scores)), 4),
            "max_psi": round(float(np.max(scores)), 4),
            "min_psi": round(float(np.min(scores)), 4),
        }

    return {
        "total_windows": len(window_records),
        "stable_windows": total_stable,
        "drifted_windows": total_drifted,
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "detection_rate": round(detection_rate, 4),
        "false_alarm_rate": round(false_alarm_rate, 4),
        "precision": round(precision, 4),
        "f1_score": round(f1, 4),
        "detection_delay": detection_delay,
        "first_alert_window": first_alert_window,
        "drift_start_window": drift_start_window,
        "mean_drift_score_stable": round(float(np.mean(drift_scores_stable)), 4) if drift_scores_stable else 0.0,
        "mean_drift_score_drifted": round(float(np.mean(drift_scores_drifted)), 4) if drift_scores_drifted else 0.0,
        "per_feature_summary": per_feature_summary,
    }


def sweep_threshold_sensitivity(
    reference_data: pd.DataFrame,
    stream_windows: list[dict[str, Any]],
    psi_thresholds: list[float] | None = None,
    drift_thresholds: list[float] | None = None,
    drift_start_window: int = 6,
) -> list[dict[str, Any]]:
    """
    Evaluate detector sensitivity across a grid of PSI and aggregate thresholds.

    Parameters
    ----------
    reference_data : pd.DataFrame
        Baseline reference dataset.
    stream_windows : list[dict[str, Any]]
        List of generated window dictionaries with 'window_id', 'data', and 'drift_status'.
    psi_thresholds : list[float] | None, default=None
        List of per-feature PSI thresholds to evaluate.
    drift_thresholds : list[float] | None, default=None
        List of aggregate drift score thresholds to evaluate.
    drift_start_window : int, default=6
        Window ID where distribution shift begins.

    Returns
    -------
    list[dict[str, Any]]
        List of metric summaries for each threshold combination.
    """
    from drift.drift_detector import detect_drift

    if psi_thresholds is None:
        psi_thresholds = [0.10, 0.15, 0.20, 0.25, 0.30]
    if drift_thresholds is None:
        drift_thresholds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]

    results = []

    for psi_th in psi_thresholds:
        for drift_th in drift_thresholds:
            records = []
            for w in stream_windows:
                res = detect_drift(
                    reference_data=reference_data,
                    current_window=w["data"],
                    window_id=w["window_id"],
                    psi_feature_threshold=psi_th,
                    drift_score_threshold=drift_th,
                )
                records.append({
                    "window_id": w["window_id"],
                    "ground_truth_status": w.get("drift_status", "stable"),
                    "drift_detected": res["drift_detected"],
                    "drift_score": res["drift_score"],
                    "feature_psi": res["feature_psi"],
                })

            metrics = calculate_drift_metrics(
                window_records=records,
                drift_start_window=drift_start_window,
            )

            results.append({
                "psi_feature_threshold": psi_th,
                "drift_score_threshold": drift_th,
                "detection_rate": metrics["detection_rate"],
                "false_alarm_rate": metrics["false_alarm_rate"],
                "detection_delay": metrics["detection_delay"],
                "f1_score": metrics["f1_score"],
                "precision": metrics["precision"],
            })

    return results
