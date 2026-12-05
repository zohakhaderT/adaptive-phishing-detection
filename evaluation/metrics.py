<<<<<<< HEAD
"""
Evaluation Metrics Module for Drift Detection in Adaptive Phishing Systems.

Provides quantitative performance metrics for feature drift detectors:
- Detection Rate (True Positive Rate / Recall)
- False Alarm Rate (False Positive Rate)
- Detection Delay (Latency in stream windows from drift onset to first alert)
- Multi-episode recurring drift delay tracking and missed episode reporting
- Precision & F1 Score for drift alert events
- Per-feature PSI trajectory summary
- Parameter sensitivity grid sweep

Definition of Detection Delay:
------------------------------
Detection delay is defined as the number of streaming windows elapsed between
the ground-truth onset window of a drift episode (W_onset) and the first drift alert
triggered within that episode:
    Detection Delay = W_first_alert - W_onset  (where W_first_alert >= W_onset)
Alerts occurring prior to the onset of an episode (W_alert < W_onset) represent
false alarms occurring in stable windows; they are recorded as false positives
and do not satisfy detection for the upcoming episode.
"""

from typing import Any
import numpy as np
import pandas as pd


def calculate_drift_metrics(
    window_records: list[dict[str, Any]],
    drift_start_window: int | None = None,
    drift_episodes: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """
    Calculate quantitative evaluation metrics for a stream drift detection run,
    supporting multi-episode recurring drift and episode-aware delay tracking.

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
    drift_episodes : list[tuple[int, int]] | None, default=None
        Explicit list of (start_window, end_window) tuples for each drift episode.
        If None, contiguous episodes are inferred automatically from ground_truth_status.

    Returns
    -------
    dict[str, Any]
        Performance metrics dictionary including per-episode delay tracking.
    """
    if not window_records:
        raise ValueError("window_records must not be empty.")

    tp = 0
    fp = 0
    tn = 0
    fn = 0

    all_feature_psi: dict[str, list[float]] = {}
    drift_scores_stable: list[float] = []
    drift_scores_drifted: list[float] = []

    ordered_records = sorted(window_records, key=lambda r: int(r["window_id"]))
    drifted_statuses = {"drifted", "transitioning", "recurring"}

    # 1. Identify distinct contiguous drift episodes
    episodes_raw: list[tuple[int, int]] = []
    if drift_episodes is not None:
        episodes_raw = list(drift_episodes)
    else:
        in_drift = False
        start_w = None
        prev_w = None

        for r in ordered_records:
            w_id = int(r["window_id"])
            status = r.get("ground_truth_status", "stable")
            is_drifted = status in drifted_statuses

            if is_drifted and not in_drift:
                in_drift = True
                start_w = w_id
            elif not is_drifted and in_drift:
                in_drift = False
                episodes_raw.append((start_w, prev_w))
            prev_w = w_id

        if in_drift and start_w is not None and prev_w is not None:
            episodes_raw.append((start_w, prev_w))

        # Fallback: if no episodes inferred from status, use drift_start_window
        if not episodes_raw and drift_start_window is not None:
            max_w = max(int(r["window_id"]) for r in ordered_records)
            if drift_start_window <= max_w:
                episodes_raw.append((drift_start_window, max_w))

    # Infer primary drift_start_window if still None
    if drift_start_window is None and episodes_raw:
        drift_start_window = episodes_raw[0][0]

    # 2. Confusion matrix and score tracking
    for r in ordered_records:
        w_id = int(r["window_id"])
        status = r.get("ground_truth_status", "stable")
        detected = bool(r.get("drift_detected", False))
        score = float(r.get("drift_score", 0.0))

        for feat, psi_val in r.get("feature_psi", {}).items():
            all_feature_psi.setdefault(feat, []).append(float(psi_val))

        is_drifted_window = status in drifted_statuses

        if is_drifted_window:
            drift_scores_drifted.append(score)
            if detected:
                tp += 1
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

    # Detection Rate (Recall): undefined (None) if there are no ground-truth drifted windows
    detection_rate: float | None = (
        round(tp / total_drifted, 4) if total_drifted > 0 else None
    )

    # False Alarm Rate: 0.0 if no false alarms in stable regime, None if no stable windows exist
    false_alarm_rate: float | None = (
        round(fp / total_stable, 4) if total_stable > 0 else None
    )

    # Precision: undefined (None) if no positive alerts were predicted (tp + fp == 0)
    precision: float | None = (
        round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
    )

    # F1 Score: undefined (None) if either precision or recall is undefined
    f1_score: float | None = None
    if precision is not None and detection_rate is not None:
        if (precision + detection_rate) > 0:
            f1_score = round(2 * precision * detection_rate / (precision + detection_rate), 4)
        else:
            f1_score = 0.0

    # 3. Episode-aware detection delay and missed episode tracking
    episode_results: list[dict[str, Any]] = []
    episode_delays: list[int] = []
    missed_episodes: list[dict[str, Any]] = []

    for ep_idx, (ep_start, ep_end) in enumerate(episodes_raw, start=1):
        ep_alerts = [
            int(r["window_id"])
            for r in ordered_records
            if r.get("drift_detected", False) and ep_start <= int(r["window_id"]) <= ep_end
        ]
        if ep_alerts:
            first_alert = ep_alerts[0]
            delay = first_alert - ep_start
            episode_delays.append(delay)
            episode_results.append({
                "episode_id": ep_idx,
                "start_window": ep_start,
                "end_window": ep_end,
                "detected": True,
                "first_alert_window": first_alert,
                "detection_delay": delay,
                "total_alerts": len(ep_alerts),
            })
        else:
            missed_ep = {
                "episode_id": ep_idx,
                "start_window": ep_start,
                "end_window": ep_end,
            }
            missed_episodes.append(missed_ep)
            episode_results.append({
                "episode_id": ep_idx,
                "start_window": ep_start,
                "end_window": ep_end,
                "detected": False,
                "first_alert_window": None,
                "detection_delay": None,
                "total_alerts": 0,
            })

    mean_detection_delay = (
        round(float(np.mean(episode_delays)), 4) if episode_delays else None
    )
    # Scalar detection_delay for backward compatibility: delay of first detected episode
    scalar_delay = episode_delays[0] if episode_delays else None
    first_alert_window = episode_results[0]["first_alert_window"] if (episode_results and episode_results[0]["detected"]) else None

    # 4. Per-feature PSI summary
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
        "detection_rate": detection_rate,
        "false_alarm_rate": false_alarm_rate,
        "precision": precision,
        "f1_score": f1_score,
        "detection_delay": scalar_delay,
        "mean_detection_delay": mean_detection_delay,
        "first_alert_window": first_alert_window,
        "drift_start_window": drift_start_window,
        "episodes": episode_results,
        "episode_delays": episode_delays,
        "missed_episodes": missed_episodes,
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
    *,
    features: list[str] | None = None,
    aggregation_method: str | None = None,
    bins: int | None = None,
    epsilon: float | None = None,
    config: Any = None,
    drift_episodes: list[tuple[int, int]] | None = None,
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
                    features=features,
                    aggregation_method=aggregation_method,
                    bins=bins,
                    epsilon=epsilon,
                    config=config,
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
                drift_episodes=drift_episodes,
            )

            results.append({
                "psi_feature_threshold": psi_th,
                "drift_score_threshold": drift_th,
                "detection_rate": metrics["detection_rate"],
                "false_alarm_rate": metrics["false_alarm_rate"],
                "detection_delay": metrics["detection_delay"],
                "mean_detection_delay": metrics["mean_detection_delay"],
                "f1_score": metrics["f1_score"],
                "precision": metrics["precision"],
            })

    return results

# ===== Member 5 pipeline metrics (positive class = phishing) =====
def _safe(num, den):
    return float(num) / den if den else 0.0


def confusion(y_true, y_pred):
    t, p = np.asarray(y_true, bool), np.asarray(y_pred, bool)
    return {"tp": int((t & p).sum()), "fp": int((~t & p).sum()),
            "fn": int((t & ~p).sum()), "tn": int((~t & ~p).sum())}


def from_confusion(c):
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    precision, recall = _safe(tp, tp + fp), _safe(tp, tp + fn)
    f1 = _safe(2 * precision * recall, precision + recall)
    l_prec, l_rec = _safe(tn, tn + fn), _safe(tn, tn + fp)
    l_f1 = _safe(2 * l_prec * l_rec, l_prec + l_rec)
    return {"accuracy": _safe(tp + tn, tp + fp + fn + tn), "precision": precision,
            "recall": recall, "f1": f1, "macro_f1": (f1 + l_f1) / 2,
            "n": tp + fp + fn + tn}


def window_metrics(y_true, y_pred):
    c = confusion(y_true, y_pred)
    return {**c, **from_confusion(c)}


def overall(rows):
    total = {k: sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "tn")}
    return from_confusion(total)


def detection_delay(onset, detected_windows):
    """Windows between the drift onset and the first detection at or after it."""
    hits = [w for w in detected_windows if w >= onset]
    return (min(hits) - onset) if hits else None


def false_alarms(onset, detected_windows):
    return sum(1 for w in detected_windows if w < onset)


def recovery(f1_by_window, onset, last_k=3):
    """F1 at the end (mean of the last k windows) minus the worst F1 since the onset."""
    after = [f for w, f in sorted(f1_by_window.items()) if w >= onset]
    if len(after) < 2:
        return None
    return float(np.mean(after[-last_k:]) - min(after))
=======
# Offline evaluation metrics; oracle-label helpers must not enter adaptation training.

from typing import Any, Dict, Iterable

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score


def evaluate_pseudo_label_quality(
    pseudo_labels: Iterable[int],
    oracle_labels: Iterable[int],
) -> Dict[str, Any]:
    # Call only from an offline evaluation harness. Never pass oracle_labels to
    # AdaptationPipeline, ModelUpdater, or ReplayBuffer.
    predicted = np.asarray(list(pseudo_labels), dtype=int)
    oracle = np.asarray(list(oracle_labels), dtype=int)
    if predicted.ndim != 1 or oracle.ndim != 1 or len(predicted) != len(oracle):
        raise ValueError("pseudo_labels and oracle_labels must be 1-D arrays of equal length.")
    if len(oracle) == 0:
        raise ValueError("Cannot evaluate pseudo-label quality on an empty batch.")
    if not set(np.unique(predicted).tolist()).issubset({0, 1}):
        raise ValueError("pseudo_labels must contain only 0 and 1.")
    if not set(np.unique(oracle).tolist()).issubset({0, 1}):
        raise ValueError("oracle_labels must contain only 0 and 1.")
    if set(np.unique(oracle).tolist()) != {0, 1}:
        raise ValueError("oracle_labels must contain both classes for a balanced audit.")

    recalls = recall_score(oracle, predicted, labels=[0, 1], average=None, zero_division=0)
    return {
        "pseudo_label_accuracy": float(accuracy_score(oracle, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(oracle, predicted)),
        "macro_f1": float(f1_score(oracle, predicted, labels=[0, 1], average="macro", zero_division=0)),
        "correct_count": int(np.sum(predicted == oracle)),
        "sample_count": int(len(oracle)),
        "per_class_recall": {"legitimate": float(recalls[0]), "phishing": float(recalls[1])},
    }
>>>>>>> origin/member3-adaptation
