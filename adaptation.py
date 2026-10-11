
import time


def run_adaptation(
    drift_event,
    window_data,
    pipeline,
    predict_proba=None,
):
    """Safely handle a drift event without unverified retraining."""
    start_time = time.time()

    drift_detected = drift_event.get(
        "drift_detected",
        drift_event.get("drift", False),
    )

    current_version = getattr(pipeline, "model_version", "baseline")

    labels = (
        window_data.get("labels")
        if isinstance(window_data, dict)
        else None
    )

    # Keep the current model if there is no drift or no verified labels.
    if not drift_detected or labels is None:
        return {
            "updated": False,
            "model": pipeline,
            "model_version": current_version,
            "samples_used": 0,
            "adaptation_seconds": round(time.time() - start_time, 6),
        }

    # Retraining will be added after validation rules are agreed.
    return {
        "updated": False,
        "model": pipeline,
        "model_version": current_version,
        "samples_used": 0,
        "adaptation_seconds": round(time.time() - start_time, 6),
    }
