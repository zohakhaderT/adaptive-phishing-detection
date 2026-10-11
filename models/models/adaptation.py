
import time


def run_adaptation(
    drift_event,
    window_data,
    pipeline,
    predict_proba=None,
):
    """
    Safely handle a drift event.

    Do not update the model unless verified labels
    and a validated retraining strategy are available.
    """
    start_time = time.time()

    drift_detected = drift_event.get(
        "drift_detected",
        drift_event.get("drift", False),
    )

    current_version = getattr(
        pipeline, "model_version", "baseline"
    )

    if not drift_detected:
        return {
            "updated": False,
            "model": pipeline,
            "model_version": current_version,
            "samples_used": 0,
            "adaptation_seconds": round(
                time.time() - start_time, 6
            ),
        }

    labels = (
        window_data.get("labels")
        if isinstance(window_data, dict)
        else None
    )

    # Never treat model predictions as verified labels.
    if labels is None:
        return {
            "updated": False,
            "model": pipeline,
            "model_version": current_version,
            "samples_used": 0,
            "adaptation_seconds": round(
                time.time() - start_time, 6
            ),
        }

    # Retraining will be added after the team agrees
    # on label verification, replay, and validation rules.
    return {
        "updated": False,
        "model": pipeline,
        "model_version": current_version,
        "samples_used": 0,
        "adaptation_seconds": round(
            time.time() - start_time, 6
        ),
    }
