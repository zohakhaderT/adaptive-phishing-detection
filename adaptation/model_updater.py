
def validate_training_samples(samples):
    """
    Keep only samples with verified binary labels.
    Expected sample format:
    {
        "url": "https://example.com",
        "label": 0,
        "label_verified": True
    }
    """
    valid_samples = []

    for sample in samples:
        if sample.get("label_verified") is not True:
            continue

        if sample.get("label") not in (0, 1):
            continue

        if not isinstance(sample.get("url"), str) or not sample["url"].strip():
            continue

        valid_samples.append(sample)

    return valid_samples


def update_model(new_samples, replay_samples, model=None, trainer=None):
    """
    Validate new and replay samples before requesting a model update.

    `trainer` must be supplied by the agreed model-training interface.
    This function does not train a model if no trainer is provided.
    """
    eligible_new = validate_training_samples(new_samples)
    eligible_replay = validate_training_samples(replay_samples)

    combined_samples = eligible_replay + eligible_new

    if not combined_samples:
        return {
            "success": False,
            "reason": "No verified labeled samples available",
            "new_samples_used": 0,
            "replay_samples_used": 0,
            "model": model,
        }

    if trainer is None:
        return {
            "success": False,
            "reason": "Model trainer interface has not been configured",
            "new_samples_used": len(eligible_new),
            "replay_samples_used": len(eligible_replay),
            "model": model,
        }

    try:
        updated_model = trainer(model, combined_samples)

        if updated_model is None:
            raise ValueError("Trainer returned no model")

        return {
            "success": True,
            "reason": "Model update completed",
            "new_samples_used": len(eligible_new),
            "replay_samples_used": len(eligible_replay),
            "model": updated_model,
        }

    except Exception as exc:
        return {
            "success": False,
            "reason": f"Model update failed: {exc}",
            "new_samples_used": 0,
            "replay_samples_used": 0,
            "model": model,
        }
