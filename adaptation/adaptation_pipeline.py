
from adaptation.sample_selector import select_samples
from adaptation.adversarial_generator import generate_obfuscated_samples
from adaptation.replay_buffer import ReplayBuffer
from adaptation.model_updater import update_model


class AdaptationPipeline:
    """Coordinate sample selection, replay, and model adaptation."""

    def __init__(self, buffer_capacity=1000, trainer=None):
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)
        self.trainer = trainer
        self.model = None

    def run_adaptation(self, drift_event, window_data, predict_proba=None):
        """
        Expected window_data:
        {
            "window_id": 7,
            "urls": [
                {"url": "https://example.com"}
            ],
            "labels": None
        }

        URLs may also include label and label_verified fields.
        """
        window_id = window_data.get("window_id")

        if not drift_event or not drift_event.get("drift_detected", False):
            return {
                "adaptation_triggered": False,
                "adaptation_success": False,
                "window_id": window_id,
                "reason": "No drift detected",
            }

        urls = window_data.get("urls", [])

        if not isinstance(urls, list):
            raise ValueError("window_data['urls'] must be a list")

        selected = select_samples(urls, predict_proba=predict_proba)

        
        # Retrieve historical replay samples before adding this window.
        replay_samples = self.replay_buffer.get_samples()

        # Generate variants for robustness testing.
        variants = generate_obfuscated_samples(selected)

        result = update_model(
        new_samples=selected,
        replay_samples=replay_samples,
        model=self.model,
        trainer=self.trainer,
        )

# Add current verified samples after the update attempt.
# This prevents them from being counted as historical replay.
self.replay_buffer.add_samples(selected)


        if result["success"]:
            self.model = result["model"]

        return {
            "adaptation_triggered": True,
            "adaptation_success": result["success"],
            "window_id": window_id,
            "new_samples_used": result["new_samples_used"],
            "replay_samples_used": result["replay_samples_used"],
            "generated_variants": len(variants),
            "reason": result["reason"],
        }


def run_adaptation(drift_event, window_data, pipeline=None, predict_proba=None):
    """Convenient entry point for integration with the main pipeline."""
    if pipeline is None:
        pipeline = AdaptationPipeline()

    return pipeline.run_adaptation(
        drift_event=drift_event,
        window_data=window_data,
        predict_proba=predict_proba,
    )
