import time

from adaptation.sample_selector import select_samples
from adaptation.adversarial_generator import generate_obfuscated_samples
from adaptation.replay_buffer import ReplayBuffer
from adaptation.model_updater import update_model


class AdaptationPipeline:
    """Coordinate adaptation for a drift-affected URL window."""

    def __init__(
        self,
        buffer_capacity=1000,
        trainer=None,
        model_version="v1",
    ):
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)
        self.trainer = trainer
        self.model_version = model_version

    def run_adaptation(
        self,
        drift_event,
        window_data,
        model=None,
        predict_proba=None,
    ):
        start_time = time.perf_counter()
        window_id = window_data.get("window_id")

        # Support both teammates' drift-event formats.
        drift_detected = drift_event.get(
            "drift_detected",
            drift_event.get("drift", False),
        )

        if not drift_detected:
            return self._result(
                model=model,
                updated=False,
                samples_used=0,
                start_time=start_time,
                window_id=window_id,
                reason="No drift detected",
            )

        urls = window_data.get("urls", [])
        features = window_data.get("features")

        if not isinstance(urls, list):
            raise ValueError("window_data['urls'] must be a list")

        if features is not None and len(features) != len(urls):
            raise ValueError(
                "Number of URLs must match number of feature rows"
            )

        # Select unique URLs and, when compatible probabilities are
        # provided, prioritize uncertain predictions.
        selected = select_samples(
            [{"url": url} for url in urls],
            predict_proba=predict_proba,
        )

        # Read historical samples before adding current-window samples.
        replay_samples = self.replay_buffer.get_samples()

        # Generate variants for robustness experiments only.
        # Do not train on variants without independently verified labels.
        variants = generate_obfuscated_samples(selected)

        labeled_samples = window_data.get("labeled_samples", [])

        update = update_model(
            new_samples=labeled_samples,
            replay_samples=replay_samples,
            model=model,
            trainer=self.trainer,
        )

        if update["success"]:
            model = update["model"]
            self.model_version = self._next_version(
                self.model_version
            )

        # ReplayBuffer is expected to reject samples without verified
        # labels, according to its existing validation rules.
        self.replay_buffer.add_samples(labeled_samples)

        return {
            "updated": update["success"],
            "model": model,
            "model_version": self.model_version,
            "samples_used": (
                update["new_samples_used"]
                + update["replay_samples_used"]
            ),
            "adaptation_seconds": (
                time.perf_counter() - start_time
            ),
            "window_id": window_id,
            "drift_score": drift_event.get(
                "drift_score",
                drift_event.get("score"),
            ),
            "generated_variants": len(variants),
            "reason": update["reason"],
        }

    @staticmethod
    def _next_version(version):
        if version.startswith("v") and version[1:].isdigit():
            return f"v{int(version[1:]) + 1}"
        return f"{version}_updated"

    def _result(
        self,
        model,
        updated,
        samples_used,
        start_time,
        window_id,
        reason=None,
    ):
        return {
            "updated": updated,
            "model": model,
            "model_version": self.model_version,
            "samples_used": samples_used,
            "adaptation_seconds": (
                time.perf_counter() - start_time
            ),
            "window_id": window_id,
            "reason": reason,
        }


# Keep one adapter instance for repeated calls in this Python process.
_default_adapter = AdaptationPipeline()


def run_adaptation(
    drift_event,
    window_data,
    pipeline=None,
    predict_proba=None,
):
    """
    Public entry point for main_pipeline.py.

    `pipeline` is the current model object, as agreed with Person 4.
    """
    return _default_adapter.run_adaptation(
        drift_event=drift_event,
        window_data=window_data,
        model=pipeline,
        predict_proba=predict_proba,
    )
