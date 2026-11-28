"""Adaptation pipeline coordinating drift-triggered model updates.

Orchestrates sample selection, label verification, controlled experimental transformations,
replay buffer synchronization, and retraining updates.

Enforces:
1. No adaptation without drift (drift_detected=False keeps model unchanged).
2. No adaptation without verified labels (unverified samples are queued, never trained on).
3. No label guessing or inference from uncertainty.
"""

from typing import Any, Dict, List, Optional
from .config import AdaptationConfig, DEFAULT_CONFIG
from .sample_selector import select_samples
from .verification import separate_verified_samples
from .adversarial_generator import generate_transformations
from .replay_buffer import ReplayBuffer
from .model_updater import ModelUpdater


class AdaptationPipeline:
    """End-to-end drift-triggered model adaptation pipeline."""

    def __init__(
        self,
        config: Optional[AdaptationConfig] = None,
        model_updater: Optional[ModelUpdater] = None,
        replay_buffer: Optional[ReplayBuffer] = None,
    ):
        """Initialize pipeline with configuration and components."""
        self.config = config or DEFAULT_CONFIG
        self.model_updater = model_updater or ModelUpdater(
            model_storage_dir=self.config.model_storage_dir
        )
        self.replay_buffer = replay_buffer or ReplayBuffer(
            capacity=self.config.replay_buffer_capacity,
            storage_path=self.config.replay_buffer_path,
        )
        self.unverified_review_queue: List[Dict[str, Any]] = []

    def run(
        self,
        samples: List[Dict[str, Any]],
        drift_detected: bool = False,
        enable_transformations: bool = False,
        window_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute the drift-aware adaptation cycle.

        Args:
            samples: List of incoming URL sample records.
            drift_detected: Boolean trigger from drift detector (Member 2).
            enable_transformations: Whether to generate offline experimental transformations.
            window_id: Optional stream window identifier.

        Returns:
            Dict[str, Any]: Comprehensive adaptation report.
        """
        # Step 1: Check drift signal. If no drift, model remains unchanged.
        if not drift_detected:
            return {
                "status": "skipped",
                "reason": "No concept drift detected.",
                "drift_detected": False,
                "incoming_count": len(samples),
                "selected_count": 0,
                "verified_count": 0,
                "unverified_count": 0,
                "replay_count": len(self.replay_buffer),
                "training_sample_count": 0,
                "updated": False,
                "model_version": self.model_updater.current_version,
            }

        # Step 2: Sample selection based on uncertainty and validity
        selected_samples = select_samples(
            samples,
            uncertainty_threshold=self.config.uncertainty_threshold,
            model=self.model_updater.model,
        )

        # Step 3: Separate verified from unverified samples
        verified_samples, unverified_samples = separate_verified_samples(selected_samples)

        # Keep unverified samples available in review queue (never guess labels)
        self.unverified_review_queue.extend(unverified_samples)

        # Step 4: Controlled experimental transformations (optional research feature)
        transformed_samples: List[Dict[str, Any]] = []
        if enable_transformations and verified_samples:
            # Generate offline transformations (marked with metadata)
            transformed_samples = generate_transformations(
                verified_samples,
                transformation_types=self.config.supported_transformations,
                assume_label_preservation=False,  # Unverified transformations by default
            )

        # Step 5: Update replay buffer with newly verified samples
        # Attach window_id for provenance
        for item in verified_samples:
            if window_id:
                item["window_id"] = window_id
        self.replay_buffer.add_samples(verified_samples)

        # Step 6: Retrieve replay samples to prevent catastrophic forgetting
        replay_samples = self.replay_buffer.get_samples()

        # Step 7: Prepare adaptation data
        # Only explicitly verified samples can be used for training!
        training_candidates = [s for s in replay_samples if s.get("verified", False)]

        # Check if enough verified samples exist to meet minimum training requirement
        if len(training_candidates) < self.config.min_samples_for_update:
            return {
                "status": "skipped",
                "reason": (
                    f"Insufficient verified samples ({len(training_candidates)}) "
                    f"to perform adaptation. Minimum required: {self.config.min_samples_for_update}."
                ),
                "drift_detected": True,
                "incoming_count": len(samples),
                "selected_count": len(selected_samples),
                "verified_count": len(verified_samples),
                "unverified_count": len(unverified_samples),
                "replay_count": len(self.replay_buffer),
                "training_sample_count": 0,
                "updated": False,
                "model_version": self.model_updater.current_version,
            }

        # Step 8: Perform model update
        try:
            update_result = self.model_updater.update(training_candidates)
            self.replay_buffer.save()

            return {
                "status": "adapted",
                "reason": "Model retrained and updated successfully on verified data.",
                "drift_detected": True,
                "incoming_count": len(samples),
                "selected_count": len(selected_samples),
                "verified_count": len(verified_samples),
                "unverified_count": len(unverified_samples),
                "replay_count": len(self.replay_buffer),
                "training_sample_count": len(training_candidates),
                "updated": True,
                "previous_version": update_result["previous_version"],
                "model_version": update_result["current_version"],
                "model_path": update_result["model_path"],
                "transformed_count": len(transformed_samples),
            }
        except ValueError as err:
            # Gracefully handle training validation issues (e.g., single class present)
            return {
                "status": "skipped",
                "reason": f"Training validation failed: {str(err)}",
                "drift_detected": True,
                "incoming_count": len(samples),
                "selected_count": len(selected_samples),
                "verified_count": len(verified_samples),
                "unverified_count": len(unverified_samples),
                "replay_count": len(self.replay_buffer),
                "training_sample_count": len(training_candidates),
                "updated": False,
                "model_version": self.model_updater.current_version,
            }
