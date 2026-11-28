"""Demonstration script for Member 3's Adaptive Phishing URL Detection Prototype.

Demonstrates three key scenarios:
  Scenario A: No Drift Detected (Model remains untouched)
  Scenario B: Drift Detected with Verified Labels (Successful adaptation & version increment)
  Scenario C: Drift Detected but Labels are Unverified (Safeguard prevents retraining)

Uses strictly safe, synthetic URL examples (no real phishing or malicious infrastructure).
"""

import os
import shutil
from pathlib import Path
from adaptation.config import AdaptationConfig
from adaptation.replay_buffer import ReplayBuffer
from adaptation.model_updater import ModelUpdater
from adaptation.adaptation_pipeline import AdaptationPipeline


def setup_demo_environment():
    """Create clean temporary directories for the demo."""
    demo_dir = Path("demo_artifacts")
    if demo_dir.exists():
        shutil.rmtree(demo_dir)
    demo_dir.mkdir(parents=True, exist_ok=True)

    config = AdaptationConfig(
        uncertainty_threshold=0.15,
        replay_buffer_capacity=50,
        model_storage_dir=str(demo_dir / "models"),
        replay_buffer_path=str(demo_dir / "replay_buffer.json"),
        min_samples_for_update=2,
    )
    return config


def run_demo():
    print("=" * 75)
    print("DRIFT-AWARE ADAPTIVE PHISHING URL DETECTION FRAMEWORK")
    print("Member 3: Adaptive Learning and Model Adaptation Prototype")
    print("=" * 75)

    config = setup_demo_environment()

    # Pre-populate replay buffer with initial baseline verified samples
    replay_buffer = ReplayBuffer(capacity=config.replay_buffer_capacity, storage_path=config.replay_buffer_path)
    initial_baseline_samples = [
        {"url": "https://example-corp.com/home", "label": 0, "verified": True, "features": [28.0, 1.0, 1.0, 1.0, 1.0]},
        {"url": "https://service-portal-auth.synthetic/login", "label": 1, "verified": True, "features": [42.0, 2.0, 2.0, 1.0, 1.0]},
    ]
    replay_buffer.add_samples(initial_baseline_samples)

    # Initialize model updater
    model_updater = ModelUpdater(
        model_storage_dir=config.model_storage_dir,
        baseline_version="v0",
    )

    # Initialize pipeline
    pipeline = AdaptationPipeline(
        config=config,
        model_updater=model_updater,
        replay_buffer=replay_buffer,
    )

    print(f"\n[INIT] Initial Model Version: {pipeline.model_updater.current_version}")
    print(f"[INIT] Initial Replay Buffer Size: {len(pipeline.replay_buffer)} samples")

    # -------------------------------------------------------------------------
    # SCENARIO A: No Drift Detected
    # -------------------------------------------------------------------------
    print("\n" + "-" * 75)
    print("SCENARIO A: Incoming Stream Window - NO CONCEPT DRIFT DETECTED")
    print("-" * 75)
    print("Signal from Drift Detector (Member 2): drift_detected = False")

    stream_window_a = [
        {"url": "https://example.org/news", "confidence": 0.49, "verified": True, "label": 0},
        {"url": "https://synthetic-suspicious-login.test/verify", "confidence": 0.52, "verified": True, "label": 1},
    ]

    report_a = pipeline.run(stream_window_a, drift_detected=False, window_id="win_101")
    print(f"Pipeline Result Status: {report_a['status']}")
    print(f"Reason: {report_a['reason']}")
    print(f"Model Version: {report_a['model_version']} (Unchanged: {not report_a['updated']})")

    # -------------------------------------------------------------------------
    # SCENARIO B: Drift Detected with Verified Labels
    # -------------------------------------------------------------------------
    print("\n" + "-" * 75)
    print("SCENARIO B: Drift Event Detected - VERIFIED SAMPLES AVAILABLE")
    print("-" * 75)
    print("Signal from Drift Detector (Member 2): drift_detected = True")

    stream_window_b = [
        # Uncertain sample (confidence 0.51, near 0.5) - Verified Benign
        {"url": "https://new-cloud-portal.test/dashboard", "confidence": 0.51, "verified": True, "label": 0, "features": [38.0, 1.0, 2.0, 1.0, 1.0]},
        # Uncertain sample (confidence 0.48, near 0.5) - Verified Phishing
        {"url": "https://secure-update-account.test/signin", "confidence": 0.48, "verified": True, "label": 1, "features": [41.0, 1.0, 2.0, 1.0, 1.0]},
        # Confident sample (confidence 0.95) - Filtered out from uncertain selection
        {"url": "https://obvious-flagged-domain.test/path", "confidence": 0.95, "verified": True, "label": 1, "features": [39.0, 1.0, 1.0, 1.0, 1.0]},
        # Duplicate URL - Deduplicated by sample selector
        {"url": "https://new-cloud-portal.test/dashboard", "confidence": 0.51, "verified": True, "label": 0, "features": [38.0, 1.0, 2.0, 1.0, 1.0]},
    ]

    report_b = pipeline.run(
        stream_window_b,
        drift_detected=True,
        enable_transformations=True,
        window_id="win_102",
    )

    print(f"Incoming Samples: {report_b['incoming_count']}")
    print(f"Selected Informative Samples: {report_b['selected_count']}")
    print(f"Verified Samples Found: {report_b['verified_count']}")
    print(f"Updated Replay Buffer Total: {report_b['replay_count']} samples")
    print(f"Model Update Status: {report_b['status']}")
    print(f"Previous Model Version: {report_b.get('previous_version')}")
    print(f"New Model Version: {report_b['model_version']}")
    print(f"Artifact Saved At: {report_b.get('model_path')}")
    print(f"Offline Transformations Generated: {report_b.get('transformed_count', 0)}")

    # -------------------------------------------------------------------------
    # SCENARIO C: Drift Detected but Labels are Unverified
    # -------------------------------------------------------------------------
    print("\n" + "-" * 75)
    print("SCENARIO C: Drift Event Detected - UNVERIFIED SAMPLES (Zero Oracle Labels)")
    print("-" * 75)
    print("Signal from Drift Detector (Member 2): drift_detected = True")
    print("Incoming samples have NO human verification. Safety check must block retraining.")

    # Reset replay buffer to ensure no training can happen from backlog
    pipeline.replay_buffer.clear()

    stream_window_c = [
        # Uncertain samples without verified flags or labels
        {"url": "https://unknown-edge-domain.test/auth", "confidence": 0.50, "verified": False},
        {"url": "https://suspect-redirector.test/check", "confidence": 0.49, "verified": False},
    ]

    report_c = pipeline.run(stream_window_c, drift_detected=True, window_id="win_103")
    print(f"Incoming Samples: {report_c['incoming_count']}")
    print(f"Selected Informative Samples: {report_c['selected_count']}")
    print(f"Verified Samples: {report_c['verified_count']}")
    print(f"Unverified Samples Queued for Review: {report_c['unverified_count']}")
    print(f"Total Samples in Unverified Review Queue: {len(pipeline.unverified_review_queue)}")
    print(f"Model Update Status: {report_c['status']}")
    print(f"Reason: {report_c['reason']}")
    print(f"Current Model Version: {report_c['model_version']} (Remained protected from corruption)")

    print("\n" + "=" * 75)
    print("DEMO COMPLETE: All three operational scenarios executed successfully.")
    print("=" * 75)


if __name__ == "__main__":
    run_demo()
