"""Comprehensive unit test suite for Member 3's adaptation module.

Covers all 16 required test scenarios:
 1. Invalid URL sample handling.
 2. Duplicate sample removal.
 3. Uncertain sample selection.
 4. Confident sample exclusion.
 5. Probability validation.
 6. Verified/unverified separation.
 7. Exclusion of unverified samples from training.
 8. Replay buffer insertion.
 9. Duplicate handling in replay buffer.
10. Replay buffer capacity bounds.
11. Replay buffer retrieval.
12. Transformation metadata preservation.
13. Model version saving without overwriting baseline.
14. No adaptation without drift signal.
15. No adaptation without verified labels.
16. Successful adaptation using verified samples.
"""

import os
import pytest
from adaptation.config import AdaptationConfig
from adaptation.sample_selector import select_samples, validate_probability
from adaptation.verification import separate_verified_samples, is_sample_verified
from adaptation.adversarial_generator import transform_url_sample, generate_transformations
from adaptation.replay_buffer import ReplayBuffer
from adaptation.model_updater import ModelUpdater
from adaptation.adaptation_pipeline import AdaptationPipeline


# ---------------------------------------------------------------------------
# Test 1: Invalid URL sample handling
# ---------------------------------------------------------------------------
def test_1_invalid_url_sample_handling():
    invalid_samples = [
        {"url": ""},  # empty string
        {"url": "   "},  # whitespace
        {"url": None},  # None
        {"url": 12345},  # non-string
        {"not_a_url_key": "http://valid.test"},  # missing 'url'
        {"url": "http://invalid domain with spaces.com"},  # spaces
        {"url": "nodotsornetscheme"},  # missing domain/structure
        "not a dictionary",  # invalid structure
    ]
    selected = select_samples(invalid_samples)
    assert len(selected) == 0, f"Expected 0 valid samples, got {len(selected)}"


# ---------------------------------------------------------------------------
# Test 2: Duplicate sample removal
# ---------------------------------------------------------------------------
def test_2_duplicate_sample_removal():
    samples = [
        {"url": "http://example.org/page1", "confidence": 0.5},
        {"url": "http://example.org/page1", "confidence": 0.5},
        {"url": "http://example.org/page2", "confidence": 0.5},
        {"url": "http://example.org/page1", "confidence": 0.51},
    ]
    selected = select_samples(samples, uncertainty_threshold=0.2)
    urls = [s["url"] for s in selected]
    assert len(urls) == 2
    assert urls == ["http://example.org/page1", "http://example.org/page2"]


# ---------------------------------------------------------------------------
# Test 3: Uncertain sample selection
# ---------------------------------------------------------------------------
def test_3_uncertain_sample_selection():
    # Threshold 0.15 selects confidence within [0.35, 0.65]
    samples = [
        {"url": "http://test-uncertain-1.org", "confidence": 0.48},
        {"url": "http://test-uncertain-2.org", "confidence": 0.52},
        {"url": "http://test-boundary.org", "confidence": 0.35},
    ]
    selected = select_samples(samples, uncertainty_threshold=0.15)
    assert len(selected) == 3


# ---------------------------------------------------------------------------
# Test 4: Confident sample exclusion
# ---------------------------------------------------------------------------
def test_4_confident_sample_exclusion():
    # Samples with confidence outside [0.35, 0.65] must be excluded
    samples = [
        {"url": "http://clearly-benign.org", "confidence": 0.05},
        {"url": "http://clearly-phishing.org", "confidence": 0.95},
        {"url": "http://barely-outside.org", "confidence": 0.70},
    ]
    selected = select_samples(samples, uncertainty_threshold=0.15)
    assert len(selected) == 0


# ---------------------------------------------------------------------------
# Test 5: Probability validation
# ---------------------------------------------------------------------------
def test_5_probability_validation():
    # Valid probabilities pass
    assert validate_probability(0.0) == 0.0
    assert validate_probability(1.0) == 1.0
    assert validate_probability(0.55) == 0.55

    # Out of range or invalid types raise ValueError
    with pytest.raises(ValueError):
        validate_probability(-0.01)

    with pytest.raises(ValueError):
        validate_probability(1.01)

    with pytest.raises(ValueError):
        validate_probability("invalid_num")

    with pytest.raises(ValueError):
        validate_probability(None)

    # select_samples also raises on invalid probability inside a sample
    with pytest.raises(ValueError):
        select_samples([{"url": "http://example.com", "confidence": 1.5}])


# ---------------------------------------------------------------------------
# Test 6: Verified/unverified separation
# ---------------------------------------------------------------------------
def test_6_verified_unverified_separation():
    samples = [
        {"url": "http://sample1.org", "verified": True, "label": 0},
        {"url": "http://sample2.org", "verification_status": "verified", "label": 1},
        {"url": "http://sample3.org", "verified": False, "label": 1},
        {"url": "http://sample4.org", "verified": True, "label": None},  # verified but no label -> unverified
        {"url": "http://sample5.org"},  # completely unverified
    ]
    verified, unverified = separate_verified_samples(samples)

    assert len(verified) == 2
    assert len(unverified) == 3
    assert all(s["verified"] is True for s in verified)
    assert all(s["verified"] is False for s in unverified)


# ---------------------------------------------------------------------------
# Test 7: Exclusion of unverified samples from training
# ---------------------------------------------------------------------------
def test_7_exclusion_of_unverified_samples_from_training(tmp_path):
    updater = ModelUpdater(model_storage_dir=str(tmp_path))
    unverified_training_batch = [
        {"url": "http://unverified-1.org", "verified": False, "label": 0, "features": [10.0, 1.0, 0.0, 0.0, 0.0]},
        {"url": "http://unverified-2.org", "verified": False, "label": 1, "features": [20.0, 2.0, 1.0, 1.0, 1.0]},
    ]
    # ModelUpdater must reject unverified samples with ValueError
    with pytest.raises(ValueError, match="UNVERIFIED"):
        updater.update(unverified_training_batch)


# ---------------------------------------------------------------------------
# Test 8: Replay buffer insertion
# ---------------------------------------------------------------------------
def test_8_replay_buffer_insertion():
    buffer = ReplayBuffer(capacity=10)
    sample = {
        "url": "http://sample-test.org/auth",
        "label": 1,
        "verified": True,
        "features": [15.0, 1.0, 1.0, 1.0, 1.0],
    }
    added = buffer.add_sample(sample)
    assert added is True
    assert len(buffer) == 1

    # Unverified sample insertion must fail with ValueError
    unverified_sample = {"url": "http://unverified.org", "label": 1, "verified": False}
    with pytest.raises(ValueError, match="unverified"):
        buffer.add_sample(unverified_sample)


# ---------------------------------------------------------------------------
# Test 9: Replay buffer duplicate handling
# ---------------------------------------------------------------------------
def test_9_replay_buffer_duplicate_handling():
    buffer = ReplayBuffer(capacity=10)
    sample = {"url": "http://duplicate-check.org", "label": 0, "verified": True}

    added_first = buffer.add_sample(sample)
    added_second = buffer.add_sample(sample)

    assert added_first is True
    assert added_second is False
    assert len(buffer) == 1


# ---------------------------------------------------------------------------
# Test 10: Replay buffer capacity bounds
# ---------------------------------------------------------------------------
def test_10_replay_buffer_capacity():
    capacity = 3
    buffer = ReplayBuffer(capacity=capacity)

    for i in range(5):
        buffer.add_sample({
            "url": f"http://sample-{i}.org",
            "label": i % 2,
            "verified": True,
        })

    assert len(buffer) == capacity
    retrieved = buffer.get_samples()
    # The oldest samples (0 and 1) must have been evicted, retaining 2, 3, 4
    urls = [s["url"] for s in retrieved]
    assert urls == ["http://sample-2.org", "http://sample-3.org", "http://sample-4.org"]


# ---------------------------------------------------------------------------
# Test 11: Replay buffer retrieval
# ---------------------------------------------------------------------------
def test_11_replay_buffer_retrieval():
    buffer = ReplayBuffer(capacity=10)
    for i in range(4):
        buffer.add_sample({"url": f"http://sample-{i}.test", "label": i % 2, "verified": True})

    # Retrieve all
    all_samples = buffer.get_samples()
    assert len(all_samples) == 4

    # Retrieve with limit
    subset = buffer.get_samples(limit=2)
    assert len(subset) == 2
    assert subset[0]["url"] == "http://sample-2.test"
    assert subset[1]["url"] == "http://sample-3.test"


# ---------------------------------------------------------------------------
# Test 12: Transformation metadata preservation
# ---------------------------------------------------------------------------
def test_12_transformation_metadata_preservation():
    sample = {
        "url": "http://example.org/login",
        "custom_id": "meta_99",
        "label": 1,
        "verified": True,
    }
    transformed = transform_url_sample(sample, transformation_type="param_padding")

    # Original metadata preserved
    assert transformed["custom_id"] == "meta_99"
    assert transformed["original_url"] == "http://example.org/login"
    assert "sim_track=" in transformed["url"]

    # Transformation metadata recorded
    assert "transformation_metadata" in transformed
    assert transformed["transformation_metadata"]["transformation_type"] == "param_padding"
    assert transformed["transformation_metadata"]["is_synthetic"] is True

    # Check unverified safety default
    assert transformed["verified"] is False


# ---------------------------------------------------------------------------
# Test 13: Model version saving
# ---------------------------------------------------------------------------
def test_13_model_version_saving(tmp_path):
    storage_dir = tmp_path / "models"
    updater = ModelUpdater(model_storage_dir=str(storage_dir), baseline_version="v0")

    # Baseline v0 must exist
    assert updater.current_version == "v0"
    baseline_file = storage_dir / "model_v0.joblib"
    assert baseline_file.exists()

    training_samples = [
        {"url": "http://sample-a.org", "verified": True, "label": 0, "features": [10.0, 1.0, 0.0, 0.0, 0.0]},
        {"url": "http://sample-b.org", "verified": True, "label": 1, "features": [25.0, 2.0, 1.0, 1.0, 1.0]},
    ]
    res = updater.update(training_samples)

    assert res["updated"] is True
    assert updater.current_version == "v1"
    v1_file = storage_dir / "model_v1.joblib"
    assert v1_file.exists()
    assert baseline_file.exists()  # Baseline is preserved!


# ---------------------------------------------------------------------------
# Test 14: No adaptation without drift
# ---------------------------------------------------------------------------
def test_14_no_adaptation_without_drift(tmp_path):
    config = AdaptationConfig(
        model_storage_dir=str(tmp_path / "models"),
        replay_buffer_path=str(tmp_path / "buffer.json"),
    )
    pipeline = AdaptationPipeline(config=config)
    initial_version = pipeline.model_updater.current_version

    samples = [
        {"url": "http://sample-1.org", "confidence": 0.50, "verified": True, "label": 0},
        {"url": "http://sample-2.org", "confidence": 0.50, "verified": True, "label": 1},
    ]

    report = pipeline.run(samples, drift_detected=False)

    assert report["updated"] is False
    assert report["status"] == "skipped"
    assert report["drift_detected"] is False
    assert pipeline.model_updater.current_version == initial_version


# ---------------------------------------------------------------------------
# Test 15: No adaptation without verified labels
# ---------------------------------------------------------------------------
def test_15_no_adaptation_without_verified_labels(tmp_path):
    config = AdaptationConfig(
        model_storage_dir=str(tmp_path / "models"),
        replay_buffer_path=str(tmp_path / "buffer.json"),
    )
    pipeline = AdaptationPipeline(config=config)
    initial_version = pipeline.model_updater.current_version

    # Drift is True, but all samples are unverified
    samples = [
        {"url": "http://unverified-a.org", "confidence": 0.51, "verified": False},
        {"url": "http://unverified-b.org", "confidence": 0.49, "verified": False},
    ]

    report = pipeline.run(samples, drift_detected=True)

    assert report["updated"] is False
    assert report["verified_count"] == 0
    assert report["unverified_count"] == 2
    assert report["model_version"] == initial_version
    assert len(pipeline.unverified_review_queue) == 2


# ---------------------------------------------------------------------------
# Test 16: Successful adaptation using verified samples
# ---------------------------------------------------------------------------
def test_16_successful_adaptation_using_verified_samples(tmp_path):
    config = AdaptationConfig(
        model_storage_dir=str(tmp_path / "models"),
        replay_buffer_path=str(tmp_path / "buffer.json"),
        min_samples_for_update=2,
    )
    pipeline = AdaptationPipeline(config=config)
    initial_version = pipeline.model_updater.current_version

    # Drift is True and samples are properly verified with distinct classes
    samples = [
        {"url": "http://verified-phish.org/login", "confidence": 0.51, "verified": True, "label": 1, "features": [30.0, 1.0, 1.0, 1.0, 0.0]},
        {"url": "http://verified-benign.org/portal", "confidence": 0.49, "verified": True, "label": 0, "features": [20.0, 1.0, 0.0, 1.0, 1.0]},
    ]

    report = pipeline.run(samples, drift_detected=True, window_id="win_test")

    assert report["updated"] is True
    assert report["status"] == "adapted"
    assert report["verified_count"] == 2
    assert report["previous_version"] == initial_version
    assert report["model_version"] == "v1"
    assert os.path.exists(report["model_path"])
