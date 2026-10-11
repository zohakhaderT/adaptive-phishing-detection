
from adaptation.sample_selector import select_samples
from adaptation.adversarial_generator import generate_obfuscated_samples
from adaptation.replay_buffer import ReplayBuffer
from adaptation.model_updater import update_model


def test_sample_selector_removes_duplicates():
    samples = [
        {"url": "https://example.com"},
        {"url": "https://example.com"},
        {"url": "https://test.com"},
    ]

    selected = select_samples(samples)

    assert len(selected) == 2


def test_sample_selector_selects_uncertain_urls():
    samples = [
        {"url": "https://uncertain.com"},
        {"url": "https://confident.com"},
    ]

    def fake_predict(urls):
        return [0.51, 0.95]

    selected = select_samples(samples, predict_proba=fake_predict)

    assert len(selected) == 1
    assert selected[0]["url"] == "https://uncertain.com"


def test_adversarial_generator_records_provenance():
    samples = [{"url": "https://example.com/a b"}]

    variants = generate_obfuscated_samples(samples)

    assert len(variants) == 1
    assert variants[0]["original_url"] == "https://example.com/a b"
    assert variants[0]["label_verified"] is False


def test_replay_buffer_rejects_unverified_labels():
    buffer = ReplayBuffer(capacity=2)

    added = buffer.add_samples([
        {"url": "https://a.com", "label": 1, "label_verified": True},
        {"url": "https://b.com", "label": 0, "label_verified": False},
    ])

    assert added == 1
    assert len(buffer) == 1


def test_model_updater_skips_unverified_samples():
    result = update_model(
        new_samples=[
            {"url": "https://a.com", "label": 1, "label_verified": False}
        ],
        replay_samples=[],
    )

    assert result["success"] is False
    assert result["new_samples_used"] == 0

from adaptation.adaptation_pipeline import (
    AdaptationPipeline,
    run_adaptation,
)


def test_no_drift_does_not_update_model():
    adapter = AdaptationPipeline()
    model = object()

    result = adapter.run_adaptation(
        drift_event={"drift_detected": False},
        window_data={"window_id": 1, "urls": []},
        model=model,
    )

    assert result["updated"] is False
    assert result["model"] is model
    assert result["window_id"] == 1


def test_drift_without_verified_labels_does_not_train():
    adapter = AdaptationPipeline()
    model = object()

    result = adapter.run_adaptation(
        drift_event={
            "drift_detected": True,
            "drift_score": 0.25,
        },
        window_data={
            "window_id": 2,
            "urls": ["https://example.com"],
            "labeled_samples": [],
        },
        model=model,
    )

    assert result["updated"] is False
    assert result["model"] is model
    assert result["window_id"] == 2


def test_mismatched_url_and_feature_counts_raise_error():
    adapter = AdaptationPipeline()

    try:
        adapter.run_adaptation(
            drift_event={"drift_detected": True},
            window_data={
                "window_id": 3,
                "urls": ["https://example.com"],
                "features": [],
            },
        )
    except ValueError as exc:
        assert "match" in str(exc)
    else:
        raise AssertionError("Expected ValueError for mismatched rows")


def test_module_entry_point_returns_expected_fields():
    result = run_adaptation(
        drift_event={"drift_detected": False},
        window_data={"window_id": 4, "urls": []},
        pipeline=object(),
    )

    expected_keys = {
        "updated",
        "model",
        "model_version",
        "samples_used",
        "adaptation_seconds",
        "window_id",
        "reason",
    }

    assert expected_keys.issubset(result.keys())


def test_replay_buffer_keeps_verified_samples():
    from adaptation.replay_buffer import ReplayBuffer

    buffer = ReplayBuffer(capacity=10)
    sample = {
        "url": "https://example.com",
        "label": 0,
        "label_verified": True,
    }

    buffer.add_samples([sample])

    assert len(buffer) == 1
    assert buffer.get_samples(batch_size=10) == [sample]


def test_replay_buffer_rejects_unverified_samples():
    from adaptation.replay_buffer import ReplayBuffer

    buffer = ReplayBuffer(capacity=10)
    buffer.add_samples([
        {
            "url": "https://unknown.example",
            "label": 1,
            "label_verified": False,
        }
    ])

    assert len(buffer) == 0


def test_model_updater_trains_with_verified_samples():
    from adaptation.model_updater import update_model

    original_model = object()
    updated_model = object()
    trainer_calls = []

    def mock_trainer(model, samples):
        trainer_calls.append(samples)
        return updated_model

    samples = [
        {
            "url": "https://example.com",
            "label": 0,
            "label_verified": True,
        }
    ]

    result = update_model(
        new_samples=samples,
        replay_samples=[],
        model=original_model,
        trainer=mock_trainer,
    )

    assert result["success"] is True
    assert result["model"] is updated_model
    assert len(trainer_calls) == 1


def test_model_updater_preserves_model_if_training_fails():
    from adaptation.model_updater import update_model

    original_model = object()

    def failing_trainer(model, samples):
        raise RuntimeError("Simulated training failure")

    samples = [
        {
            "url": "https://example.com",
            "label": 0,
            "label_verified": True,
        }
    ]

    result = update_model(
        new_samples=samples,
        replay_samples=[],
        model=original_model,
        trainer=failing_trainer,
    )

    assert result["success"] is False
    assert result["model"] is original_model


