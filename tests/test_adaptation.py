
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
