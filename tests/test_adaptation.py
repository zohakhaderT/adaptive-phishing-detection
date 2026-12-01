"""Integration and unit tests for Member 3's root-level adaptation package.

Run from the repository root:
    python -m pytest tests/test_adaptation.py -v
"""

import inspect
from typing import List

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from adaptation import (
    AdaptationConfig,
    AdaptationPipeline,
    ModelUpdater,
    ReplayBuffer,
    generate_transformations,
    reset_default_pipeline,
    run_adaptation,
    samples_to_dataframe,
    select_confident_pseudo_labels,
    transform_url_sample,
    validate_label,
)
from features.feature_extractor import FEATURE_COLUMNS, extract_features


@pytest.fixture(autouse=True)
def _clean_default_pipeline():
    reset_default_pipeline()
    yield
    reset_default_pipeline()


def _train_real_xgb_on_member1_features() -> XGBClassifier:
    """Train a real XGBClassifier using Member 1's 16 shared features."""
    legit_urls = [
        f"https://docs{i}.python.org/3/library/standard_module_reference_{i}" for i in range(15)
    ] + [
        f"https://www.wikipedia.org/wiki/Computer_security_topic_{i}" for i in range(15)
    ] + [
        f"https://github.com/org{i}/repo{i}" for i in range(10)
    ]
    phish_urls = [
        f"http://192.168.10.{i + 10}/login" for i in range(10)
    ] + [
        f"http://secure-login-update-bank-{i}.xyz/signin?user={i}&token=999" for i in range(15)
    ] + [
        f"http://account-verify-password-{i}.test/bank/login?k={i}" for i in range(15)
    ]
    urls = legit_urls + phish_urls
    labels = [0] * len(legit_urls) + [1] * len(phish_urls)
    X_df = pd.DataFrame([extract_features(u) for u in urls])[FEATURE_COLUMNS]
    model = XGBClassifier(
        n_estimators=80,
        max_depth=4,
        learning_rate=0.15,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_df, labels)
    return model


def test_root_import_and_agreed_signature():
    sig = inspect.signature(run_adaptation)
    params = list(sig.parameters.keys())
    assert params == ["drift_event", "window_data", "pipeline", "predict_proba"]
    assert sig.parameters["pipeline"].default is None
    assert sig.parameters["predict_proba"].default is None


def test_return_contract_consistent_on_skip_and_no_drift():
    model = _train_real_xgb_on_member1_features()
    result = run_adaptation(
        drift_event={"drift_detected": False, "drift_score": 0.05},
        window_data={"window_id": "w1", "urls": ["https://www.google.com"], "labels": None},
        pipeline=model,
    )

    required_keys = {
        "status",
        "updated",
        "model",
        "pipeline",
        "model_version",
        "samples_used",
        "adaptation_time",
        "adaptation_seconds",
        "accepted_pseudo_labels",
        "rejected_uncertain_samples",
        "replay_sample_count",
        "selected_samples",
        "reason",
    }
    assert required_keys.issubset(result.keys())
    assert result["status"] == "skipped"
    assert result["updated"] is False
    assert result["model"] is model
    assert result["pipeline"] is model
    assert result["samples_used"] == 0


def test_label_convention_and_reversed_classes_mapping():
    assert validate_label(0) == 0
    assert validate_label(1) == 1
    assert validate_label("0") == 0
    assert validate_label("1") == 1
    for bad in (-1, 2, True, False, None, "phish_maybe", 0.5):
        with pytest.raises(ValueError):
            validate_label(bad)

    class ReversedClassesModel:
        # Column 0 = Phishing (1), Column 1 = Legitimate (0)
        classes_ = np.array([1, 0])
        feature_names_in_ = np.array(FEATURE_COLUMNS)

        def predict_proba(self, X):
            # First URL: 0.95 phishing, 0.05 legit
            # Second URL: 0.04 phishing, 0.96 legit
            return np.array([[0.95, 0.05], [0.04, 0.96]])[: len(X)]

    accepted, rejected = select_confident_pseudo_labels(
        samples=[
            {"url": "http://phish-login-verify.test/a"},
            {"url": "https://www.wikipedia.org/wiki/Test"},
        ],
        pipeline=ReversedClassesModel(),
        confidence_threshold=0.85,
    )
    assert len(rejected) == 0
    assert len(accepted) == 2
    assert accepted[0]["label"] == 1  # Phishing
    assert accepted[1]["label"] == 0  # Legitimate


def test_confidence_filtering_rejects_uncertain_and_distinguishes_pseudo_labels():
    class MixedConfidenceModel:
        classes_ = np.array([0, 1])
        feature_names_in_ = np.array(FEATURE_COLUMNS)

        def predict_proba(self, X):
            return np.array([
                [0.96, 0.04],  # High-conf Legitimate (0.96 >= 0.85) -> accept
                [0.52, 0.48],  # Uncertain (0.52 < 0.85) -> reject
                [0.35, 0.65],  # Uncertain (0.65 < 0.85) -> reject
                [0.05, 0.95],  # High-conf Phishing (0.95 >= 0.85) -> accept
            ])[: len(X)]

    accepted, rejected = select_confident_pseudo_labels(
        samples=[
            {"url": "https://safe.example.org/docs"},
            {"url": "https://borderline-one.example.org/path"},
            {"url": "http://borderline-two.example.org/login"},
            {"url": "http://192.168.1.50/bank/login/verify"},
        ],
        pipeline=MixedConfidenceModel(),
        confidence_threshold=0.85,
    )

    assert len(accepted) == 2
    assert len(rejected) == 2
    assert [s["label"] for s in accepted] == [0, 1]
    assert all(s["verified"] is False for s in accepted)
    assert all(s["is_pseudo_label"] is True for s in accepted)
    assert all(s["label_source"] == "pseudo" for s in accepted)
    assert all(s["label"] is None for s in rejected)
    assert all(s["label_source"] == "uncertain_rejected" for s in rejected)


def test_shared_feature_extraction_consistency_new_and_replay():
    url = "https://sub.example.org/login?user=1&mode=test"
    expected = extract_features(url)

    df_new = samples_to_dataframe([{"url": url}], FEATURE_COLUMNS)
    assert list(df_new.columns) == FEATURE_COLUMNS
    for col in FEATURE_COLUMNS:
        assert df_new.iloc[0][col] == float(expected[col])

    buf = ReplayBuffer(capacity=10)
    buf.add_sample({"url": url, "label": 1, "verified": True})
    replay = buf.get_samples()
    df_replay = samples_to_dataframe(replay, FEATURE_COLUMNS)
    assert df_new.equals(df_replay)


def test_label_free_adaptation_end_to_end_and_subsequent_window_prediction():
    base_model = _train_real_xgb_on_member1_features()

    window1_urls = [
        "https://docs.python.org/3/tutorial",
        "https://www.wikipedia.org/wiki/Machine_learning",
        "https://github.com/scikit-learn/scikit-learn",
        "http://192.168.55.12/login/verify/account/password",
        "http://secure-bank-update-login.xyz/signin?id=101",
        "http://account-password-verify-bank.bad.org/login?x=5",
        "https://uncertain-edge.example.org/login",
    ]

    res1 = run_adaptation(
        drift_event={"drift_detected": True, "drift_score": 0.42, "window_id": "w1"},
        window_data={"window_id": "w1", "urls": window1_urls, "labels": None},
        pipeline=base_model,
    )

    assert res1["status"] == "performed"
    assert res1["updated"] is True
    assert res1["model"] is not base_model
    assert res1["pipeline"] is res1["model"]
    assert res1["model_version"] == "v1"
    assert res1["accepted_pseudo_labels"] >= 2
    assert res1["accepted_verified_labels"] == 0
    assert res1["samples_used"] == res1["accepted_pseudo_labels"]
    assert res1["replay_sample_count"] == res1["accepted_pseudo_labels"]
    assert res1["adaptation_time"] >= 0.0

    # Updated model must be usable directly on a subsequent URL window
    updated_model = res1["pipeline"]
    next_urls = [
        "https://pandas.pydata.org/docs/getting_started",
        "http://10.1.2.3/bank/login/verify/password",
    ]
    X_next = pd.DataFrame([extract_features(u) for u in next_urls])[FEATURE_COLUMNS]
    probs = updated_model.predict_proba(X_next)
    assert probs.shape == (2, 2)
    assert np.allclose(probs.sum(axis=1), 1.0)

    # Subsequent drifted window with only ONE class in incoming window still succeeds
    # because replay samples from Window 1 supply the other class!
    window2_urls = [
        "http://192.168.99.99/secure/login/verify/bank/password?token=88",
        "http://update-password-bank-login.evil.net/signin?a=1&b=2",
    ]
    res2 = run_adaptation(
        drift_event={"drift_detected": True, "drift_score": 0.50, "window_id": "w2"},
        window_data={"window_id": "w2", "urls": window2_urls, "labels": None},
        pipeline=updated_model,
    )
    assert res2["status"] == "performed"
    assert res2["updated"] is True
    assert res2["model_version"] == "v2"
    assert res2["replay_samples_used"] > 0
    assert res2["new_samples_used"] > 0


def test_replay_buffer_duplicates_capacity_and_leakage_prevention():
    buf = ReplayBuffer(capacity=3, allow_pseudo_labels=True)

    # Rejects unverified/uncertain samples
    with pytest.raises(ValueError):
        buf.add_sample({"url": "https://unflagged.test", "label": 0, "verified": False})

    # Rejects evaluation/test split samples to prevent leakage
    with pytest.raises(ValueError, match="leakage"):
        buf.add_sample(
            {"url": "https://eval-only.test", "label": 1, "verified": True, "split": "test"}
        )
    with pytest.raises(ValueError, match="leakage"):
        buf.add_sample(
            {"url": "https://eval-flag.test", "label": 0, "verified": True, "is_eval": True}
        )

    # Verified anchor + pseudo samples
    assert buf.add_sample({"url": "https://anchor.org", "label": 0, "verified": True}) is True
    assert buf.add_sample({
        "url": "https://pseudo-1.org",
        "label": 1,
        "verified": False,
        "is_pseudo_label": True,
        "label_source": "pseudo",
        "confidence": 0.92,
    }) is True
    # Duplicate URL ignored
    assert buf.add_sample({
        "url": "https://pseudo-1.org",
        "label": 1,
        "verified": False,
        "is_pseudo_label": True,
        "label_source": "pseudo",
        "confidence": 0.95,
    }) is False
    # Verified label upgrades existing pseudo-label for same URL
    assert buf.add_sample({"url": "https://pseudo-1.org", "label": 1, "verified": True}) is True

    # Add two more pseudo samples -> capacity 3 evicts pseudo before verified anchors
    assert buf.add_sample({
        "url": "https://pseudo-2.org",
        "label": 0,
        "verified": False,
        "is_pseudo_label": True,
        "label_source": "pseudo",
        "confidence": 0.91,
    }) is True
    assert buf.add_sample({
        "url": "https://pseudo-3.org",
        "label": 1,
        "verified": False,
        "is_pseudo_label": True,
        "label_source": "pseudo",
        "confidence": 0.93,
    }) is True
    assert len(buf) == 3

    urls = {s["url"] for s in buf.get_samples()}
    assert "https://anchor.org" in urls
    assert "https://pseudo-1.org" in urls
    assert "https://pseudo-2.org" not in urls

    # Retrieved samples carry sample_type='replay' and exclude incoming window URLs
    retrieved = buf.get_samples(exclude_urls={"https://anchor.org"})
    assert all(r["sample_type"] == "replay" for r in retrieved)
    assert all(r["url"] != "https://anchor.org" for r in retrieved)


def test_skip_when_all_predictions_uncertain():
    model = _train_real_xgb_on_member1_features()
    adapter = AdaptationPipeline(config=AdaptationConfig(confidence_threshold=0.90))

    def all_uncertain_predict(X):
        return np.tile([0.55, 0.45], (len(X), 1))

    result = adapter.run_adaptation(
        drift_event={"drift_detected": True},
        window_data={
            "window_id": "w_uncertain",
            "urls": ["https://a.example.org", "https://b.example.org"],
            "labels": None,
        },
        pipeline=model,
        predict_proba=all_uncertain_predict,
    )

    assert result["status"] == "skipped"
    assert result["updated"] is False
    assert result["model"] is model
    assert result["accepted_pseudo_labels"] == 0
    assert result["rejected_uncertain_samples"] == 2
    assert len(adapter.replay_buffer) == 0


def test_safe_failure_preserves_previous_model_and_version():
    model = _train_real_xgb_on_member1_features()

    def broken_trainer(candidate, samples):
        raise RuntimeError("Simulated training failure")

    adapter = AdaptationPipeline(trainer=broken_trainer)
    result = adapter.run_adaptation(
        drift_event={"drift_detected": True},
        window_data={
            "window_id": "w_fail",
            "urls": [
                "https://www.google.com/search",
                "http://192.168.10.22/login/verify/account/password",
            ],
            "labels": None,
        },
        pipeline=model,
    )

    assert result["status"] == "failed"
    assert result["updated"] is False
    assert result["model"] is model
    assert result["pipeline"] is model
    assert result["model_version"] == "v0"
    assert result["samples_used"] == 0
    assert result["error"] is not None
    assert len(adapter.replay_buffer) == 0


def test_mismatched_urls_and_features_fails_safely():
    model = _train_real_xgb_on_member1_features()
    result = run_adaptation(
        drift_event={"drift_detected": True},
        window_data={
            "window_id": "w_bad",
            "urls": ["https://www.google.com"],
            "features": [],
            "labels": None,
        },
        pipeline=model,
    )
    assert result["status"] == "failed"
    assert result["updated"] is False
    assert result["model"] is model


def test_adversarial_transformations_are_unverified_offline_only():
    sample = {"url": "https://example.org/portal", "label": 0, "verified": True}
    variant = transform_url_sample(sample, transformation_type="param_padding")
    assert variant["verified"] is False
    assert variant["is_pseudo_label"] is False
    assert variant["label_source"] == "unverified_transformation"

    variants = generate_transformations([sample])
    assert len(variants) == 3
    assert all(v["verified"] is False for v in variants)
