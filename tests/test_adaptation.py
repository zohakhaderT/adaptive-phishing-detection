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
    test_config = AdaptationConfig(validation_enabled=False)
    reset_default_pipeline(config=test_config)
    yield
    reset_default_pipeline(config=test_config)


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



def test_transactional_failure_injection_stages_and_commits(tmp_path, monkeypatch):
    """F-06: failure at model staging, replay staging, model commit, or replay commit preserves all state."""
    import os

    model = _train_real_xgb_on_member1_features()
    replay_path = tmp_path / "replay.json"
    seed_buf = ReplayBuffer(capacity=10, storage_path=str(replay_path))
    seed_buf.add_sample({"url": "https://seed.example.org", "label": 0, "verified": True})
    seed_buf.save()
    initial_replay_bytes = replay_path.read_text(encoding="utf-8")

    window = {
        "window_id": "transaction-1",
        "urls": ["https://safe.example.org/docs", "http://bad-login.test/verify"],
        "labels": None,
    }
    probs = lambda X: np.array([[0.99, 0.01], [0.01, 0.99]])[:len(X)]

    def _assert_clean_state(adapter, updater, model_dir):
        assert updater.model is model
        assert updater.current_version == "v0"
        assert updater.version_counter == 0
        assert updater.sample_counts == {}
        assert len(adapter.replay_buffer) == 1
        assert adapter.replay_buffer.get_samples()[0]["url"] == "https://seed.example.org"
        assert replay_path.read_text(encoding="utf-8") == initial_replay_bytes
        assert (model_dir / "model_v0.joblib").exists()
        assert not (model_dir / "model_v1.joblib").exists()
        assert [p.name for p in model_dir.glob("*.tmp")] == []
        assert [p.name for p in tmp_path.glob("*.tmp")] == []

    # 1. Model staging failure
    m_dir1 = tmp_path / "models_stage_fail"
    up1 = ModelUpdater(base_estimator=model, model_storage_dir=str(m_dir1))
    ad1 = AdaptationPipeline(config=AdaptationConfig(replay_buffer_path=str(replay_path), validation_enabled=False), model_updater=up1)
    monkeypatch.setattr(up1, "_stage_model_version", lambda *a, **k: (_ for _ in ()).throw(OSError("model stage failed")))
    res1 = ad1.run_adaptation({"drift_detected": True}, window, pipeline=model, predict_proba=probs)
    assert res1["status"] == "failed" and res1["updated"] is False and res1["model"] is model
    _assert_clean_state(ad1, up1, m_dir1)

    # 2. Replay staging failure
    m_dir2 = tmp_path / "models_replay_stage_fail"
    up2 = ModelUpdater(base_estimator=model, model_storage_dir=str(m_dir2))
    ad2 = AdaptationPipeline(config=AdaptationConfig(replay_buffer_path=str(replay_path), validation_enabled=False), model_updater=up2)
    monkeypatch.setattr(ad2.replay_buffer, "stage_save", lambda *a, **k: (_ for _ in ()).throw(OSError("replay stage failed")))
    res2 = ad2.run_adaptation({"drift_detected": True}, window, pipeline=model, predict_proba=probs)
    assert res2["status"] == "failed" and res2["updated"] is False and res2["model"] is model
    _assert_clean_state(ad2, up2, m_dir2)

    # 3. Model commit failure (os.replace fails when committing model_v1)
    m_dir3 = tmp_path / "models_commit_fail"
    up3 = ModelUpdater(base_estimator=model, model_storage_dir=str(m_dir3))
    ad3 = AdaptationPipeline(config=AdaptationConfig(replay_buffer_path=str(replay_path), validation_enabled=False), model_updater=up3)
    real_replace = os.replace

    def fail_model_replace(src, dst):
        if "model_v1" in str(dst):
            raise OSError("model commit os.replace failed")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_model_replace)
    res3 = ad3.run_adaptation({"drift_detected": True}, window, pipeline=model, predict_proba=probs)
    assert res3["status"] == "failed" and res3["updated"] is False and res3["model"] is model
    _assert_clean_state(ad3, up3, m_dir3)

    # 4. Replay commit failure (os.replace fails on replay.json AFTER model commit -> must roll back model)
    m_dir4 = tmp_path / "models_replay_commit_fail"
    up4 = ModelUpdater(base_estimator=model, model_storage_dir=str(m_dir4))
    ad4 = AdaptationPipeline(config=AdaptationConfig(replay_buffer_path=str(replay_path), validation_enabled=False), model_updater=up4)

    def fail_replay_replace(src, dst):
        if str(dst) == str(replay_path):
            raise OSError("replay commit os.replace failed")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_replay_replace)
    res4 = ad4.run_adaptation({"drift_detected": True}, window, pipeline=model, predict_proba=probs)
    assert res4["status"] == "failed" and res4["updated"] is False and res4["model"] is model
    assert res4["model_version"] == "v0"
    _assert_clean_state(ad4, up4, m_dir4)


def test_replay_os_replace_failure_preserves_existing_file_and_cleans_tmp(tmp_path, monkeypatch):
    """F-16: os.replace failure during ReplayBuffer.save preserves prior replay.json and cleans .tmp."""
    import os

    replay_path = tmp_path / "replay.json"
    buf = ReplayBuffer(capacity=10, storage_path=str(replay_path))
    buf.add_sample({"url": "https://existing.example.org", "label": 0, "verified": True})
    buf.save()
    original_bytes = replay_path.read_text(encoding="utf-8")

    buf.add_sample({"url": "http://new-phish.example.test/login", "label": 1, "verified": True})
    monkeypatch.setattr(os, "replace", lambda src, dst: (_ for _ in ()).throw(OSError("disk full")))

    with pytest.raises(OSError, match="disk full"):
        buf.save()

    assert replay_path.read_text(encoding="utf-8") == original_bytes
    assert [p.name for p in tmp_path.iterdir()] == ["replay.json"]


def test_dataframe_feature_schema_is_validated_and_reordered():
    model = _train_real_xgb_on_member1_features()
    url = "https://www.wikipedia.org/wiki/Test"
    expected = extract_features(url)
    reversed_columns = list(reversed(FEATURE_COLUMNS))
    canonical_frame = pd.DataFrame([[expected[c] for c in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    shuffled_frame = pd.DataFrame([[expected[c] for c in reversed_columns]], columns=reversed_columns)

    canonical_rows = AdaptationPipeline._extract_feature_rows(canonical_frame, FEATURE_COLUMNS)
    shuffled_rows = AdaptationPipeline._extract_feature_rows(shuffled_frame, FEATURE_COLUMNS)
    assert shuffled_rows == canonical_rows

    extra_frame = shuffled_frame.copy()
    extra_frame["unexpected_extra_col"] = [99.0]
    with pytest.warns(UserWarning, match="unexpected extra"):
        extra_rows = AdaptationPipeline._extract_feature_rows(extra_frame, FEATURE_COLUMNS)
    assert extra_rows == canonical_rows

    adapter = AdaptationPipeline()
    bad_frame = shuffled_frame.drop(columns=[reversed_columns[0]])
    bad = adapter.run_adaptation(
        drift_event={"drift_detected": True},
        window_data={"urls": [url], "features": bad_frame, "labels": None},
        pipeline=model,
    )
    assert bad["status"] == "failed"
    assert "missing required columns" in bad["error"]


def test_non_canonical_data_payload_raises_error():
    model = _train_real_xgb_on_member1_features()
    adapter = AdaptationPipeline()
    bad_payload = {
        "window_id": "stream-envelope",
        "data": [{"url": "https://safe.example.org/docs"}],
    }
    with pytest.raises(ValueError, match="Unsupported window_data key 'data'"):
        adapter._validate_window_payload(bad_payload)

    result = adapter.run_adaptation(
        drift_event={"drift_detected": True},
        window_data=bad_payload,
        pipeline=model,
    )
    assert result["status"] == "failed"
    assert result["updated"] is False
    assert "data" in result["error"]


def test_label_mode_verified_eval_only_and_pseudo_rejects_ground_truth():
    """F-14: pseudo rejects ground-truth labels; verified evaluates only without training."""
    for non_binary in ("legitimate", "phishing", -1, 2, True, None):
        with pytest.raises(ValueError):
            validate_label(non_binary)

    with pytest.raises(ValueError, match="0.85"):
        AdaptationPipeline(config=AdaptationConfig(confidence_threshold=0.70))

    model = _train_real_xgb_on_member1_features()
    verified_adapter = AdaptationPipeline(config=AdaptationConfig(label_mode="verified", validation_enabled=False))
    eval_res = verified_adapter.run_adaptation(
        drift_event={"drift_detected": True},
        window_data={
            "window_id": "w_verified_gt",
            "urls": ["https://www.wikipedia.org/wiki/Python", "http://192.168.1.50/login"],
            "labels": [0, 1],
        },
        pipeline=model,
    )
    assert eval_res["status"] == "skipped"
    assert eval_res["updated"] is False
    assert eval_res["samples_used"] == 0
    assert eval_res["model"] is model
    assert eval_res["label_mode"] == "verified"
    assert eval_res["accepted_verified_labels"] == 2
    assert eval_res["evaluation_accuracy"] is not None
    assert len(verified_adapter.replay_buffer) == 0

    pseudo_adapter = AdaptationPipeline(config=AdaptationConfig(label_mode="pseudo", validation_enabled=False))
    rejected_gt = pseudo_adapter.run_adaptation(
        drift_event={"drift_detected": True},
        window_data={
            "window_id": "w_pseudo_gt_rejected",
            "urls": ["https://safe.example.org/docs", "http://bad-login.test/verify"],
            "labels": [0, 1],
        },
        pipeline=model,
    )
    assert rejected_gt["status"] == "failed"
    assert rejected_gt["updated"] is False
    assert rejected_gt["label_mode"] == "pseudo"
    assert rejected_gt["model"] is model

    performed_pseudo = pseudo_adapter.run_adaptation(
        drift_event={"drift_detected": True},
        window_data={
            "window_id": "w_pseudo",
            "urls": ["https://safe.example.org/docs", "http://bad-login.test/verify"],
            "labels": None,
        },
        pipeline=model,
        predict_proba=lambda X: np.array([[0.99, 0.01], [0.01, 0.99]])[:len(X)],
    )
    assert performed_pseudo["status"] == "performed"
    assert performed_pseudo["label_mode"] == "pseudo"
    assert performed_pseudo["accepted_pseudo_labels"] == 2
    assert performed_pseudo["accepted_verified_labels"] == 0


def test_single_class_pseudo_labels_skip_safely_with_labels_none():
    """F-14: single-class pseudo-labels with labels=None must skip and leave model unchanged."""
    model = _train_real_xgb_on_member1_features()
    adapter = AdaptationPipeline(config=AdaptationConfig(label_mode="pseudo", confidence_threshold=0.85))
    result = adapter.run_adaptation(
        drift_event={"drift_detected": True},
        window_data={
            "window_id": "w_single_class_pseudo",
            "urls": ["http://phish-a.test/login", "http://phish-b.test/verify"],
            "labels": None,
        },
        pipeline=model,
        predict_proba=lambda X: np.tile([0.02, 0.98], (len(X), 1)),
    )
    assert result["status"] == "skipped"
    assert result["updated"] is False
    assert result["model"] is model
    assert result["pipeline"] is model
    assert result["label_mode"] == "pseudo"
    assert result["samples_used"] == 0
    assert result["accepted_pseudo_labels"] == 2
    assert len(adapter.replay_buffer) == 0


def test_model_updater_distinguishes_errors_as_failed_vs_single_class_as_skipped():
    """F-16: invalid labels/features/unverified return 'failed'; single-class returns 'skipped'."""
    model = _train_real_xgb_on_member1_features()
    updater = ModelUpdater(base_estimator=model)

    single_class = updater.update(
        [{"url": "https://safe.example.org", "label": 0, "verified": True}]
    )
    assert single_class["status"] == "skipped"
    assert single_class["error"] is None

    bad_label = updater.update(
        [
            {"url": "https://safe.example.org", "label": 0, "verified": True},
            {"url": "http://bad.test", "label": 2, "verified": True},
        ]
    )
    assert bad_label["status"] == "failed"
    assert bad_label["error"] is not None

    bad_features = updater.update(
        [
            {"url": "https://safe.example.org", "label": 0, "verified": True, "features": [1.0, 2.0]},
            {"url": "http://bad.test", "label": 1, "verified": True},
        ]
    )
    assert bad_features["status"] == "failed"
    assert bad_features["error"] is not None


def test_fit_and_model_save_failures_preserve_state_and_return_failed(tmp_path, monkeypatch):
    model = _train_real_xgb_on_member1_features()
    window = {
        "window_id": "w_fail_inject",
        "urls": ["https://safe.example.org/docs", "http://bad-login.test/verify"],
        "labels": None,
    }
    probs = lambda X: np.array([[0.99, 0.01], [0.01, 0.99]])[:len(X)]

    # Fit failure inside ModelUpdater._fit_candidate
    updater_fit = ModelUpdater(base_estimator=model, model_storage_dir=str(tmp_path / "m_fit"))
    adapter_fit = AdaptationPipeline(model_updater=updater_fit)
    monkeypatch.setattr(
        updater_fit,
        "_fit_candidate",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("injected fit error")),
    )
    res_fit = adapter_fit.run_adaptation(
        drift_event={"drift_detected": True},
        window_data=window,
        pipeline=model,
        predict_proba=probs,
    )
    assert res_fit["status"] == "failed"
    assert res_fit["model"] is model
    assert res_fit["model_version"] == "v0"
    assert updater_fit.model is model
    assert updater_fit.current_version == "v0"
    assert len(adapter_fit.replay_buffer) == 0


def test_model_training_value_error_is_failure_not_validation_skip():
    class StubModel:
        feature_names_in_ = np.array(FEATURE_COLUMNS)
        classes_ = np.array([0, 1])

        def predict_proba(self, X):
            return np.tile([0.5, 0.5], (len(X), 1))

    updater = ModelUpdater(base_estimator=StubModel())
    sample0 = {
        "url": "https://safe.example.org",
        "label": 0,
        "verified": True,
    }
    sample1 = {
        "url": "http://bad-login.test",
        "label": 1,
        "verified": True,
    }
    result = updater.update(
        [sample0, sample1],
        trainer=lambda candidate, samples: (_ for _ in ()).throw(ValueError("trainer bug")),
    )
    assert result["status"] == "failed"
    assert result["error"] == "trainer bug"
    assert updater.current_version == "v0"
    assert updater.version_counter == 0


def test_yaml_config_loader_maps_adaptation_and_replay_settings(tmp_path):
    from adaptation import load_config_from_yaml

    config_file = tmp_path / "custom.yaml"
    config_file.write_text(
        """project:
  random_seed: 7
adaptation:
  confidence_threshold: 0.91
  min_samples_for_update: 4
replay:
  buffer_size: 23
  storage_path: state/replay.json
""",
        encoding="utf-8",
    )
    cfg = load_config_from_yaml(str(config_file))

    from adaptation.config import REPO_ROOT

    assert cfg.random_seed == 7
    assert cfg.confidence_threshold == 0.91
    assert cfg.min_samples_for_update == 4
    assert cfg.replay_buffer_capacity == 23
    assert cfg.replay_buffer_path == str(
        (REPO_ROOT / "state" / "replay.json").resolve()
    )



def test_replay_buffer_persists_and_reloads_across_instances(tmp_path):
    replay_path = tmp_path / "replay.json"
    first = ReplayBuffer(capacity=10, storage_path=str(replay_path))
    first.add_sample({
        "url": "https://verified.example.org",
        "label": 0,
        "verified": True,
    })
    first.save()

    restored = ReplayBuffer(capacity=10, storage_path=str(replay_path))
    assert restored.load() == 1
    assert len(restored) == 1
    assert restored.get_samples()[0]["url"] == "https://verified.example.org"


def test_declared_feature_column_schema_is_enforced():
    model = _train_real_xgb_on_member1_features()
    adapter = AdaptationPipeline()
    wrong_schema = list(FEATURE_COLUMNS)
    wrong_schema[0] = "not_url_length"
    result = adapter.run_adaptation(
        drift_event={"drift_detected": True},
        window_data={
            "urls": ["https://safe.example.org"],
            "features": [[0.0] * len(FEATURE_COLUMNS)],
            "feature_columns": wrong_schema,
            "labels": None,
        },
        pipeline=model,
    )
    assert result["status"] == "failed"
    assert "Declared feature_columns" in result["error"]


def test_analyst_verified_trains_and_improves_accuracy_on_shifted_data():
    """T2: analyst_verified trains on ~5% labelled drifted samples and improves hold-out accuracy."""
    from sklearn.metrics import accuracy_score

    rng = np.random.default_rng(42)

    def _make_unshifted(n_per_class: int) -> tuple[pd.DataFrame, np.ndarray]:
        legit = np.column_stack([
            rng.normal(25, 4, n_per_class),   # url_length
            rng.normal(12, 2, n_per_class),   # hostname_length
            rng.normal(6, 2, n_per_class),    # path_length
            rng.normal(0, 0.5, n_per_class),  # query_length
            rng.normal(1, 0.5, n_per_class),  # num_digits
            rng.normal(2, 0.4, n_per_class),  # num_dots
            np.zeros(n_per_class),
            np.zeros(n_per_class),
            np.zeros(n_per_class),
            np.zeros(n_per_class),
            rng.normal(2, 0.5, n_per_class),
            np.zeros(n_per_class),
            rng.normal(1, 0.3, n_per_class),
            np.zeros(n_per_class),
            np.ones(n_per_class),
            np.zeros(n_per_class),
        ])
        phish = np.column_stack([
            rng.normal(65, 6, n_per_class),   # url_length
            rng.normal(28, 4, n_per_class),   # hostname_length
            rng.normal(20, 4, n_per_class),   # path_length
            rng.normal(10, 3, n_per_class),   # query_length
            rng.normal(8, 2, n_per_class),    # num_digits
            rng.normal(4, 0.6, n_per_class),  # num_dots
            rng.normal(3, 1, n_per_class),
            np.zeros(n_per_class),
            np.zeros(n_per_class),
            np.zeros(n_per_class),
            rng.normal(4, 1, n_per_class),
            rng.normal(2, 0.5, n_per_class),
            rng.normal(3, 0.5, n_per_class),
            np.zeros(n_per_class),
            np.zeros(n_per_class),
            np.ones(n_per_class),
        ])
        X = pd.DataFrame(np.vstack([legit, phish]), columns=FEATURE_COLUMNS)
        y = np.array([0] * n_per_class + [1] * n_per_class)
        return X, y

    def _make_shifted(n_per_class: int) -> tuple[pd.DataFrame, np.ndarray]:
        # Concept/feature shift: legit URLs become longer with query params;
        # phishing URLs become shorter with https=1 and no classic suspicious keywords.
        legit = np.column_stack([
            rng.normal(75, 5, n_per_class),   # shifted longer url_length
            rng.normal(30, 3, n_per_class),
            rng.normal(25, 3, n_per_class),
            rng.normal(12, 2, n_per_class),
            rng.normal(6, 1.5, n_per_class),
            rng.normal(4, 0.5, n_per_class),
            np.zeros(n_per_class),
            np.zeros(n_per_class),
            np.zeros(n_per_class),
            np.zeros(n_per_class),
            rng.normal(4, 0.5, n_per_class),
            rng.normal(2, 0.5, n_per_class),
            rng.normal(2, 0.4, n_per_class),
            np.zeros(n_per_class),
            np.ones(n_per_class),
            np.zeros(n_per_class),
        ])
        phish = np.column_stack([
            rng.normal(22, 3, n_per_class),   # shifted shorter url_length
            rng.normal(11, 2, n_per_class),
            rng.normal(5, 1.5, n_per_class),
            rng.normal(0, 0.5, n_per_class),
            rng.normal(1, 0.5, n_per_class),
            rng.normal(2, 0.4, n_per_class),
            rng.normal(2, 0.5, n_per_class),
            np.zeros(n_per_class),
            np.zeros(n_per_class),
            np.zeros(n_per_class),
            rng.normal(2, 0.4, n_per_class),
            np.zeros(n_per_class),
            rng.normal(1, 0.3, n_per_class),
            np.zeros(n_per_class),
            np.ones(n_per_class),
            np.zeros(n_per_class),
        ])
        X = pd.DataFrame(np.vstack([legit, phish]), columns=FEATURE_COLUMNS)
        y = np.array([0] * n_per_class + [1] * n_per_class)
        return X, y

    X_train, y_train = _make_unshifted(80)
    base_model = XGBClassifier(
        n_estimators=15, max_depth=3, learning_rate=0.15, eval_metric="logloss", random_state=42
    )
    base_model.fit(X_train, y_train)

    X_win, y_win = _make_shifted(250)  # 500 rows
    X_hold, y_hold = _make_shifted(60)  # 120 hold-out rows

    before_acc = accuracy_score(y_hold, base_model.predict(X_hold))

    # Reveal ~5% analyst-verified labels (12 legit + 13 phish = 25/500)
    labels_budget: list = [None] * len(y_win)
    for idx in list(range(12)) + list(range(250, 263)):
        labels_budget[idx] = int(y_win[idx])

    adapter = AdaptationPipeline(
        config=AdaptationConfig(label_mode="analyst_verified", retrain_from_scratch=True, validation_enabled=False)
    )
    res = adapter.run_adaptation(
        drift_event={"drift_detected": True, "drift_score": 0.65, "window_id": "w_shift"},
        window_data={"window_id": "w_shift", "features": X_win, "urls": None, "labels": labels_budget},
        pipeline=base_model,
    )

    assert res["status"] == "performed"
    assert res["updated"] is True
    assert res["model_version"] == "v1"
    assert res["label_mode"] == "analyst_verified"
    assert res["accepted_verified_labels"] == 25
    assert res["accepted_pseudo_labels"] == 0
    assert res["unlabeled_ignored"] == 475
    assert res["evaluation_accuracy"] is not None

    after_acc = accuracy_score(y_hold, res["model"].predict(X_hold))
    assert after_acc > before_acc


def test_analyst_verified_ignores_unlabelled_rows_and_skips_without_labels():
    model = _train_real_xgb_on_member1_features()
    adapter = AdaptationPipeline(config=AdaptationConfig(label_mode="analyst_verified", validation_enabled=False))

    # All unlabeled -> skipped
    res_none = adapter.run_adaptation(
        drift_event={"drift_detected": True},
        window_data={
            "window_id": "w_no_labels",
            "urls": ["https://www.wikipedia.org/wiki/Python", "http://192.168.1.50/login"],
            "labels": None,
        },
        pipeline=model,
    )
    assert res_none["status"] == "skipped"
    assert res_none["updated"] is False
    assert res_none["label_mode"] == "analyst_verified"
    assert res_none["accepted_verified_labels"] == 0
    assert res_none["unlabeled_ignored"] == 2
    assert res_none["model"] is model

    # Mix of labeled + unlabeled -> trains only on labeled, ignores unlabeled
    res_mixed = adapter.run_adaptation(
        drift_event={"drift_detected": True},
        window_data={
            "window_id": "w_mixed",
            "urls": [
                "https://www.wikipedia.org/wiki/Python",
                "http://192.168.1.50/login",
                "https://docs.python.org/3/",
            ],
            "labels": [0, 1, None],
        },
        pipeline=model,
    )
    assert res_mixed["status"] == "performed"
    assert res_mixed["accepted_verified_labels"] == 2
    assert res_mixed["accepted_pseudo_labels"] == 0
    assert res_mixed["unlabeled_ignored"] == 1


def test_analyst_verified_single_class_labels_skip_safely():
    model = _train_real_xgb_on_member1_features()
    adapter = AdaptationPipeline(config=AdaptationConfig(label_mode="analyst_verified", validation_enabled=False))
    res = adapter.run_adaptation(
        drift_event={"drift_detected": True},
        window_data={
            "window_id": "w_single",
            "urls": ["http://192.168.1.50/login", "http://192.168.1.51/login"],
            "labels": [1, 1],
        },
        pipeline=model,
    )
    assert res["status"] == "skipped"
    assert res["updated"] is False
    assert res["error"] is None
    assert res["model"] is model
    assert res["label_mode"] == "analyst_verified"


def test_analyst_verified_rejects_invalid_labels():
    model = _train_real_xgb_on_member1_features()
    adapter = AdaptationPipeline(config=AdaptationConfig(label_mode="analyst_verified", validation_enabled=False))
    for bad_labels in ([0, 2], [-1, 1], ["phishing", 0]):
        res = adapter.run_adaptation(
            drift_event={"drift_detected": True},
            window_data={
                "window_id": "w_bad_lbl",
                "urls": ["https://www.wikipedia.org/wiki/Python", "http://192.168.1.50/login"],
                "labels": bad_labels,
            },
            pipeline=model,
        )
        assert res["status"] == "failed"
        assert res["updated"] is False
        assert res["error"] is not None
        assert res["model"] is model


def test_analyst_verified_rollback_on_replay_failure(tmp_path, monkeypatch):
    import os

    model = _train_real_xgb_on_member1_features()
    replay_path = tmp_path / "replay.json"
    model_dir = tmp_path / "models"
    updater = ModelUpdater(base_estimator=model, model_storage_dir=str(model_dir))
    adapter = AdaptationPipeline(
        config=AdaptationConfig(label_mode="analyst_verified", replay_buffer_path=str(replay_path), validation_enabled=False),
        model_updater=updater,
    )
    real_replace = os.replace

    def fail_replay_replace(src, dst):
        if str(dst) == str(replay_path):
            raise OSError("injected replay commit failure")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_replay_replace)
    res = adapter.run_adaptation(
        drift_event={"drift_detected": True},
        window_data={
            "window_id": "w_av_rb",
            "urls": ["https://www.wikipedia.org/wiki/Python", "http://192.168.1.50/login"],
            "labels": [0, 1],
        },
        pipeline=model,
    )
    assert res["status"] == "failed"
    assert res["updated"] is False
    assert res["model"] is model
    assert res["model_version"] == "v0"
    assert updater.model is model
    assert updater.current_version == "v0"
    assert updater.version_counter == 0
    assert len(adapter.replay_buffer) == 0
    assert not (model_dir / "model_v1.joblib").exists()


def test_pseudo_and_verified_modes_unchanged_regression():
    model = _train_real_xgb_on_member1_features()
    urls = ["https://safe.example.org/docs", "http://bad-login.test/verify"]

    pseudo_adapter = AdaptationPipeline(config=AdaptationConfig(label_mode="pseudo", validation_enabled=False))
    res_p_gt = pseudo_adapter.run_adaptation(
        {"drift_detected": True}, {"window_id": "p1", "urls": urls, "labels": [0, 1]}, pipeline=model
    )
    assert res_p_gt["status"] == "failed"

    res_p_ok = pseudo_adapter.run_adaptation(
        {"drift_detected": True},
        {"window_id": "p2", "urls": urls, "labels": None},
        pipeline=model,
        predict_proba=lambda X: np.array([[0.99, 0.01], [0.01, 0.99]])[:len(X)],
    )
    assert res_p_ok["status"] == "performed"

    verified_adapter = AdaptationPipeline(config=AdaptationConfig(label_mode="verified", validation_enabled=False))
    res_v = verified_adapter.run_adaptation(
        {"drift_detected": True}, {"window_id": "v1", "urls": urls, "labels": [0, 1]}, pipeline=model
    )
    assert res_v["status"] == "skipped"
    assert res_v["evaluation_accuracy"] is not None


def test_commit_phase_replay_save_failure_rolls_back_committed_model(tmp_path, monkeypatch):
    """T3: commit_staged_save raising AFTER commit_staged_update succeeds restores all state and files."""
    model = _train_real_xgb_on_member1_features()
    replay_path = tmp_path / "replay.json"
    model_dir = tmp_path / "models"
    updater = ModelUpdater(base_estimator=model, model_storage_dir=str(model_dir))
    adapter = AdaptationPipeline(
        config=AdaptationConfig(label_mode="analyst_verified", replay_buffer_path=str(replay_path), validation_enabled=False),
        model_updater=updater,
    )

    commit_calls = []
    orig_commit_model = updater.commit_staged_update

    def tracked_commit_model(staged):
        res = orig_commit_model(staged)
        commit_calls.append(res["model_path"])
        return res

    monkeypatch.setattr(updater, "commit_staged_update", tracked_commit_model)
    monkeypatch.setattr(
        adapter.replay_buffer,
        "commit_staged_save",
        lambda *a, **k: (_ for _ in ()).throw(OSError("commit_staged_save failed")),
    )

    res = adapter.run_adaptation(
        drift_event={"drift_detected": True},
        window_data={
            "window_id": "w_commit_phase",
            "urls": ["https://www.wikipedia.org/wiki/Python", "http://192.168.1.50/login"],
            "labels": [0, 1],
        },
        pipeline=model,
    )
    assert len(commit_calls) == 1
    assert res["status"] == "failed"
    assert res["updated"] is False
    assert res["model"] is model
    assert res["model_version"] == "v0"
    assert updater.model is model
    assert updater.current_version == "v0"
    assert updater.version_counter == 0
    assert updater.sample_counts == {}
    assert len(adapter.replay_buffer) == 0
    assert not (model_dir / "model_v1.joblib").exists()
    assert [p.name for p in tmp_path.glob("*.tmp")] == []


# Phase 3: independent candidate validation gate.
def test_validation_gate_accepts_strict_macro_f1_gain():
    from adaptation.validation import evaluate_candidate

    class FixedProbabilityModel:
        classes_ = np.array([0, 1])

        def __init__(self, probabilities):
            self.probabilities = np.asarray(probabilities, dtype=float)

        def predict_proba(self, X):
            return self.probabilities[:len(X)]

    validation = pd.DataFrame({"feature": [0, 1, 2, 3], "label": [0, 0, 1, 1]})
    incumbent = FixedProbabilityModel([[0.9, 0.1], [0.4, 0.6], [0.4, 0.6], [0.1, 0.9]])
    candidate = FixedProbabilityModel([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])
    result = evaluate_candidate(incumbent, candidate, validation, ["feature"])
    assert result["accepted"] is True
    assert result["deltas"]["macro_f1"] >= 0.01


def test_validation_gate_rejects_no_macro_f1_improvement():
    from adaptation.validation import evaluate_candidate

    class FixedProbabilityModel:
        classes_ = np.array([0, 1])

        def __init__(self, probabilities):
            self.probabilities = np.asarray(probabilities, dtype=float)

        def predict_proba(self, X):
            return self.probabilities[:len(X)]

    validation = pd.DataFrame({"feature": [0, 1, 2, 3], "label": [0, 0, 1, 1]})
    probs = [[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]]
    result = evaluate_candidate(
        FixedProbabilityModel(probs), FixedProbabilityModel(probs), validation, ["feature"]
    )
    assert result["accepted"] is False
    assert result["checks"]["macro_f1_improved"] is False


def test_validation_gate_rejects_phishing_recall_regression():
    from adaptation.validation import evaluate_candidate

    class FixedProbabilityModel:
        classes_ = np.array([0, 1])

        def __init__(self, probabilities):
            self.probabilities = np.asarray(probabilities, dtype=float)

        def predict_proba(self, X):
            return self.probabilities[:len(X)]

    validation = pd.DataFrame({"feature": range(6), "label": [0, 0, 0, 1, 1, 1]})
    incumbent = FixedProbabilityModel([[.9,.1], [.9,.1], [.9,.1], [.1,.9], [.1,.9], [.1,.9]])
    candidate = FixedProbabilityModel([[.9,.1], [.9,.1], [.9,.1], [.9,.1], [.9,.1], [.1,.9]])
    result = evaluate_candidate(incumbent, candidate, validation, ["feature"])
    assert result["accepted"] is False
    assert result["checks"]["phishing_recall_preserved"] is False


def test_validation_gate_rejects_non_finite_probabilities():
    from adaptation.validation import evaluate_candidate

    class FixedProbabilityModel:
        classes_ = np.array([0, 1])

        def __init__(self, probabilities):
            self.probabilities = np.asarray(probabilities, dtype=float)

        def predict_proba(self, X):
            return np.tile(self.probabilities, (len(X), 1))

    validation = pd.DataFrame({"feature": [0, 1], "label": [0, 1]})
    valid = FixedProbabilityModel([0.5, 0.5])
    invalid = FixedProbabilityModel([np.nan, np.nan])
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_candidate(valid, invalid, validation, ["feature"])


def test_pipeline_rejects_candidate_before_commit_and_preserves_replay(tmp_path, monkeypatch):
    from adaptation.validation import evaluate_candidate  # noqa: F401 - verifies module import

    class FixedProbabilityModel:
        feature_names_in_ = np.array(FEATURE_COLUMNS)
        classes_ = np.array([0, 1])

        def __init__(self, invert=False):
            self.invert = invert

        def predict_proba(self, X):
            values = np.asarray(X[FEATURE_COLUMNS[0]], dtype=float)
            phish = (values >= 0.5).astype(float)
            if self.invert:
                phish = 1.0 - phish
            return np.column_stack([1.0 - phish, phish])

    validation_path = tmp_path / "validation.csv"
    validation = pd.DataFrame(np.zeros((4, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    validation[FEATURE_COLUMNS[0]] = [0.0, 0.1, 0.9, 1.0]
    validation["label"] = [0, 0, 1, 1]
    validation.to_csv(validation_path, index=False)

    incumbent = FixedProbabilityModel(invert=False)
    updater = ModelUpdater(base_estimator=incumbent)
    adapter = AdaptationPipeline(
        config=AdaptationConfig(
            label_mode="analyst_verified", validation_enabled=True,
            validation_data_path=str(validation_path),
        ),
        model_updater=updater,
    )
    candidate = FixedProbabilityModel(invert=True)
    aborted = []
    committed = []
    monkeypatch.setattr(updater, "prepare_update", lambda **kwargs: {
        "success": True, "candidate": candidate, "temp_path": "", "target_path": "",
        "new_version": "v1", "previous_version": "v0", "counts": {}, "total_samples": 2,
    })
    monkeypatch.setattr(updater, "abort_staged_update", lambda staged: aborted.append(True))
    monkeypatch.setattr(updater, "commit_staged_update", lambda staged: committed.append(True))

    incoming = pd.DataFrame(np.zeros((2, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    incoming[FEATURE_COLUMNS[0]] = [0.0, 1.0]
    result = adapter.run_adaptation(
        {"drift_detected": True},
        {"window_id": "validation-reject", "features": incoming, "urls": None, "labels": [0, 1]},
        pipeline=incumbent,
    )
    assert result["status"] == "skipped"
    assert result["updated"] is False
    assert result["model"] is incumbent
    assert result["validation_result"]["accepted"] is False
    assert aborted == [True]
    assert committed == []
    assert len(adapter.replay_buffer) == 0



def test_pipeline_commits_candidate_that_passes_validation(tmp_path, monkeypatch):
    class FixedProbabilityModel:
        feature_names_in_ = np.array(FEATURE_COLUMNS)
        classes_ = np.array([0, 1])

        def __init__(self, invert=False):
            self.invert = invert

        def predict_proba(self, X):
            values = np.asarray(X[FEATURE_COLUMNS[0]], dtype=float)
            phish = (values >= 0.5).astype(float)
            if self.invert:
                phish = 1.0 - phish
            return np.column_stack([1.0 - phish, phish])

    validation_path = tmp_path / "validation.csv"
    validation = pd.DataFrame(
        np.zeros((4, len(FEATURE_COLUMNS))),
        columns=FEATURE_COLUMNS,
    )
    validation[FEATURE_COLUMNS[0]] = [0.0, 0.1, 0.9, 1.0]
    validation["label"] = [0, 0, 1, 1]
    validation.to_csv(validation_path, index=False)

    # Incumbent is deliberately incorrect; candidate is correct.
    incumbent = FixedProbabilityModel(invert=True)
    candidate = FixedProbabilityModel(invert=False)

    updater = ModelUpdater(base_estimator=incumbent)
    adapter = AdaptationPipeline(
        config=AdaptationConfig(
            label_mode="analyst_verified",
            validation_enabled=True,
            validation_data_path=str(validation_path),
        ),
        model_updater=updater,
    )

    aborted = []
    committed = []

    monkeypatch.setattr(
        updater,
        "prepare_update",
        lambda **kwargs: {
            "success": True,
            "candidate": candidate,
            "temp_path": "",
            "target_path": "",
            "new_version": "v1",
            "previous_version": "v0",
            "counts": {},
            "total_samples": 2,
        },
    )

    monkeypatch.setattr(
        updater,
        "abort_staged_update",
        lambda staged: aborted.append(True),
    )

    def fake_commit(staged):
        committed.append(True)
        return {
            "model": candidate,
            "model_path": "",
            "current_version": "v1",
            "previous_version": "v0",
            "samples_used": 2,
            "new_samples_used": 2,
            "replay_samples_used": 0,
            "reason": "Candidate passed validation and was committed.",
        }

    monkeypatch.setattr(updater, "commit_staged_update", fake_commit)

    incoming = pd.DataFrame(
        np.zeros((2, len(FEATURE_COLUMNS))),
        columns=FEATURE_COLUMNS,
    )
    incoming[FEATURE_COLUMNS[0]] = [0.0, 1.0]

    result = adapter.run_adaptation(
        {"drift_detected": True},
        {
            "window_id": "validation-accept",
            "features": incoming,
            "urls": None,
            "labels": [0, 1],
        },
        pipeline=incumbent,
    )

    assert result["status"] == "performed"
    assert result["updated"] is True
    assert result["model"] is candidate
    assert result["model_version"] == "v1"
    assert result["validation_result"]["accepted"] is True
    assert committed == [True]
    assert aborted == []


# Phase 1 completion: N2 acceptance safeguards.
def test_validation_reports_balanced_accuracy_and_per_class_metrics():
    from adaptation.validation import evaluate_candidate

    class FixedModel:
        classes_ = np.array([0, 1])

        def predict_proba(self, X):
            return np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])

    frame = pd.DataFrame({"feature": [0, 1, 2, 3], "label": [0, 0, 1, 1]})
    result = evaluate_candidate(FixedModel(), FixedModel(), frame, ["feature"])
    metrics = result["candidate_metrics"]
    assert metrics["balanced_accuracy"] == 1.0
    assert metrics["per_class"]["legitimate"]["recall"] == 1.0
    assert metrics["per_class"]["phishing"]["recall"] == 1.0
    assert "balanced_accuracy_not_regressed" in result["checks"]


def test_pseudo_label_balance_guard_rejects_one_sided_batch():
    class OneSidedModel:
        feature_names_in_ = np.array(FEATURE_COLUMNS)
        classes_ = np.array([0, 1])

        def predict_proba(self, X):
            return np.tile([0.99, 0.01], (len(X), 1))

    model = OneSidedModel()
    adapter = AdaptationPipeline(
        config=AdaptationConfig(
            label_mode="pseudo",
            pseudo_label_max_class_imbalance_ratio=2.0,
        )
    )
    incoming = pd.DataFrame(np.zeros((4, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    result = adapter.run_adaptation(
        {"drift_detected": True},
        {"window_id": "one-sided-pseudo-batch", "features": incoming, "urls": None, "labels": None},
        pipeline=model,
    )
    assert result["status"] == "skipped"
    assert result["updated"] is False
    assert result["model"] is model
    assert result["accepted_pseudo_labels"] == 4
    assert result["rejected_pseudo_labels"] == 4
    assert result["pseudo_label_metrics"]["confidence_accepted_count"] == 4
    assert result["pseudo_label_metrics"]["accepted_for_training_count"] == 0
    assert result["pseudo_label_metrics"]["balance_guard_passed"] is False
    assert len(adapter.replay_buffer) == 0


def test_pseudo_label_balance_ratio_is_configurable():
    with pytest.raises(ValueError, match="finite and >= 1.0"):
        AdaptationConfig(pseudo_label_max_class_imbalance_ratio=0.9)
    config = AdaptationConfig(pseudo_label_max_class_imbalance_ratio=2.5)
    assert config.pseudo_label_max_class_imbalance_ratio == 2.5


def test_oracle_pseudo_label_accuracy_is_evaluation_only():
    from evaluation.metrics import evaluate_pseudo_label_quality

    report = evaluate_pseudo_label_quality(
        pseudo_labels=[0, 0, 1, 1],
        oracle_labels=[0, 1, 1, 1],
    )
    assert report["pseudo_label_accuracy"] == 0.75
    assert report["correct_count"] == 3
    assert report["sample_count"] == 4


def test_n2_confidently_wrong_candidate_is_rejected_by_trusted_validation(tmp_path, monkeypatch):
    class ConfidentlyWrongModel:
        feature_names_in_ = np.array(FEATURE_COLUMNS)
        classes_ = np.array([0, 1])

        def predict_proba(self, X):
            values = np.asarray(X[FEATURE_COLUMNS[0]], dtype=float)
            wrong_phish = (values < 0.5).astype(float)
            return np.column_stack([1.0 - wrong_phish, wrong_phish])

    validation_path = tmp_path / "trusted_validation.csv"
    validation = pd.DataFrame(np.zeros((4, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    validation[FEATURE_COLUMNS[0]] = [0.0, 0.1, 0.9, 1.0]
    validation["label"] = [0, 0, 1, 1]
    validation.to_csv(validation_path, index=False)

    incumbent = ConfidentlyWrongModel()
    candidate = ConfidentlyWrongModel()
    updater = ModelUpdater(base_estimator=incumbent)
    adapter = AdaptationPipeline(
        config=AdaptationConfig(
            label_mode="pseudo",
            validation_enabled=True,
            validation_data_path=str(validation_path),
            pseudo_label_max_class_imbalance_ratio=2.0,
        ),
        model_updater=updater,
    )
    committed = []
    aborted = []
    monkeypatch.setattr(updater, "prepare_update", lambda **kwargs: {
        "success": True, "candidate": candidate, "temp_path": "", "target_path": "",
        "new_version": "v1", "previous_version": "v0", "counts": {}, "total_samples": 4,
    })
    monkeypatch.setattr(updater, "commit_staged_update", lambda staged: committed.append(True))
    monkeypatch.setattr(updater, "abort_staged_update", lambda staged: aborted.append(True))

    incoming = pd.DataFrame(np.zeros((4, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    incoming[FEATURE_COLUMNS[0]] = [0.0, 0.1, 0.9, 1.0]
    result = adapter.run_adaptation(
        {"drift_detected": True},
        {"window_id": "N2-confidently-wrong", "features": incoming, "urls": None, "labels": None},
        pipeline=incumbent,
    )

    assert result["status"] == "skipped"
    assert result["updated"] is False
    assert result["model"] is incumbent
    assert result["accepted_pseudo_labels"] == 4
    assert result["pseudo_label_metrics"]["balance_guard_passed"] is True
    assert result["validation_result"]["accepted"] is False
    assert result["validation_result"]["candidate_metrics"]["balanced_accuracy"] == 0.0
    assert committed == []
    assert aborted == [True]
    assert len(adapter.replay_buffer) == 0

def test_pipeline_preserves_injected_empty_replay_buffer():
    from adaptation.replay_buffer import ReplayBuffer

    replay = ReplayBuffer(capacity=100)

    adapter = AdaptationPipeline(
        config=AdaptationConfig(),
        replay_buffer=replay,
    )

    assert adapter.replay_buffer is replay
    assert len(adapter.replay_buffer) == 0


def test_verified_record_preserves_window_label_provenance():
    """Verified incoming records retain supplied provenance and verification method."""
    adapter = AdaptationPipeline(config=AdaptationConfig(validation_enabled=False))
    urls = [
        "https://docs.python.org/3/library/",
        "https://www.wikipedia.org/wiki/Computer_science",
    ]

    verified, unlabeled = adapter._prepare_incoming_records(
        {
            "window_id": "provenance-scalar",
            "urls": urls,
            "labels": [0, 1],
            "label_source": "analyst_review",
            "verification_method": "manual_review",
        },
        FEATURE_COLUMNS,
    )

    assert unlabeled == []
    assert [record["label_source"] for record in verified] == [
        "analyst_review",
        "analyst_review",
    ]
    assert [record["verification_method"] for record in verified] == [
        "manual_review",
        "manual_review",
    ]
    assert all(record["verified"] is True for record in verified)
    assert all(record["is_pseudo_label"] is False for record in verified)


def test_verified_record_accepts_per_row_provenance():
    """Per-row provenance metadata remains aligned with its corresponding label."""
    adapter = AdaptationPipeline(config=AdaptationConfig(validation_enabled=False))
    verified, unlabeled = adapter._prepare_incoming_records(
        {
            "window_id": "provenance-per-row",
            "urls": [
                "https://docs.python.org/3/library/",
                "https://www.wikipedia.org/wiki/Computer_science",
            ],
            "labels": [0, 1],
            "label_source": ["trusted_feed", "analyst_review"],
            "verification_method": ["feed_validation", "manual_review"],
        },
        FEATURE_COLUMNS,
    )

    assert unlabeled == []
    assert [record["label_source"] for record in verified] == [
        "trusted_feed",
        "analyst_review",
    ]
    assert [record["verification_method"] for record in verified] == [
        "feed_validation",
        "manual_review",
    ]


def test_verified_record_rejects_mismatched_provenance_lengths():
    """Per-row provenance arrays must match the number of incoming samples."""
    adapter = AdaptationPipeline(config=AdaptationConfig(validation_enabled=False))
    with pytest.raises(ValueError, match="label_source values"):
        adapter._prepare_incoming_records(
            {
                "window_id": "provenance-length-mismatch",
                "urls": [
                    "https://docs.python.org/3/library/",
                    "https://www.wikipedia.org/wiki/Computer_science",
                ],
                "labels": [0, 1],
                "label_source": ["analyst_review"],
            },
            FEATURE_COLUMNS,
        )


def test_validation_gate_defaults_and_blocks_missing_or_errored_validation(tmp_path):
    """M3: validation_enabled=False by default; when enabled, missing/errored/rejected validation blocks update."""
    cfg = AdaptationConfig()
    assert cfg.validation_enabled is False
    cfg.validation_enabled = True
    assert cfg.validation_data_path is not None
    assert cfg.validation_data_path.endswith("validation.csv")

    model = _train_real_xgb_on_member1_features()
    window = {
        "window_id": "val_gate_block",
        "urls": ["https://safe.example.org/docs", "http://bad-login.test/verify"],
        "labels": [0, 1],
    }

    # Missing validation file -> no update
    missing_cfg = AdaptationConfig(
        label_mode="analyst_verified",
        validation_enabled=True,
        validation_data_path=str(tmp_path / "does_not_exist.csv"),
    )
    adapter_missing = AdaptationPipeline(config=missing_cfg, model_updater=ModelUpdater(base_estimator=model))
    res_missing = adapter_missing.run_adaptation({"drift_detected": True}, window, pipeline=model)
    assert res_missing["updated"] is False
    assert res_missing["model"] is model

    # Errored (corrupt) validation file -> no update
    bad_csv = tmp_path / "bad_validation.csv"
    bad_csv.write_text("col_a,col_b\n1,2\n", encoding="utf-8")
    err_cfg = AdaptationConfig(
        label_mode="analyst_verified",
        validation_enabled=True,
        validation_data_path=str(bad_csv),
    )
    adapter_err = AdaptationPipeline(config=err_cfg, model_updater=ModelUpdater(base_estimator=model))
    res_err = adapter_err.run_adaptation({"drift_detected": True}, window, pipeline=model)
    assert res_err["updated"] is False
    assert res_err["model"] is model

def test_real_adaptation_pipeline_with_default_validation(tmp_path):
    """Run the real adaptation pipeline with default validation on drifted data."""
    import joblib
    import math
    from adaptation.config import load_config_from_yaml

    config = load_config_from_yaml("config.yaml")
    assert config.validation_enabled is False
    config.validation_enabled = True
    config.model_storage_dir = str(tmp_path / "models")
    config.replay_buffer_path = str(tmp_path / "replay.csv")
    config.label_mode = "analyst_verified"
    config.replay_sample_limit = 1000

    base_model = joblib.load("data/validation/baseline_validation_safe.joblib")
    drift_df = pd.read_csv("data/validation/validation_drift.csv")
    pos = drift_df[drift_df["label"] == 1].sample(n=200, random_state=42)
    neg = drift_df[drift_df["label"] == 0].sample(n=200, random_state=42)
    batch_df = pd.concat([pos, neg], ignore_index=True)

    feature_cols = [c for c in batch_df.columns if c != "label"]
    X_batch = batch_df[feature_cols]
    y_batch = batch_df["label"].to_numpy(dtype=int)

    probs_before = np.asarray(base_model.predict_proba(X_batch), dtype=float)

    updater = ModelUpdater(base_estimator=base_model)
    adapter = AdaptationPipeline(config=config, model_updater=updater)

    # Seed replay buffer with balanced original-distribution samples from development_seed.json
    import json
    from pathlib import Path
    seed_rows = json.loads(Path("data/replay/development_seed.json").read_text(encoding="utf-8"))
    replay_seed = [
        {
            "features": {col: float(val) for col, val in zip(r["feature_columns"], r["features"])},
            "label": int(r["label"]),
            "label_source": "analyst_review",
            "verified": True,
        }
        for r in seed_rows
    ]
    adapter.replay_buffer.add_samples(replay_seed)

    result = adapter.run_adaptation(
        {"drift_detected": True},
        {
            "window_id": "real-drift-test-1",
            "features": X_batch,
            "urls": None,
            "labels": y_batch,
            "label_source": ["analyst_review"] * len(batch_df),
        },
        pipeline=base_model,
    )

    assert result["updated"] is True, f"Expected update >= 1, got reason: {result.get('reason')}"
    adapted_model = result["model"]
    probs_after = np.asarray(adapted_model.predict_proba(X_batch), dtype=float)
    assert not np.allclose(probs_before, probs_after), "Model predictions did not change after update"

    vr = result["validation_result"]
    assert vr is not None and vr["accepted"] is True
    assert vr["checks"]["drift_macro_f1_improved"] is True
    assert vr["checks"]["fixed_macro_f1_anchored"] is True

    for metric_group in (vr["incumbent_metrics"], vr["candidate_metrics"], vr["drift_metrics"]["incumbent"], vr["drift_metrics"]["candidate"]):
        for key in ("macro_f1", "balanced_accuracy", "legitimate_recall", "phishing_recall", "accuracy"):
            val = float(metric_group[key])
            assert math.isfinite(val) and 0.0 <= val <= 1.0, f"Invalid metric {key}={val}"


def test_feature_parity_and_label_convention():
    """Verify M3 feature_adapter matches baseline model feature names, order, types, and label convention."""
    import joblib
    from sklearn.metrics import f1_score
    from adaptation.feature_adapter import extract_url_feature_dict, resolve_feature_columns

    base_model = joblib.load("data/validation/baseline_validation_safe.joblib")
    expected_cols = list(base_model.feature_names_in_)
    resolved_cols = resolve_feature_columns(base_model)
    assert resolved_cols == expected_cols

    val_df = pd.read_csv("data/validation/validation.csv")
    sub = pd.concat(
        [val_df[val_df["label"] == 1].sample(200, random_state=42), val_df[val_df["label"] == 0].sample(200, random_state=42)],
        ignore_index=True,
    )
    X_dev = sub[expected_cols].astype(float)
    assert list(X_dev.columns) == expected_cols
    assert np.isfinite(X_dev.to_numpy(dtype=float)).all()

    y_canonical = sub["label"].to_numpy(dtype=int)
    preds = base_model.predict(X_dev)
    assert f1_score(y_canonical, preds, average="macro") >= 0.98

    # Also verify extract_url_feature_dict produces finite aligned features for raw URLs
    sample_feats = extract_url_feature_dict("https://www.example.com/login", expected_cols)
    assert list(sample_feats.keys()) == expected_cols
    assert all(np.isfinite(float(v)) for v in sample_feats.values())



def test_lookalike_url_feature_extraction_and_scoring():
    """Verify finite feature extraction and valid probability output for lookalike URLs.
    Note: Does NOT claim successful phishing detection of paypa1-secure.com or sbi-kyc-update.in."""
    import joblib
    from adaptation.feature_adapter import extract_url_feature_dict, resolve_feature_columns

    base_model = joblib.load("data/validation/baseline_validation_safe.joblib")
    cols = resolve_feature_columns(base_model)
    lookalikes = [
        "https://www.paypa1-secure.com/login/verify",
        "https://www.sbi-kyc-update.in/auth/session",
    ]
    rows = [extract_url_feature_dict(u, cols) for u in lookalikes]
    X = pd.DataFrame(rows)[cols].astype(float)
    assert list(X.columns) == cols
    assert np.isfinite(X.to_numpy(dtype=float)).all()
    probs = np.asarray(base_model.predict_proba(X), dtype=float)
    assert probs.shape == (2, 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_independent_url_feature_extraction_and_scoring():
    """Verify finite feature extraction and valid probability output for varied legitimate and lookalike URLs.
    Note: Checks schema/numeric validity only; does not assert phishing classification."""
    import joblib
    from adaptation.feature_adapter import extract_url_feature_dict, resolve_feature_columns

    base_model = joblib.load("data/validation/baseline_validation_safe.joblib")
    cols = resolve_feature_columns(base_model)
    independent_urls = [
        "https://www.wikipedia.org/wiki/Phishing",
        "https://docs.python.org/3/library/urllib.html",
        "https://www.bbc.com/news",
        "https://github.com/python/cpython",
        "https://paypa1-secure.com/login/verify",
        "http://sbi-kyc-update.in/auth/session",
        "https://micr0soft-support-login.com/auth",
        "http://arnazon-order-confirm.net/track",
    ]
    X_ext = pd.DataFrame([extract_url_feature_dict(u, cols) for u in independent_urls])[cols].astype(float)
    assert np.isfinite(X_ext.to_numpy(dtype=float)).all()
    probs = np.asarray(base_model.predict_proba(X_ext), dtype=float)
    assert probs.shape == (len(independent_urls), 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_end_to_end_25_label_budget_accepts_useful_and_rejects_unsafe(tmp_path):
    """End-to-end test using 25-label budget: accepts useful drift update and rejects unsafe poisoned update."""
    import json
    from pathlib import Path
    from types import SimpleNamespace
    import joblib
    from adaptation.config import load_config_from_yaml
    from main_pipeline import reveal_labels

    config = load_config_from_yaml("config.yaml")
    config.validation_enabled = True
    config.model_storage_dir = str(tmp_path / "models")
    config.replay_buffer_path = str(tmp_path / "replay.csv")
    config.label_mode = "analyst_verified"
    config.replay_sample_limit = 1000

    base_model = joblib.load("data/validation/baseline_validation_safe.joblib")
    drift_df = pd.read_csv("data/validation/validation_drift.csv")
    pos = drift_df[drift_df["label"] == 1].sample(n=250, random_state=42)
    neg = drift_df[drift_df["label"] == 0].sample(n=250, random_state=42)
    win_df = pd.concat([pos, neg], ignore_index=True)
    feature_cols = [c for c in win_df.columns if c != "label"]
    X_win = win_df[feature_cols]
    y_win = win_df["label"].reset_index(drop=True)

    # 25-label budget via reproducible seeded random sampling (5% of 500 = 25)
    cfg = SimpleNamespace(seed=42, min_labels=20, label_budget=0.05)
    p_dummy = np.full(len(y_win), 0.5)

    updater = ModelUpdater(base_estimator=base_model)
    adapter = AdaptationPipeline(config=config, model_updater=updater)
    seed_rows = json.loads(Path("data/replay/development_seed.json").read_text(encoding="utf-8"))
    adapter.replay_buffer.add_samples([
        {
            "features": {col: float(val) for col, val in zip(r["feature_columns"], r["features"])},
            "label": int(r["label"]),
            "label_source": "analyst_review",
            "verified": True,
        }
        for r in seed_rows
    ])

    # Run two 25-label budget windows so the candidate has enough drifted signal to improve drift macro-F1
    accepted_any = False
    for wid in (1, 2, 3, 4):
        revealed = reveal_labels(y_win, p_dummy, cfg, seed_offset=wid)
        assert int(revealed.notna().sum()) == 25
        mask = revealed.notna().to_numpy()
        X_labeled = X_win.iloc[mask]
        y_labeled = revealed.iloc[mask].to_numpy(dtype=int)
        useful_res = adapter.run_adaptation(
            {"drift_detected": True},
            {
                "window_id": f"e2e-25-useful-{wid}",
                "features": X_labeled,
                "urls": None,
                "labels": y_labeled,
                "label_source": ["analyst_review"] * len(y_labeled),
            },
            pipeline=base_model,
        )
        if useful_res["updated"]:
            accepted_any = True
    assert accepted_any is True, f"Expected at least one useful 25-label update to be accepted, last reason: {useful_res.get('reason')}"

    # Now test an unsafe update with flipped labels on the same 25-label budget
    unsafe_res = adapter.run_adaptation(
        {"drift_detected": True},
        {
            "window_id": "e2e-25-unsafe",
            "features": X_labeled,
            "urls": None,
            "labels": 1 - y_labeled,
            "label_source": ["analyst_review"] * len(y_labeled),
        },
        pipeline=base_model,
    )
    assert unsafe_res["updated"] is False, "Expected poisoned 25-label update to be rejected by validation gate"


def test_validation_disabled_allows_experimental_update(tmp_path):
    """Verify that default validation_enabled=False allows experimental updates without the validation gate."""
    import joblib
    from adaptation.config import load_config_from_yaml

    config = load_config_from_yaml("config.yaml")
    assert config.validation_enabled is False
    config.model_storage_dir = str(tmp_path / "models")
    config.replay_buffer_path = str(tmp_path / "replay.csv")
    config.label_mode = "analyst_verified"

    base_model = joblib.load("data/validation/baseline_validation_safe.joblib")
    drift_df = pd.read_csv("data/validation/validation_drift.csv")
    pos = drift_df[drift_df["label"] == 1].sample(n=25, random_state=42)
    neg = drift_df[drift_df["label"] == 0].sample(n=25, random_state=42)
    batch_df = pd.concat([pos, neg], ignore_index=True)
    feature_cols = [c for c in batch_df.columns if c != "label"]

    updater = ModelUpdater(base_estimator=base_model)
    adapter = AdaptationPipeline(config=config, model_updater=updater)
    res = adapter.run_adaptation(
        {"drift_detected": True},
        {
            "window_id": "val-disabled-exp",
            "features": batch_df[feature_cols],
            "urls": None,
            "labels": batch_df["label"].to_numpy(dtype=int),
            "label_source": ["analyst_review"] * len(batch_df),
        },
        pipeline=base_model,
    )
    assert res["updated"] is True
