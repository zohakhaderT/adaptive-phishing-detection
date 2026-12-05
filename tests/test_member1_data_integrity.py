"""Data/artifact integrity checks for Member 1 (no XGBoost required unless noted)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features.feature_extractor import FEATURE_COLUMNS, extract_features

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "processed" / "features.csv"
SPLITS = ROOT / "evaluation" / "split_indices.csv"
MODELS = ROOT / "models"


@pytest.fixture(scope="module")
def features():
    return pd.read_csv(FEATURES)


@pytest.fixture(scope="module")
def splits():
    return pd.read_csv(SPLITS)


def test_features_csv_has_schema_label_and_url(features):
    assert list(features.columns) == FEATURE_COLUMNS + ["label", "url"]
    assert set(features["label"].unique()) == {0, 1}  # raw convention: 0 = phishing
    assert features["url"].notna().all()


def test_features_match_shared_extractor_for_every_url(features):
    recomputed = pd.DataFrame(
        [extract_features(u) for u in features["url"]], columns=FEATURE_COLUMNS
    )
    assert np.array_equal(recomputed.to_numpy(float), features[FEATURE_COLUMNS].to_numpy(float))


def test_split_indices_align_with_features(features, splits):
    assert list(splits.columns) == ["row_index", "baseline_split", "grouped_split"]
    assert len(splits) == len(features)
    assert np.array_equal(splits["row_index"].to_numpy(), np.arange(len(features)))
    for col in ("baseline_split", "grouped_split"):
        assert set(splits[col].unique()) == {"train", "test"}


def test_grouped_split_has_zero_feature_vector_overlap(features, splits):
    keys = pd.MultiIndex.from_frame(features[FEATURE_COLUMNS])
    is_test = (splits["grouped_split"] == "test").to_numpy()
    assert not (set(keys[is_test]) & set(keys[~is_test]))


@pytest.mark.parametrize("name", ["xgboost_baseline", "xgboost_grouped"])
def test_model_json_feature_order_matches_schema(name):
    learner = json.loads((MODELS / f"{name}.json").read_text(encoding="utf-8"))["learner"]
    assert learner["feature_names"] == FEATURE_COLUMNS


@pytest.mark.parametrize("name", ["xgboost_baseline", "xgboost_grouped"])
def test_json_and_joblib_probabilities_agree(name, features):
    xgb = pytest.importorskip("xgboost")
    import joblib

    X = features[FEATURE_COLUMNS].iloc[::2000]
    from_json = xgb.XGBClassifier()
    from_json.load_model(str(MODELS / f"{name}.json"))
    from_joblib = joblib.load(MODELS / f"{name}.joblib")
    assert list(from_json.classes_) == list(from_joblib.classes_)
    np.testing.assert_allclose(
        from_json.predict_proba(X), from_joblib.predict_proba(X), rtol=0, atol=1e-6
    )
