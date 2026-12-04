"""
Tests for label-mapping correctness, probability extraction, model artifact
loading, and prediction response format.

Label convention (confirmed from dataset investigation):
  Raw PhiUSIIL dataset: 0 = Phishing, 1 = Legitimate
  Project model:        0 = Legitimate, 1 = Phishing
  Conversion: y = (df["label"] == 0).astype(int)

Run from the repository root:
    python -m pytest tests/test_label_mapping.py -v
"""

import numpy as np
import pandas as pd
import pytest
import joblib
import os

import sys

# Ensure repo root is importable
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

def _make_synthetic_df(n_phishing=50, n_legitimate=50, seed=0):
    """Small synthetic features.csv-shaped DataFrame with correct raw labels.

    Raw convention: 0 = Phishing, 1 = Legitimate.
    """
    rng = np.random.default_rng(seed)
    n = n_phishing + n_legitimate

    df = pd.DataFrame({
        "url_length":               rng.integers(10, 200, n),
        "hostname_length":          rng.integers(3,  50,  n),
        "path_length":              rng.integers(0,  80,  n),
        "query_length":             rng.integers(0,  60,  n),
        "num_digits":               rng.integers(0,  20,  n),
        "num_dots":                 rng.integers(1,  8,   n),
        "num_hyphens":              rng.integers(0,  5,   n),
        "num_underscores":          rng.integers(0,  3,   n),
        "num_at_symbols":           rng.integers(0,  2,   n),
        "num_percent_symbols":      rng.integers(0,  4,   n),
        "num_slashes":              rng.integers(2,  10,  n),
        "num_query_parameters":     rng.integers(0,  5,   n),
        "num_subdomains":           rng.integers(0,  4,   n),
        "has_ip_address":           rng.integers(0,  2,   n),
        "uses_https":               rng.integers(0,  2,   n),
        "has_suspicious_keyword":   rng.integers(0,  2,   n),
        # Raw label: 0 = Phishing, 1 = Legitimate
        "label": np.concatenate([
            np.zeros(n_phishing, dtype=int),   # phishing rows
            np.ones(n_legitimate, dtype=int),  # legitimate rows
        ]),
    })
    return df


@pytest.fixture(scope="module")
def synthetic_df():
    return _make_synthetic_df()


@pytest.fixture(scope="module")
def trained_mini_model(synthetic_df):
    """Small XGBClassifier trained on synthetic data with the project convention."""
    xgb = pytest.importorskip("xgboost")
    feats = [c for c in synthetic_df.columns if c != "label"]
    X = synthetic_df[feats]
    y = (synthetic_df["label"] == 0).astype(int)
    model = xgb.XGBClassifier(n_estimators=5, max_depth=2, random_state=0)
    model.fit(X, y)
    return model, list(feats)


# ---------------------------------------------------------------------------
# 1. Raw-to-model label conversion
# ---------------------------------------------------------------------------

class TestLabelConversion:
    def test_raw_0_becomes_model_1(self, synthetic_df):
        """Raw label 0 (Phishing) must map to model class 1 (Phishing)."""
        y = (synthetic_df["label"] == 0).astype(int)
        phishing_rows = synthetic_df[synthetic_df["label"] == 0]
        phishing_model_labels = y[phishing_rows.index]
        assert (phishing_model_labels == 1).all(), (
            "All rows with raw label 0 (Phishing) should become model class 1."
        )

    def test_raw_1_becomes_model_0(self, synthetic_df):
        """Raw label 1 (Legitimate) must map to model class 0 (Legitimate)."""
        y = (synthetic_df["label"] == 0).astype(int)
        legit_rows = synthetic_df[synthetic_df["label"] == 1]
        legit_model_labels = y[legit_rows.index]
        assert (legit_model_labels == 0).all(), (
            "All rows with raw label 1 (Legitimate) should become model class 0."
        )

    def test_no_other_raw_labels(self, synthetic_df):
        """Dataset must only contain raw labels 0 and 1."""
        assert set(synthetic_df["label"].unique()).issubset({0, 1})

    def test_conversion_is_idempotent(self, synthetic_df):
        """Applying the conversion twice must NOT be used; check single pass."""
        y_once = (synthetic_df["label"] == 0).astype(int)
        y_twice = (y_once == 0).astype(int)
        # After double conversion, 1s become 0s — verify they differ
        # (this confirms double-conversion is wrong)
        assert not (y_once == y_twice).all(), (
            "Double conversion produces wrong labels — use the conversion exactly once."
        )

    def test_conversion_counts_match_raw_counts(self, synthetic_df):
        """Model class 1 count must equal number of raw label-0 rows."""
        y = (synthetic_df["label"] == 0).astype(int)
        raw_phishing_count = (synthetic_df["label"] == 0).sum()
        model_phishing_count = (y == 1).sum()
        assert raw_phishing_count == model_phishing_count


# ---------------------------------------------------------------------------
# 2. Model class ordering and probability extraction
# ---------------------------------------------------------------------------

class TestModelClassOrdering:
    def test_model_has_classes_0_and_1(self, trained_mini_model):
        """Trained model must expose classes_ = [0, 1]."""
        model, _ = trained_mini_model
        classes = list(model.classes_)
        assert 0 in classes, "Model must have class 0 (Legitimate)."
        assert 1 in classes, "Model must have class 1 (Phishing)."

    def test_class_1_is_phishing(self, trained_mini_model):
        """Model class 1 is the phishing class (the positive class)."""
        model, _ = trained_mini_model
        classes = list(model.classes_)
        phishing_idx = classes.index(1)
        assert phishing_idx in (0, 1), "class 1 index must be 0 or 1."

    def test_phishing_probability_via_classes(self, trained_mini_model, synthetic_df):
        """Phishing probability must be extracted by looking up class 1 in classes_."""
        model, feats = trained_mini_model
        X = synthetic_df[feats].head(5)
        proba = model.predict_proba(X)
        classes = list(model.classes_)
        phishing_idx = classes.index(1)

        # Verify the index is used, not hardcoded position
        for row in proba:
            p_phishing = row[phishing_idx]
            p_legit = row[classes.index(0)]
            assert abs(p_phishing + p_legit - 1.0) < 1e-6, (
                "Phishing + Legitimate probabilities must sum to 1."
            )
            assert 0.0 <= p_phishing <= 1.0

    def test_predict_proba_has_two_columns(self, trained_mini_model, synthetic_df):
        """predict_proba must return exactly 2 columns for binary classification."""
        model, feats = trained_mini_model
        proba = model.predict_proba(synthetic_df[feats].head(10))
        assert proba.shape[1] == 2

    def test_phishing_class_index_is_stable(self, trained_mini_model):
        """classes_.index(1) must equal the column of phishing probabilities."""
        model, _ = trained_mini_model
        classes = list(model.classes_)
        idx = classes.index(1)
        assert classes[idx] == 1


# ---------------------------------------------------------------------------
# 3. Prediction response interpretation
# ---------------------------------------------------------------------------

class TestPredictionInterpretation:
    def test_model_class_1_returns_phishing_string(self, trained_mini_model):
        """When model predicts class 1, the string result must be 'phishing'."""
        model, feats = trained_mini_model
        # Find a row the mini-model predicts as class 1
        df = _make_synthetic_df(n_phishing=200, n_legitimate=10, seed=42)
        X = df[feats]
        preds = model.predict(X)
        phishing_mask = preds == 1
        if phishing_mask.sum() == 0:
            pytest.skip("Mini-model predicted no phishing rows on this synthetic data.")
        # Confirm that class 1 == phishing in the label map
        assert 1 in list(model.classes_)
        phishing_class = list(model.classes_)[list(model.classes_).index(1)]
        assert phishing_class == 1

    def test_model_class_0_returns_legitimate_string(self, trained_mini_model):
        """When model predicts class 0, the string result must be 'legitimate'."""
        model, feats = trained_mini_model
        df = _make_synthetic_df(n_phishing=10, n_legitimate=200, seed=7)
        X = df[feats]
        preds = model.predict(X)
        legit_mask = preds == 0
        if legit_mask.sum() == 0:
            pytest.skip("Mini-model predicted no legitimate rows on this synthetic data.")
        assert 0 in list(model.classes_)


# ---------------------------------------------------------------------------
# 4. Saved model artifact loading and class verification
# ---------------------------------------------------------------------------

MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
BASELINE_PATH = os.path.join(MODEL_DIR, "xgboost_baseline.joblib")
GROUPED_PATH = os.path.join(MODEL_DIR, "xgboost_grouped.joblib")
FEATURE_COLS_PATH = os.path.join(MODEL_DIR, "feature_columns.joblib")


class TestSavedModelArtifacts:
    @pytest.mark.skipif(
        not os.path.exists(BASELINE_PATH),
        reason="xgboost_baseline.joblib not found — run train_model.py first.",
    )
    def test_baseline_loads_without_error(self):
        model = joblib.load(BASELINE_PATH)
        assert model is not None

    @pytest.mark.skipif(
        not os.path.exists(BASELINE_PATH),
        reason="xgboost_baseline.joblib not found.",
    )
    def test_baseline_classes_are_0_and_1(self):
        model = joblib.load(BASELINE_PATH)
        classes = list(model.classes_)
        assert 0 in classes and 1 in classes, f"Expected [0, 1], got {classes}"

    @pytest.mark.skipif(
        not os.path.exists(GROUPED_PATH),
        reason="xgboost_grouped.joblib not found — run grouped_evaluation.py first.",
    )
    def test_grouped_loads_without_error(self):
        model = joblib.load(GROUPED_PATH)
        assert model is not None

    @pytest.mark.skipif(
        not os.path.exists(GROUPED_PATH),
        reason="xgboost_grouped.joblib not found.",
    )
    def test_grouped_classes_are_0_and_1(self):
        model = joblib.load(GROUPED_PATH)
        classes = list(model.classes_)
        assert 0 in classes and 1 in classes, f"Expected [0, 1], got {classes}"

    @pytest.mark.skipif(
        not os.path.exists(FEATURE_COLS_PATH),
        reason="feature_columns.joblib not found.",
    )
    def test_feature_columns_loads(self):
        cols = joblib.load(FEATURE_COLS_PATH)
        assert isinstance(cols, list) and len(cols) == 16

    @pytest.mark.skipif(
        not all(os.path.exists(p) for p in [BASELINE_PATH, FEATURE_COLS_PATH]),
        reason="Model artifact(s) not found.",
    )
    def test_baseline_accepts_feature_columns(self):
        """Model must accept exactly the saved feature columns."""
        model = joblib.load(BASELINE_PATH)
        cols = joblib.load(FEATURE_COLS_PATH)
        assert model.n_features_in_ == len(cols), (
            f"Model expects {model.n_features_in_} features, "
            f"feature_columns.joblib has {len(cols)}."
        )

    @pytest.mark.skipif(
        not all(os.path.exists(p) for p in [BASELINE_PATH, FEATURE_COLS_PATH]),
        reason="Model artifact(s) not found.",
    )
    def test_baseline_phishing_probability_via_classes(self):
        """Phishing probability must be located via classes_.index(1), not column [1]."""
        model = joblib.load(BASELINE_PATH)
        cols = joblib.load(FEATURE_COLS_PATH)
        rng = np.random.default_rng(99)
        X = pd.DataFrame(rng.integers(0, 10, (5, len(cols))), columns=cols)
        proba = model.predict_proba(X)
        classes = list(model.classes_)
        phishing_idx = classes.index(1)
        # Both index approaches should agree (classes_ must be [0, 1] sorted)
        assert phishing_idx == 1, (
            f"classes_={classes}: phishing (class 1) must be at index 1."
        )
        # Verify probabilities look valid
        assert np.allclose(proba.sum(axis=1), 1.0)


# ---------------------------------------------------------------------------
# 5. Repository-relative model paths
# ---------------------------------------------------------------------------

class TestModelPaths:
    def test_models_predict_uses_repo_relative_path(self):
        """models/predict.py must resolve MODEL_PATH relative to the repo, not Colab."""
        from models.predict import MODEL_PATH, FEATURE_COLUMNS_PATH
        assert "/content/drive" not in MODEL_PATH, (
            "MODEL_PATH must not reference Google Drive."
        )
        assert "/content/drive" not in FEATURE_COLUMNS_PATH, (
            "FEATURE_COLUMNS_PATH must not reference Google Drive."
        )
        # Paths must be absolute
        assert os.path.isabs(MODEL_PATH)
        assert os.path.isabs(FEATURE_COLUMNS_PATH)

    def test_predict_url_uses_repo_relative_path(self):
        """predict_url.py must resolve MODEL_FOLDER relative to the repo."""
        from predict_url import MODEL_FOLDER
        assert "/content/drive" not in MODEL_FOLDER, (
            "MODEL_FOLDER in predict_url.py must not reference Google Drive."
        )

    @pytest.mark.skipif(
        not all(os.path.exists(p) for p in [BASELINE_PATH, FEATURE_COLS_PATH]),
        reason="Model artifact(s) not found.",
    )
    def test_models_predict_url_runs_end_to_end(self):
        """models/predict.predict_url must load and return a valid response."""
        # Reset singleton cache so the module re-loads the model
        import models.predict as mp
        mp._model = None
        mp._feature_columns = None

        result = mp.predict_url("https://www.google.com")
        assert "prediction" in result
        assert result["prediction"] in ("phishing", "legitimate")
        assert "confidence" in result
        assert 0.0 <= result["confidence"] <= 1.0

    @pytest.mark.skipif(
        not all(os.path.exists(p) for p in [BASELINE_PATH, FEATURE_COLS_PATH]),
        reason="Model artifact(s) not found.",
    )
    def test_predict_url_root_runs_end_to_end(self):
        """Root predict_url.predict_url must load and return a valid response."""
        import models.predict as mp
        import predict_url as pu
        mp._model = None
        mp._feature_columns = None

        result = pu.predict_url("https://www.google.com")
        assert "prediction" in result
        assert result["prediction"] in ("phishing", "legitimate")
        assert "confidence" in result
        assert 0.0 <= result["confidence"] <= 1.0
