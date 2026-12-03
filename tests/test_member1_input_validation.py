import numpy as np
import pandas as pd
import pytest

from features.feature_extractor import FEATURE_COLUMNS, extract_features
from models import predict as predictor


@pytest.fixture(autouse=True)
def reset_model_cache():
    predictor._model = None
    predictor._feature_columns = None
    yield
    predictor._model = None
    predictor._feature_columns = None


def test_dataframe_columns_are_reordered_to_canonical_order():
    row = extract_features("https://example.com/login")
    frame = pd.DataFrame([{key: row[key] for key in reversed(FEATURE_COLUMNS)}])
    result = predictor._to_feature_dataframe(frame)
    assert list(result.columns) == FEATURE_COLUMNS


def test_dataframe_missing_feature_raises_clear_error():
    frame = pd.DataFrame([{key: 1 for key in FEATURE_COLUMNS[:-1]}])
    with pytest.raises(ValueError, match="missing required columns"):
        predictor._to_feature_dataframe(frame)


def test_mapping_missing_feature_raises_clear_error():
    row = extract_features("https://example.com")
    row.pop(FEATURE_COLUMNS[0])
    with pytest.raises(ValueError, match="missing required columns"):
        predictor._to_feature_dataframe(row)


def test_empty_iterable_is_rejected():
    with pytest.raises(ValueError, match="At least one"):
        predictor._to_feature_dataframe([])


def test_non_numeric_feature_is_rejected():
    row = extract_features("https://example.com")
    row[FEATURE_COLUMNS[0]] = "not-a-number"
    with pytest.raises(ValueError, match="non-finite values"):
        predictor._to_feature_dataframe(row)


def test_non_finite_feature_is_rejected():
    row = extract_features("https://example.com")
    row[FEATURE_COLUMNS[0]] = np.inf
    with pytest.raises(ValueError, match="non-finite values"):
        predictor._to_feature_dataframe(row)


def test_predict_label_rejects_out_of_range_threshold():
    with pytest.raises(ValueError, match="threshold"):
        predictor.predict_label("https://example.com", threshold=1.5)


def test_root_cli_entrypoint_is_present():
    from pathlib import Path
    source = (Path(__file__).resolve().parents[1] / "predict_url.py").read_text(encoding="utf-8")
    assert 'if __name__ == "__main__":' in source


def test_training_label_conversion_uses_project_convention():
    from models.train import _convert_raw_labels
    raw = pd.Series([0, 1, 0, 1])
    assert _convert_raw_labels(raw).tolist() == [1, 0, 1, 0]


@pytest.mark.parametrize("labels", [[0, 2], [0, 1, 2], [0, None, 1], [0, 0]])
def test_training_rejects_invalid_or_incomplete_raw_labels(labels):
    from models.train import _convert_raw_labels
    with pytest.raises(ValueError, match="Raw labels must contain both 0 and 1 only"):
        _convert_raw_labels(pd.Series(labels))


class TestSinglePredictUrlFormat:
    """F-20: the root predict_url wrapper must not define its own output format."""

    def test_root_predict_url_is_the_canonical_function(self):
        import models.predict as canonical
        import predict_url as root

        assert root.predict_url is canonical.predict_url

    def test_output_format_is_lowercase_label_and_unit_confidence(self):
        from predict_url import predict_url

        result = predict_url("https://www.google.com")
        assert set(result) == {"prediction", "confidence"}
        assert result["prediction"] in ("phishing", "legitimate")
        assert 0.0 <= result["confidence"] <= 1.0


class TestAblationArtifactsExist:
    """F-02: the README's ablation claims must be backed by committed artifacts."""

    def test_ablation_results_and_probes_are_committed(self):
        from pathlib import Path
        import pandas as pd

        evaluation = Path(__file__).resolve().parents[1] / "evaluation"
        results = pd.read_csv(evaluation / "ablation_results.csv")
        probes = pd.read_csv(evaluation / "probe_urls.csv")

        assert results["condition"].str.contains("all_16_features").any()
        assert results["condition"].str.contains("NO MODEL").any()
        assert {"url", "true_label"} <= set(probes.columns)
        assert len(probes) >= 8


class TestEnvironmentVersionsMatchRequirements:
    """F-36: evaluation/environment_versions.txt must agree with requirements.txt."""

    def test_recorded_versions_match_pins(self):
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        pins = {}
        for line in (root / "requirements.txt").read_text().splitlines():
            if "==" in line:
                name, version = line.strip().split("==", 1)
                pins[name.lower()] = version
        recorded = {}
        for line in (root / "evaluation" / "environment_versions.txt").read_text().splitlines():
            if ":" in line:
                name, version = line.split(":", 1)
                recorded[name.strip().lower()] = version.strip()

        for recorded_name, pin_name in [
            ("xgboost", "xgboost"), ("scikit-learn", "scikit-learn"),
            ("pandas", "pandas"), ("numpy", "numpy"), ("joblib", "joblib"),
        ]:
            assert recorded[recorded_name] == pins[pin_name], (
                f"{recorded_name}: environment_versions.txt={recorded[recorded_name]} "
                f"but requirements.txt pins {pins[pin_name]}"
            )
