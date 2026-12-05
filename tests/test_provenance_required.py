import numpy as np

from adaptation import AdaptationConfig, AdaptationPipeline, ModelUpdater
from features.feature_extractor import FEATURE_COLUMNS


def test_missing_label_source_is_not_reported_as_verified(tmp_path):
    pipe = AdaptationPipeline(
        config=AdaptationConfig(label_mode="analyst_verified",
                                replay_buffer_path=str(tmp_path / "replay.json")),
        model_updater=ModelUpdater(retrain_from_scratch=True))
    data = {"window_id": 1, "labels": [0, 1], "features": np.eye(2, len(FEATURE_COLUMNS)).tolist()}
    records, _ = pipe._prepare_incoming_records(data, FEATURE_COLUMNS)
    assert [r["label_source"] for r in records] == ["unspecified", "unspecified"]
