"""Tests for the M5 pipeline. Run from the repo root:  python -m pytest tests"""
import csv
import json

import numpy as np
import pandas as pd
import pytest

xgb = pytest.importorskip("xgboost")

import main_pipeline as mp  # noqa: E402
from evaluation import metrics as mt  # noqa: E402
from experiments.demo_data import FEATURES, make_demo  # noqa: E402
from integration import adapters as ad  # noqa: E402


@pytest.fixture(scope="module")
def demo():
    df = make_demo(n=9000, seed=1)
    train, stream = df.iloc[:3000], df.iloc[3000:]
    model = xgb.XGBClassifier(n_estimators=30, max_depth=3, learning_rate=0.2, random_state=0)
    model.fit(train[FEATURES], train["label"])
    return model, stream[FEATURES], stream["label"]


def cfg(tmp_path, **kw):
    base = dict(window_size=400, n_windows=8, drift_start=4, out_dir=str(tmp_path), label_budget=0.1)
    base.update(kw)
    return mp.Config(**base)


# ---- metrics
def test_confusion_and_metrics():
    c = mt.confusion([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
    assert c == {"tp": 2, "fp": 1, "fn": 1, "tn": 1}
    m = mt.from_confusion(c)
    assert m["accuracy"] == pytest.approx(0.6)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)


def test_detection_delay_false_alarms_recovery():
    assert mt.detection_delay(5, [3, 6, 7]) == 1
    assert mt.detection_delay(5, [3]) is None
    assert mt.false_alarms(5, [3, 4, 6]) == 2
    assert mt.recovery({4: 0.9, 5: 0.6, 6: 0.7, 7: 0.9, 8: 0.9}, 5) == pytest.approx((0.7 + 0.9 + 0.9) / 3 - 0.6)


# ---- adapters
def test_normalise_drift_maps_member2_keys():
    out = ad.normalise_drift({"drift_detected": True, "drift_score": 0.4, "window_id": 3,
                              "shifted_features": ["a"]}, 3)
    assert out == {"drift": True, "score": 0.4, "window_id": 3, "shifted_features": ["a"]}


def test_psi_detector_stable_vs_shifted(demo):
    _, X, _ = demo
    ref, same, moved = X.iloc[:1000], X.iloc[1000:2000], X.iloc[1000:2000] * 1.8
    assert ad.psi_detector(ref, same, 2)["drift_detected"] is False
    assert ad.psi_detector(ref, moved, 2)["drift_detected"] is True


# ---- stream and label policy
def test_stream_applies_drift_only_after_onset(demo, tmp_path):
    _, X, y = demo
    windows, cols = mp.build_stream(X, y, cfg(tmp_path))
    assert len(windows) == 8 and all(len(w["X"]) == 400 for w in windows)
    before = np.mean([w["X"]["url_length"].mean() for w in windows[:3]])
    after = np.mean([w["X"]["url_length"].mean() for w in windows[4:]])
    assert after > before * 1.5 and "url_length" in cols


def test_reveal_labels_budget_and_uncertainty():
    y = pd.Series([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
    p = np.array([0.99, 0.01, 0.51, 0.49, 0.9, 0.1, 0.55, 0.45, 0.8, 0.2])
    out = mp.reveal_labels(y, p, mp.Config(label_budget=0.4, min_labels=0))
    assert out.notna().sum() == 4
    # Reproducible seeded random sampling: same seed produces identical selection regardless of p
    out2 = mp.reveal_labels(y, np.zeros_like(p), mp.Config(label_budget=0.4, min_labels=0))
    assert list(out[out.notna()].index) == list(out2[out2.notna()].index)


# ---- full run
def test_all_strategies_and_log_formats(demo, tmp_path):
    model, X, y = demo
    summaries = mp.run_all(cfg(tmp_path), X, y, model, ["static", "periodic", "adaptive"])
    by = {s["strategy"]: s for s in summaries}
    assert by["static"]["updates"] == 0 and by["static"]["labels_used"] == 0
    assert by["periodic"]["updates"] >= 1
    assert by["adaptive"]["updates"] >= 1
    assert by["adaptive"]["labels_used"] <= 0.1 * 400 * by["adaptive"]["updates"] + 1
    assert by["adaptive"]["detection_delay"] == 0 and by["adaptive"]["false_alarms"] == 0
    assert by["adaptive"]["macro_f1_after_drift"] >= by["static"]["macro_f1_after_drift"]

    def header(name):
        with open(tmp_path / name, newline="") as f:
            return next(csv.reader(f))
    assert header("drift_events.csv")[:4] == ["window_id", "drift", "score", "timestamp"]
    assert header("adaptation_events.csv")[:4] == ["window_id", "updated", "samples_used", "model_version"]
    assert header("model_versions.csv")[0] == "model_version"
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert {"accuracy", "phishingRecall", "macroF1"} <= metrics.keys()
    dist = json.loads((tmp_path / "distributions.json").read_text())
    assert dist and {"bin", "reference", "current"} <= dist[0]["points"][0].keys()
    assert (tmp_path / "comparison.csv").exists() and (tmp_path / "comparison.md").exists()


def test_publish_flag_controls_top_level_logs(demo, tmp_path):
    model, X, y = demo
    mp.run_all(cfg(tmp_path, publish="static"), X, y, model, ["static", "adaptive"])
    rows = list(csv.DictReader(open(tmp_path / "drift_events.csv")))
    assert rows == []  # static does not monitor drift, so the published log is empty

def test_window_size_comes_from_config_yaml(tmp_path, monkeypatch):
    import drift.config as dc
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("stream:\n  window_size: 250\n", encoding="utf-8")
    monkeypatch.setattr(dc, "DEFAULT_CONFIG_PATH", cfg_file)
    assert mp.resolve_config(mp.Config()).window_size == 250
    # an explicit value still wins
    assert mp.resolve_config(mp.Config(window_size=100)).window_size == 100

def test_payload_with_m5_labels_uses_project_convention():
    """M5 converts labels once in load_dataset (1 = phishing), so M2's payload must get 'project'."""
    from drift.schema import FEATURE_COLUMNS
    from drift.stream_generator import generate_stream, window_to_adaptation_payload
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.integers(0, 50, size=(20, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    df["label"] = [1, 0] * 10                      # already project convention
    win = next(generate_stream(df, window_size=20, drift_type="none"))
    payload = window_to_adaptation_payload(win, label_convention="project")
    assert payload["labels"].tolist() == [1, 0] * 10          # unchanged
    wrong = window_to_adaptation_payload(win, label_convention="raw_phiusiil")
    assert wrong["labels"].tolist() == [0, 1] * 10            # would double-invert

def _write_split(tmp_path, n=100, test_ids=range(70, 100), name="split_indices.csv"):
    ids = set(test_ids)
    df = pd.DataFrame({"row_index": range(n),
                       "baseline_split": ["test" if i in ids else "train" for i in range(n)],
                       "grouped_split": ["test" if i in ids else "train" for i in range(n)]})
    path = tmp_path / name
    df.to_csv(path, index=False)
    return path


def test_heldout_indices_reads_test_rows_from_m1_split_format(tmp_path):
    path = _write_split(tmp_path)
    assert mp.heldout_indices(path, "grouped", 100).tolist() == list(range(70, 100))
    assert mp.heldout_indices(path, "baseline", 100).tolist() == list(range(70, 100))


def test_heldout_indices_errors_are_clear(tmp_path):
    with pytest.raises(FileNotFoundError, match="Split file not found"):
        mp.heldout_indices(tmp_path / "missing.csv", "grouped", 100)
    path = _write_split(tmp_path)
    with pytest.raises(ValueError, match="grouped"):
        mp.heldout_indices(path, "other", 100)
    with pytest.raises(ValueError, match="outside the dataset"):
        mp.heldout_indices(path, "grouped", 50)          # split refers to rows >= 50
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"row_index": [0, 1], "split": ["train", "test"]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="must have columns"):
        mp.heldout_indices(bad, "grouped", 2)
    none_test = _write_split(tmp_path, test_ids=[], name="none.csv")
    with pytest.raises(ValueError, match="No held-out"):
        mp.heldout_indices(none_test, "grouped", 100)


@pytest.mark.parametrize("stream", ["own", "m2"])
def test_stream_contains_only_heldout_rows(tmp_path, stream):
    """No stream row may come from the training split (row id is stored in url_length)."""
    n = 400
    split = _write_split(tmp_path, n=n, test_ids=range(100, 400))
    X = pd.DataFrame({"url_length": np.arange(n, dtype=float), "num_dots": np.ones(n)})
    y = pd.Series(np.arange(n) % 2)
    cfg = mp.Config(window_size=50, n_windows=4, drift_start=99, stream=stream,
                    split_indices=str(split), split_variant="grouped", seed=3)
    Xh, yh = mp.select_heldout(X, y, cfg)
    windows, _ = mp.build_stream(Xh, yh, cfg)
    used = np.concatenate([w["X"]["url_length"].to_numpy() for w in windows]).astype(int)
    train_ids = set(range(0, 100))
    assert len(used) == 200
    assert not (set(used.tolist()) & train_ids)

def test_cli_parses_and_allow_leaky_stream_flag_defaults_off():
    assert mp.parse_args(["--demo"]).allow_leaky_stream is False
    assert mp.parse_args(["--demo", "--allow-leaky-stream"]).allow_leaky_stream is True
    assert mp.parse_args(["--split-variant", "baseline"]).split_variant == "baseline"