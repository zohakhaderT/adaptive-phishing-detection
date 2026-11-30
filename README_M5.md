# Member 5: pipeline, logging, tests, strategy comparison

Run everything from the repo root.

    pip install pandas numpy scikit-learn joblib xgboost==2.1.4 pytest
    python main_pipeline.py --demo            # synthetic data, runs with no other files
    python main_pipeline.py --strategy all    # real data: data/processed/features.csv + M1's model
    python -m pytest tests

Logs go to `evaluation/results/<strategy>/`; the `--publish` strategy (default `adaptive`) is also
copied to `evaluation/results/`, which is where the backend and dashboard read.
`comparison.csv` / `comparison.md` hold the static / periodic / adaptive table.

## Files
| File | Purpose |
|---|---|
| `main_pipeline.py` | stream builder, label policy, the three strategies, CLI |
| `integration/adapters.py` | the only place that knows M1 / M2 / M3 function names and formats |
| `evaluation/metrics.py` | precision, recall, F1, detection delay, false alarms, recovery |
| `evaluation/result_logger.py` | writes the CSV / JSON logs in the formats the backend reads |
| `experiments/demo_data.py` | synthetic 16-feature data for `--demo` and the tests |
| `tests/test_pipeline.py` | 8 tests |

## What is real and what is a stand-in
- M1 model: real (`--model`, default `models/xgboost_grouped.joblib`). On Windows use `xgboost==2.1.4`.
- Drift detector: M2's `drift.drift_detector.detect_drift` if it imports, otherwise a PSI stand-in.
- Adaptation: a stand-in (verified-label update + replay buffer). Pass M3's function with
  `--adaptation pkg.module:function`; it is called as
  `function(drift_event, window_data, pipeline=model, predict_proba=model.predict_proba)`.
- Stream: built here with injected drift (features scaled after `--drift-start`). To be replaced by
  M2's `generate_stream()` once its signature is wired in `build_stream`.

## Assumptions to confirm with the team
1. Which label value means phishing (`--phishing-label`, default 1).
2. Label policy: after a drifted window, the true labels of the most uncertain `--label-budget`
   of samples are revealed (simulated analyst). M3 only trains on these.
3. Window data passed to M3: `{"window_id", "urls": None, "features": DataFrame, "labels": Series with NaN for unverified}`.
4. The stream comes from the full dataset; M1's model may have seen it in training. Ask M1 for the held-out test split.
5. Periodic retraining uses true labels of all rows in the last `--retrain-lookback` windows (an upper bound on label cost).
