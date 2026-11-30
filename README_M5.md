# Member 5: pipeline, logging, tests, strategy comparison

Run everything from the repo root.

    pip install pandas numpy scikit-learn joblib xgboost==2.1.4 pytest
    python main_pipeline.py --demo                                            # synthetic data, no other files needed
    python main_pipeline.py --strategy all                                    # real data + M1 model, M2 detector if it imports, stand-in adaptation
    python main_pipeline.py --strategy all --detector m2 --adaptation m3      # real M1 + M2 + M3 modules
    python -m pytest tests

Logs go to `evaluation/results/<strategy>/`; the `--publish` strategy (default `adaptive`) is also
copied to `evaluation/results/`, which is where the backend and dashboard read.
`comparison.csv` / `comparison.md` hold the static / periodic / adaptive table.
`evaluation/m3_runtime/` holds M3's model and replay-buffer files from a run. Do not commit it.

## Files
| File | Purpose |
|---|---|
| `main_pipeline.py` | stream builder, label policy, the three strategies, CLI |
| `integration/adapters.py` | the only place that knows M1 / M2 / M3 function names and formats |
| `integration/m3_adapter.py` | wrapper that runs M3's `AdaptationPipeline` inside this pipeline |
| `drift/` | M2's drift detector (`detect_drift`) |
| `adaptation/` | M3's adaptation module (selector, verification, replay buffer, model updater) |
| `evaluation/metrics.py` | precision, recall, F1, detection delay, false alarms, recovery |
| `evaluation/result_logger.py` | writes the CSV / JSON logs in the formats the backend reads |
| `experiments/demo_data.py` | synthetic 16-feature data for `--demo` and the tests |
| `tests/test_pipeline.py` | 8 tests |

## What is real and what is a stand-in
- M1 model: real (`--model`, default `models/xgboost_grouped.joblib`). On Windows use `xgboost==2.1.4`.
- Drift detector: M2's `drift.drift_detector.detect_drift` (`--detector m2`). A PSI stand-in is used only if it cannot be imported.
- Adaptation: M3's `AdaptationPipeline` via `--adaptation m3`. Without that flag a stand-in
  (verified-label update + replay buffer) is used. Any other function can be passed as
  `--adaptation pkg.module:function`, called as
  `function(drift_event, window_data, pipeline=model, predict_proba=model.predict_proba)`.
- Stream: built here with injected drift (features scaled after `--drift-start`). Not yet replaced by M2's `generate_stream()`.

## How M3's module is connected
`integration/m3_adapter.py` converts each window into M3's list of sample dicts
(`url`, `features`, `label`, `verified`, `confidence`). Only rows with a revealed label are passed, marked verified.
The replay buffer is seeded with 500 pre-drift labelled rows, because M3's updater retrains from scratch and needs both classes.
M3's default uncertainty filter (0.15) is kept.

## Preliminary results (M1 + M2 + M3 real modules, 1 run, seed default)
| Strategy | Macro F1 | Macro F1 after drift | Updates | Labels used |
|---|---|---|---|---|
| Static | 0.8552 | 0.7837 | 0 | 0 |
| Periodic | 0.9219 | 0.8845 | 2 | 6000 |
| Adaptive | 0.9755 | 0.9656 | 1 | 50 |

M2 detected drift at window 5 (detection delay 0, 0 false alarms). It flagged 4 of the 6 features with injected drift (url_length, hostname_length, num_hyphens, num_subdomains) and missed path_length and num_digits.
M3 selected and verified 50 samples at window 5 and retrained on 550.

## Limitations
- One run, one seed, one drift type (sudden, severity 0.8). Not yet averaged over seeds or drift types.
- The drift is artificial: features are scaled in code, not collected from real traffic.
- The stream comes from the full dataset; M1's model may have seen these rows in training, so results may be optimistic.
- Label verification is simulated: true labels of the most uncertain samples are revealed as if an analyst verified them.
- M3 receives placeholder URLs (`http://w5.local/12`) because her selector needs unique valid URLs. It never sees real URL text here.
- M3's updater retrains from scratch, while the stand-in continued boosting the existing model, so the two are not a like-for-like comparison.
- Periodic retraining uses true labels of all rows in the lookback windows (an upper bound on label cost).

## Assumptions to confirm with the team
1. Which label value means phishing (`--phishing-label`, default 1). `features.csv` uses 0 = phishing; the pipeline converts it to 1 = phishing once. Do not convert twice.
2. Whether M3 accepts placeholder URLs and the 0.15 uncertainty filter.
3. Window data passed to adaptation: `{"window_id", "urls": None, "features": DataFrame, "labels": Series with NaN for unverified}`.
4. M1's held-out test split, to avoid training overlap.
