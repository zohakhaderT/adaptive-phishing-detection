# Member 5: pipeline, logging, tests, strategy comparison

Run everything from the repo root.

    pip install pandas numpy scikit-learn joblib xgboost==2.1.4 pytest
    python main_pipeline.py --demo                                                          # synthetic data, no other files needed
    python main_pipeline.py --strategy all --detector m2 --adaptation m3                    # own stream (mild drift)
    python main_pipeline.py --strategy all --detector m2 --adaptation m3 --stream m2        # M2 generate_stream (harsher drift)
    python main_pipeline.py --strategy all --detector m2 --adaptation m3 --stream m2 --drift-start 99   # stable scenario (no drift)
    python -m pytest tests

Logs go to `evaluation/results/<strategy>/`; the `--publish` strategy (default `adaptive`) is also
copied to `evaluation/results/`, which is where the backend and dashboard read.
`comparison.csv` / `comparison.md` hold the static / periodic / adaptive table.
Use `--out-dir` to write a run elsewhere. Do not commit `evaluation/m3_runtime/` or `evaluation/results_*`.

## Files
| File | Purpose |
|---|---|
| `main_pipeline.py` | stream builders, label policy, the three strategies, CLI |
| `integration/adapters.py` | the only place that knows M1 / M2 / M3 function names and formats |
| `integration/m3_adapter.py` | wrapper that runs M3's `AdaptationPipeline` inside this pipeline |
| `drift/drift_detector.py`, `drift/stream_generator.py` | M2's detector and stream generator |
| `adaptation/` | M3's adaptation module |
| `evaluation/metrics.py` | M2's drift metrics plus M5's pipeline metrics (no function names overlap) |
| `evaluation/result_logger.py` | writes the CSV / JSON logs in the formats the backend reads |
| `experiments/demo_data.py`, `experiments/validate_phiusiil_drift.py` | demo data (M5), PhiUSIIL drift validation (M2) |
| `tests/` | 8 pipeline tests (M5) + 44 tests (M2) = 52 |

## Label convention (confirmed by M1)
Raw dataset: 0 = phishing, 1 = legitimate. Model output: 0 = legitimate, 1 = phishing.
The conversion happens once, in `load_dataset` (`to_int_labels`), equivalent to `y = (df["label"] == 0).astype(int)`.
Phishing probability is read through `model.classes_` (`integration/adapters.py: phishing_proba`).

## What is real
- M1 model: real (`--model`, default `models/xgboost_grouped.joblib`).
- Drift detector: M2's `drift.drift_detector.detect_drift` (`--detector m2`).
- Stream: `--stream own` (default, features scaled by 1 + severity) or `--stream m2` (M2's `generate_stream()`; the label column travels with the data and is never shifted).
- Adaptation: M3's `AdaptationPipeline` via `--adaptation m3`.

## How M3's module is connected
`integration/m3_adapter.py` converts each window into M3's sample dicts (`url`, `features`, `label`, `verified`, `confidence`).
Only rows with a revealed label are passed, marked verified. The replay buffer is seeded with 500 pre-drift labelled rows
because M3's updater retrains from scratch and needs both classes.
`UNCERTAINTY_THRESHOLD = 0.5` (no uncertainty filtering). M3's default is 0.15.

## Results (1 run, seed default, M1 retrained models)

### M2 stream, sudden drift at window 5 (headline)
| Strategy | Macro F1 | Macro F1 after drift | Updates | Labels used |
|---|---|---|---|---|
| Static | 0.5940 | 0.3006 | 0 | 0 |
| Periodic | 0.8066 | 0.6468 | 2 | 6000 |
| Adaptive | 0.9409 | 0.8977 | 1 | 50 |

M2's detector flagged drift at window 5 (delay 0, 0 false alarms) and all 6 injected features.

### Own stream, sudden drift at window 5 (milder)
| Strategy | Macro F1 | Macro F1 after drift | Updates | Labels used |
|---|---|---|---|---|
| Static | 0.8597 | 0.7907 | 0 | 0 |
| Periodic | 0.9220 | 0.8845 | 2 | 6000 |
| Adaptive | 0.9761 | 0.9665 | 1 | 50 |

Same result with M3's threshold at 0.15 or 0.5 (from the earlier run, not re-checked on the retrained model). M2's detector flagged drift at window 5 (delay 0, 0 false alarms) but only 4 of the 6 injected features
(missed `path_length` and `num_digits`).

### Stable scenario (no drift, M2 stream)
Adaptive: 0 updates, 0 labels used, 0 false alarms, macro F1 0.9958. Periodic still retrains on schedule (2 updates, 6000 labels).

### Finding for M3
On M2's harsher stream, M3's default 0.15 uncertainty filter selected 0 samples (the model was confidently wrong after the shift), so
adaptation trained only on the seed rows and macro F1 stayed at 0.594. With the threshold at 0.5 it selected 50 and F1 reached 0.941.
Uncertainty-only selection cannot help when the model is confidently wrong. This is not yet checked against M3's `sample_selector.py`.

## Limitations
- One run, one seed, sudden drift only. Not averaged over seeds or drift types.
- Drift is synthetic. Features are altered in code, not collected from real traffic.
- The stream comes from the full dataset; M1's model may have seen these rows in training, so results may be optimistic.
- Label verification is simulated: true labels are revealed as if an analyst verified them.
- M3 receives placeholder URLs (`http://w5.local/12`); it never sees real URL text here.
- M3's updater retrains from scratch, so it is not a like-for-like comparison with the earlier stand-in.
- Threshold 0.5 disables M3's uncertainty filtering, which favours adaptive.
- Periodic retraining uses true labels of all rows in the lookback windows (an upper bound on label cost).
- All numbers use the model from before M1's retraining.

Stable scenario: adaptive had 0 updates and 0 false alarms. The stream is drawn from the full dataset, so results may be optimistic until M1 provides a held-out split.



