# Adaptive Phishing Detection — Member 3 Adaptation Module

## Overview

The root `adaptation/` package implements Member 3's drift-aware model adaptation component using confidence-filtered pseudo-labeling with bounded experience replay.

## Package Structure

```text
adaptation/
├── __init__.py              # Exports run_adaptation and core components
├── config.py                # AdaptationConfig and YAML config loader
├── feature_adapter.py       # Bridge to Member 1's shared features.feature_extractor
├── verification.py          # Label validation (0=Legitimate, 1=Phishing) & provenance
├── sample_selector.py       # URL validation, deduplication, confidence filtering
├── replay_buffer.py         # Bounded, deduplicated replay buffer with leakage guards
├── model_updater.py         # Safe model updating, XGBoost booster continuation, versioning
├── adaptation_pipeline.py   # AdaptationPipeline and run_adaptation entry point
└── adversarial_generator.py # Offline URL transformation utility (not used in training)
```

## Public Interface

```python
from adaptation import run_adaptation

result = run_adaptation(
    drift_event={"drift_detected": True, "drift_score": 0.35, "window_id": "w5"},
    window_data={
        "window_id": "w5",
        "features": feature_df,  # DataFrame in canonical 16-column order (or omit when urls are provided)
        "urls": None,            # May be None when features DataFrame is supplied
        "labels": labels_series, # Series/list with None or NaN for unlabelled rows
    },
    pipeline=current_model,      # Member 1 XGBoost model / sklearn Pipeline
)
```

### Drift Event, Payload & Label Convention
- Accepts `drift_detected` (Member 2) or `drift` (Member 5) boolean triggers.
- Requires the canonical `window_data` payload (`window_id`, `features`, `urls`, `labels`) matching Member 2's `window_to_adaptation_payload`; passing a raw `data` envelope raises a `ValueError` (`status="failed"`).
- Strictly enforces `{0, 1}` labels (`0 = Legitimate`, `1 = Phishing`) without label inversion, mapping probabilities via `model.classes_`.

### Label Modes (`label_mode`)
- `AdaptationConfig.label_mode` explicitly selects `"pseudo"` (default), `"verified"`, or `"analyst_verified"`, and `result["label_mode"]` reports which mode produced each result:
  - `"pseudo"`: Label-free mode (`labels=None`). Rejects supplied ground-truth labels (`status="failed"`). Accepts predictions with `max(P(0), P(1)) >= confidence_threshold` (default `0.85`), rejects uncertain predictions, and skips safely (`status="skipped"`) if only one class is present across accepted samples plus replay.
  - `"verified"`: Evaluation-only mode. Validates `{0, 1}` labels and computes `evaluation_accuracy` without training (`status="skipped"`, `updated=False`, `samples_used=0`).
  - `"analyst_verified"`: Trains on supplied `{0, 1}` analyst-verified rows (no 0.85 confidence filter applied), ignores unlabelled rows (`None`/`NaN`, counted in `unlabeled_ignored`), computes `evaluation_accuracy` on the verified rows before updating, and skips safely if no verified labels or only one class is present. Eval-flagged rows (`is_eval`, `eval_only`, `split` in eval splits) are refused.

### Canonical Payload & Feature Schema Validation
- `window_data` must use canonical keys (`window_id`, `features`, `urls`, `labels`); passing `data` raises `ValueError` rather than normalizing or returning 0 samples.
- Named DataFrame columns and declared `feature_columns` are reindexed to the model's canonical 16 columns. Missing columns raise `ValueError`, and unexpected extra columns emit a warning and are ignored.
- The uncertain review queue is bounded by `max_review_queue_size`.

### Configuration and Persistence
- `AdaptationPipeline()` loads supported values from `config.yaml` by default; explicit `AdaptationConfig` instances take precedence.
- Supported YAML settings include `project.random_seed`, adaptation dataclass fields under `adaptation`, and replay `buffer_size` / `capacity`, `storage_path`, and `allow_pseudo_labels`.
- Replay JSON writes are atomic, loads validate into a staging buffer before replacing live state, and configured replay state is restored when the pipeline starts.

### Experience Replay vs. Adversarial Transformations
- **Experience replay** stores verified samples and (optionally) high-confidence pseudo-labeled samples, deduplicates by URL, evicts pseudo-labels before verified anchors when at capacity, and rejects `split="test"`/`is_eval=True` records to prevent evaluation leakage.
- **Adversarial transformations** (`adaptation/adversarial_generator.py`) are strictly an offline robustness testing utility (`assume_label_preservation=False`) and are **not** injected into replay or model training.

### Model Storage & Registry Handoff (Member 4)
- When `AdaptationConfig.model_storage_dir` is set, `ModelUpdater` persists versioned artifacts as `model_v0.joblib`, `model_v1.joblib`, ... via temporary files and `os.replace`.
- `ModelUpdater` does not write an `active.json` manifest; Member 4 should read the returned `result["model"]` / `result["model_version"]` directly or load the latest `model_v{N}.joblib` from `model_storage_dir`.

### Return Contract

`run_adaptation` returns a consistent dictionary across `performed`, `skipped`, and `failed`:
- `status`: `"performed"` | `"skipped"` | `"failed"`
- `updated`: `bool`
- `model` / `pipeline`: current or updated model object
- `model_version`: string version (e.g., `"v0"`, `"v1"`, ...)
- `previous_version`: previous string version
- `samples_used`, `new_samples_used`, `replay_samples_used`: sample counts
- `adaptation_seconds` (and `adaptation_time`): elapsed seconds
- `label_mode`, `accepted_verified_labels`, `accepted_pseudo_labels`, `rejected_uncertain_samples`, `unlabeled_ignored`, `evaluation_accuracy`, `reason`, `error`

## Running Tests

From the repository root:

```bash
python -m pytest tests/test_adaptation.py -v
```

## Current Limitations
- When `labels=None`, adaptation relies on high-confidence pseudo-labels from the current model; if severe drift makes the model confidently wrong or leaves all predictions uncertain, pseudo-labeling cannot recover without verified feedback.
- Updates require both classes (`0` and `1`) across incoming accepted samples plus replay memory.


## Independent Candidate Validation Gate (Phase 3)

The optional validation gate compares each staged candidate with the incumbent
on one fixed, independent validation set before any model or replay commit.
It accepts only when macro F1 improves by at least 0.01 and neither legitimate
recall nor phishing recall drops by more than 0.02. Invalid probability outputs
or validation data without both classes fail safely. A rejected candidate is
aborted and the incumbent model/replay state remains active.

The gate is disabled by default until local validation artifacts are prepared.
Ensure `data/processed/features.csv` is available locally, then run:

`python -m adaptation.prepare_validation`. Configure
`validation_enabled: true` and `validation_data_path:
"data/validation/validation.csv"` in `AdaptationConfig`. Load
`data/validation/baseline_validation_safe.joblib` as the initial M3 model: the
old M1 grouped model was trained on the entire grouped training partition and
therefore is not a clean incumbent for the inner validation rows.

The preparation script reproduces M1's grouped split by identical feature
vectors, then reserves 20% of the original grouped training partition for
validation. The original grouped test partition remains separate. Validation
rows must never be included in adaptation training or replay. Validation
artifacts are generated locally and are not committed to the repository.

## Phase 1 — N2 Acceptance Safeguards

Pseudo-label batches are checked for class balance before model training or replay.
The configurable `pseudo_label_max_class_imbalance_ratio` setting defaults to
`4.0` and can be changed under `adaptation` in `config.yaml`. A batch must contain
both predicted classes and remain within the configured majority/minority ratio;
otherwise it is rejected before training.

Candidate validation reports balanced accuracy, macro F1, and per-class
precision, recall, F1, and support for incumbent and candidate on the same fixed
validation set. The existing strict macro-F1 and per-class recall criteria remain
the acceptance requirements.

`evaluation.metrics.evaluate_pseudo_label_quality` and
`python -m evaluation.pseudo_label_audit --input path/to/audit.csv` provide an
offline-only audit. The CSV must contain `pseudo_label` and `oracle_label`
columns. Oracle labels must never be passed to pseudo-mode adaptation, model
training, or replay.

## Phase 2 / N3 — Development-Partition Replay Seeding

M5 does not provide a separate manually verified analyst dataset. It simulates analyst feedback by revealing existing dataset ground-truth labels for selected uncertain stream rows. Refer to these as **simulated analyst labels**, never manually verified labels.

Initial replay seeding uses only rows marked `validation_split == "development"` in `data/validation/split_indices.csv`, aligned row-for-row with `data/processed/features.csv`.

| Partition | Purpose |
|---|---|
| `development` | Initial replay seed / training history |
| `validation` | Independent candidate-model validation only |
| `untouched_test` | M5 stream and final evaluation only |
| Selected stream labels | Simulated analyst feedback after drift |

Run from the repository root:

```powershell
python -m adaptation.seed_replay `
  --features data/processed/features.csv `
  --splits data/validation/split_indices.csv `
  --output data/replay/development_seed.json `
  --capacity 500
```

The script checks row counts and row-index alignment, selects development rows only, converts raw PhiUSIIL labels to the project convention (`0 = Legitimate`, `1 = Phishing`), and requires both classes. Use `--overwrite` only when intentionally regenerating an existing seed. Check the printed source, selected, and retained class counts.

Seed provenance is `label_source="dataset_ground_truth"` and `verification_method="original_dataset_label"`. This is trusted source-dataset ground truth for the experiment, not a claim of human analyst review. M5 stream feedback should use distinct provenance such as `label_source="simulated_analyst"` and `verification_method="simulated_oracle"`.

The current processed feature CSV has engineered features and labels but no original URL or timestamp. The seed therefore uses a stable source-row `sample_id` and feature vector for deduplication; it does not fabricate URLs or timestamps.

M5's simulation assumes the oracle reveals correct labels immediately. Real analysts may be delayed or make mistakes. Synthetic drift and a single-run result do not prove performance on real phishing campaigns. The 25 labels per update are additional to the replay seed, not the total labelled data used.

In `analyst_verified` mode, replay retrieval must exclude pseudo-labels and retain both classes. Validation and untouched-test rows must never enter replay.
