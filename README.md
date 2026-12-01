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
        "urls": ["https://example.org", "http://192.168.1.10/login/verify"],
        "labels": None,  # Label-free streaming window
    },
    pipeline=current_model,       # Member 1 XGBoost model / sklearn Pipeline
    predict_proba=None,           # Optional custom predict_proba callable
)
```

### Drift Event & Label Convention
- Accepts `drift_detected` (Member 2) or `drift` (Member 5) boolean triggers.
- Enforces `0 = Legitimate` and `1 = Phishing`, inspecting `model.classes_` rather than assuming column indices.

### Label-Free Adaptation (`labels=None`)
1. Extracts the 16 lexical features via Member 1's `features.feature_extractor.extract_features` in `FEATURE_COLUMNS` order.
2. Generates class probabilities using `pipeline.predict_proba` (or custom `predict_proba`).
3. Accepts only high-confidence predictions (`max(P(0), P(1)) >= config.confidence_threshold`, default `0.85`) as pseudo-labels (`verified=False, is_pseudo_label=True, label_source="pseudo"`).
4. Rejects uncertain predictions below the threshold and never trains on them.
5. Combines accepted incoming samples with eligible historical replay samples (retrieved before admitting the current window).
6. Skips safely (`status="skipped"`) when drift is absent, accepted samples are insufficient, or only one class exists in the combined training pool.
7. Returns the updated `model`/`pipeline` usable directly on subsequent windows, or preserves the previous working model on failure (`status="failed"`).

### Experience Replay vs. Adversarial Transformations
- **Experience replay** stores verified samples and (optionally) high-confidence pseudo-labeled samples, deduplicates by URL, evicts pseudo-labels before verified anchors when at capacity, and rejects `split="test"`/`is_eval=True` records to prevent evaluation leakage.
- **Adversarial transformations** (`adaptation/adversarial_generator.py`) are strictly an offline robustness testing utility (`assume_label_preservation=False`) and are **not** injected into replay or model training.

### Return Contract

`run_adaptation` returns a consistent dictionary across `performed`, `skipped`, and `failed`:
- `status`: `"performed"` | `"skipped"` | `"failed"`
- `updated`: `bool`
- `model` / `pipeline`: current or updated model object
- `model_version`: string version (e.g., `"v0"`, `"v1"`, ...)
- `samples_used`: total samples (`new_samples_used + replay_samples_used`)
- `adaptation_time` (and `adaptation_seconds` alias): elapsed seconds
- `accepted_pseudo_labels`, `accepted_verified_labels`, `rejected_uncertain_samples`, `selected_samples`, `replay_sample_count`, `reason`, `error`

## Running Tests

From the repository root:

```bash
python -m pytest tests/test_adaptation.py -v
```

## Current Limitations
- When `labels=None`, adaptation relies on high-confidence pseudo-labels from the current model; if severe drift makes the model confidently wrong or leaves all predictions uncertain, pseudo-labeling cannot recover without verified feedback.
- Updates require both classes (`0` and `1`) across incoming accepted samples plus replay memory.
