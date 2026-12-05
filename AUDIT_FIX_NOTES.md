# Audit Fix Notes (Member 3 — `member3-adaptation-v2`)

## Implemented

- **Canonical stream payload (F-07)**: `AdaptationPipeline` requires canonical keys (`window_id`, `features`, `urls`, `labels`). Passing a `data` envelope raises `ValueError` (`status="failed"`).
- **Feature schema validation (F-08)**: Named `DataFrame` columns and declared `feature_columns` are reindexed to Member 1's 16 canonical `FEATURE_COLUMNS`; missing/duplicate columns raise `ValueError` and extra columns emit a `UserWarning`.
- **Label modes & `{0, 1}` convention (F-14, F-22)**:
  - `pseudo` (default): confidence-filtered pseudo-labeling (`>= 0.85`) when `labels=None`; rejects supplied ground-truth labels.
  - `verified`: evaluation-only mode; computes `evaluation_accuracy` without training.
  - `analyst_verified`: trains on supplied `{0, 1}` verified labels (e.g., M5's ~5% analyst budget), ignores unlabelled rows (`unlabeled_ignored`), refuses eval-flagged rows, and computes `evaluation_accuracy` before updating.
- **Transactional updates & atomic replay (F-06, F-16)**:
  - `ModelUpdater.prepare_update` / `commit_staged_update` and `ReplayBuffer.stage_save` / `commit_staged_save` write to temporary files and use `os.replace`.
  - Process-level rollback restores `ModelUpdater` state, unlinks any committed candidate artifact, restores `ReplayBuffer` state, and cleans up `.tmp` files on any staging or commit failure. *(Guarantees process-level rollback on exceptions; does not provide OS power-loss crash consistency.)*
  - Insufficient-data / single-class conditions return `status="skipped"`; invalid labels, malformed features, and runtime/persistence errors return `status="failed"`.
- **Duplicate code (F-05)**: Completed on this branch; only the root `adaptation/` package exists (`adaptive-phishing-member3/` was removed).
- **Model-registry handoff (F-09)**: Versioned `model_v{N}.joblib` artifacts are persisted in `model_storage_dir` and documented in `README.md` for Member 4 (no `active.json` manifest or serving endpoint is built in M3).

## Verified

- `python -m compileall -q adaptation tests`
- `python -m pytest -q`: **30 passed**
