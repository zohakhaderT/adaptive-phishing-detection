# Audit Fix Notes

## Implemented in this archive

- Model updater version naming no longer advances the version counter before persistence succeeds.
- Model artifacts are written through temporary files and atomically replaced.
- Pipeline replay admission/persistence is rollback-capable: a replay-save failure restores updater state, replay memory, and removes the just-created model artifact.
- Replay-buffer writes are atomic; replay loads validate into a staging buffer before replacing live state.
- Configured replay state is loaded when an `AdaptationPipeline` is constructed.
- Replay additions made on safe-skip paths are persisted as well.
- YAML loading now maps supported `project`, `adaptation`, and `replay` settings and reports malformed/invalid configuration instead of silently ignoring it.
- Named feature DataFrames and declared feature schemas are checked against the model's feature columns; named columns are reordered safely.
- Stream payload normalization accepts `data` envelopes containing mappings, DataFrames, record lists, or URL lists. Unlabeled records go through confidence-filtered pseudo-label selection.
- The uncertain-sample review queue is bounded.
- Added regression tests for rollback, feature-schema validation, stream payload normalization, YAML loading, and replay persistence/reload.

## Verified

- `python -m compileall -q adaptation features tests`
- `python -m pytest -q`: **18 passed**

## Not completed because source files were not included

- Serving/model-registry integration (F-09): no registry implementation or serving integration module was present in the uploaded archive; `models/predict.py` is empty.
- Replacing stale duplicate copies outside this archive (F-05): this archive contains a single root `adaptation/` package, so other repository copies could not be located or updated.
- A Git commit/hash cannot be produced: the uploaded ZIP does not contain `.git` metadata.
