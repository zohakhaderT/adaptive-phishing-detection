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
