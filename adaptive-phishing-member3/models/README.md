# Models Directory

This directory stores serialized model artifacts generated during the adaptation lifecycle.

## Artifact Structure

- `model_v0.joblib`: Baseline model artifact (preserved and never overwritten).
- `model_v1.joblib`, `model_v2.joblib`, ...: Successive adapted model checkpoints saved after drift-triggered retraining on verified samples.

## Integrity Notes

- Models in this directory are serialized using `joblib`.
- In a production integration with the team repository, Member 1's initial model weights will populate `model_v0.joblib`.
- Unverified samples are strictly excluded from participating in any model saved here.
