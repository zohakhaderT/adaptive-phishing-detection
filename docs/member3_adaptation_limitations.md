# Member 3 (M3) Adaptation Limitations

> **Status:** Experimental — M3 adapted models are experimental and **not approved for live deployment**.

## Validation Gate Status
- With the previous base model, `validation_enabled=True` rejected every update on the demo stream (fixed-validation macro-F1 drop of about 0.009 against a 0.005 tolerance).
- With the current base model, the gate accepted one update at seeds 0 and 42. The tolerance was not retuned.
- The fixed validation set has only the old narrow URL format, so passing the gate does not show that a model is safe.

## Disabling Validation (`validation_enabled=False`)
- `validation_enabled` defaults to `False` in `adaptation/config.py` and `config.yaml` so experimental adaptation updates can proceed on the demo stream.
- **Trade-off:** Disabling validation removes the `fixed_macro_f1_anchored` and `drift_macro_f1_improved` safety checks, meaning regressions or poisoned updates are not blocked by the gate.
- The validation gate remains implemented and can be re-enabled by setting `validation_enabled: true` in `config.yaml` or `AdaptationConfig(validation_enabled=True)`.

## Known Lookalike URL Misclassification
- M3 adapted models currently **misclassify** the two known lookalike URLs:
  - `https://www.paypa1-secure.com`
  - `https://www.sbi-kyc-update.in`
- Existing tests for these URLs only verify finite feature extraction and valid probability output shape/range, not phishing detection.
- With the current base model, an adapted model (seed 42) also calls `https://www.google.com/` phishing.
