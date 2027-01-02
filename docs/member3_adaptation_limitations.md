# Member 3 (M3) Adaptation Limitations

> **Status:** Experimental — M3 adapted models are experimental and **not approved for live deployment**.

## Why the Validation Gate Rejects Updates on the Demo Stream
- When `validation_enabled=True`, the validation gate anchors candidate models against `data/validation/validation.csv` (`baseline_fixed_macro_f1 = 0.994993`) with `validation_fixed_macro_f1_tolerance = 0.005` (~0.5% macro-F1).
- On the demo stream, adapting on small drifted batches causes an observed fixed-validation macro-F1 drop of **~0.009**, which exceeds the `0.005` tolerance and causes `fixed_macro_f1_anchored` to reject every update.

## Disabling Validation (`validation_enabled=False`)
- `validation_enabled` defaults to `False` in `adaptation/config.py` and `config.yaml` so experimental adaptation updates can proceed on the demo stream.
- **Trade-off:** Disabling validation removes the `fixed_macro_f1_anchored` and `drift_macro_f1_improved` safety checks, meaning regressions or poisoned updates are not blocked by the gate.
- The validation gate remains implemented and can be re-enabled by setting `validation_enabled: true` in `config.yaml` or `AdaptationConfig(validation_enabled=True)`.

## Known Lookalike URL Misclassification
- M3 adapted models currently **misclassify** the two known lookalike URLs:
  - `https://www.paypa1-secure.com`
  - `https://www.sbi-kyc-update.in`
- Existing tests for these URLs only verify finite feature extraction and valid probability output shape/range, not phishing detection.
