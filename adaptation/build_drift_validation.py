"""Build data/validation/validation_drift.csv: the clean validation rows plus a
shifted copy of them. Run once from the repo root:
    python -m adaptation.build_drift_validation
Limitation: it uses the same shift function as the simulated stream, so results
with this gate are optimistic about unknown kinds of drift."""
import pandas as pd

from drift.stream_generator import synthesize_feature_shift
from features.feature_extractor import FEATURE_COLUMNS

SHIFTED = ["url_length", "hostname_length", "path_length", "num_digits",
           "num_hyphens", "num_subdomains"]

clean = pd.read_csv("data/validation/validation.csv")
shifted = synthesize_feature_shift(clean[FEATURE_COLUMNS], features_to_shift=SHIFTED,
                                   shift_magnitude=1.8, random_seed=1234)
shifted["label"] = clean["label"].to_numpy()
out = pd.concat([clean[FEATURE_COLUMNS + ["label"]], shifted[FEATURE_COLUMNS + ["label"]]])
out.to_csv("data/validation/validation_drift.csv", index=False)
print("rows:", len(out))
