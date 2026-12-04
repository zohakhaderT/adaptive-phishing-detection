from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from features.feature_extractor import FEATURE_COLUMNS
from adaptation.replay_buffer import ReplayBuffer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES = ROOT / "data/processed/features.csv"
DEFAULT_SPLITS = ROOT / "data/validation/split_indices.csv"
DEFAULT_OUTPUT = ROOT / "data/replay/development_seed.json"

def build_development_samples(features_path=DEFAULT_FEATURES, splits_path=DEFAULT_SPLITS):
    frame = pd.read_csv(features_path)
    splits = pd.read_csv(splits_path)
    missing = [c for c in FEATURE_COLUMNS + ["label"] if c not in frame.columns]
    if missing: raise ValueError(f"Feature CSV missing columns: {missing}")
    if not {"row_index", "validation_split"}.issubset(splits.columns):
        raise ValueError("Split file must contain row_index and validation_split.")
    if len(frame) != len(splits): raise ValueError("Feature/split row counts differ; use matching artifacts.")
    if not np.array_equal(pd.to_numeric(splits.row_index).to_numpy(), np.arange(len(frame))):
        raise ValueError("row_index does not align with features.csv row order.")
    raw = pd.to_numeric(frame.label, errors="coerce")
    if raw.isna().any() or set(raw.unique()) != {0, 1}: raise ValueError("Raw labels must contain exactly 0 and 1.")
    # PhiUSIIL raw 0=phishing, 1=legitimate -> project 1=phishing, 0=legitimate.
    labels = (raw == 0).astype(int).to_numpy()
    X = frame[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(X.to_numpy(float)).all(): raise ValueError("Non-finite feature values.")
    partitions = splits.validation_split.astype(str).str.strip().str.lower()
    mask = partitions.eq("development").to_numpy()
    if not mask.any(): raise ValueError("No validation_split='development' rows.")
    samples, counts = [], {0: 0, 1: 0}
    for idx in np.flatnonzero(mask):
        label = int(labels[idx]); counts[label] += 1
        samples.append({"url": None, "features": X.iloc[idx].astype(float).tolist(),
            "feature_columns": list(FEATURE_COLUMNS), "label": label, "verified": True,
            "is_pseudo_label": False, "label_source": "dataset_ground_truth",
            "verification_method": "original_dataset_label", "split": "development",
            "validation_split": "development", "sample_id": f"development-row-{int(idx)}",
            "source": "PhiUSIIL_processed_features"})
        # Deduplicate before selection using the same precision as ReplayBuffer.
    # Exclude feature vectors that occur with conflicting labels.
    unique_by_key = {}
    conflicting_keys = set()

    for sample in samples:
        key = ",".join(
            f"{float(v):.17g}" for v in sample["features"]
        )

        if key not in unique_by_key:
            unique_by_key[key] = sample
        elif int(unique_by_key[key]["label"]) != int(sample["label"]):
            conflicting_keys.add(key)

    # Retain one representative of each unambiguous feature vector.
    samples = [
        sample
        for key, sample in unique_by_key.items()
        if key not in conflicting_keys
    ]

    safe_counts = {
        c: sum(int(sample["label"]) == c for sample in samples)
        for c in (0, 1)
    }

    if not safe_counts[0] or not safe_counts[1]:
        raise ValueError(
            f"Both classes must have unambiguous unique samples: {safe_counts}"
        )

    return samples, {
        str(k): v for k, v in counts.items()
    }

def select_balanced(samples, capacity, seed=42):
    if capacity < 2: raise ValueError("Capacity must be at least 2.")
    groups = {c: [s for s in samples if int(s["label"]) == c] for c in (0, 1)}
    if not groups[0] or not groups[1]: raise ValueError("Both classes required.")
    rng = np.random.default_rng(seed)
    n = min(capacity // 2, len(groups[0]), len(groups[1]))
    chosen = []
    for c in (0, 1):
        idx = rng.choice(len(groups[c]), size=n, replace=False)
        chosen.extend(groups[c][int(i)] for i in idx)
    rng.shuffle(chosen)
    return chosen

def seed_replay(features_path=DEFAULT_FEATURES, splits_path=DEFAULT_SPLITS, output_path=DEFAULT_OUTPUT, capacity=500, overwrite=False):
    output_path = Path(output_path)
    if output_path.exists() and not overwrite: raise FileExistsError(f"{output_path} exists; pass --overwrite to replace.")
    samples, source_counts = build_development_samples(features_path, splits_path)
    selected = select_balanced(samples, capacity)
    buf = ReplayBuffer(capacity=max(capacity, len(selected)), allow_pseudo_labels=False)
    inserted = sum(1 for sample in selected if buf.add_sample(sample))
    retained = {str(c): sum(1 for x in buf.get_samples() if x.get("verified") and int(x["label"]) == c) for c in (0,1)}
    if not retained["0"] or not retained["1"]: raise RuntimeError(f"Both classes not retained: {retained}")
    output_path.parent.mkdir(parents=True, exist_ok=True); buf.save(str(output_path))
    return {"development_class_counts": source_counts, "selected_class_counts": {str(c): sum(int(x["label"]) == c for x in selected) for c in (0,1)}, "retained_class_counts": retained, "rows_selected": len(selected), "rows_inserted": inserted, "output": str(output_path)}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", type=Path, default=DEFAULT_FEATURES); p.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT); p.add_argument("--capacity", type=int, default=500)
    p.add_argument("--overwrite", action="store_true"); a = p.parse_args()
    print(json.dumps(seed_replay(a.features, a.splits, a.output, a.capacity, a.overwrite), indent=2))
if __name__ == "__main__": main()
