"""Real-Source Cross-Domain Drift Validation for Member 2.

Evaluates the PSI drift detector on real URL feature distributions across
independent data sources without synthetic feature offsets:
- Reference: PhiUSIIL training rows (grouped_split == 'train').
- Control:   Windows of 500 from PhiUSIIL held-out rows (grouped_split == 'test')
             to measure False Alarm Rate (FAR).
- Real shift: Windows of 500 from data/external/test_urls.csv (URL-Phish),
              extracted via features.feature_extractor.extract_features,
              to measure Detection Rate (TPR).

Runs across:
- url_format: 'raw' (as-is) and 'format_normalised' (scheme, leading 'www.',
  and trailing slashes removed from reference, control, and external URLs
  before feature extraction)
- mix_mode: 'natural' (each source's own class proportions) and 'matched'
  (each window matches the reference phishing fraction)

Safety: URLs are processed as text only for lexical feature extraction and are
never opened, fetched, or printed.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drift.config import DriftConfig, load_drift_config
from drift.drift_detector import detect_drift
from drift.schema import FEATURE_COLUMNS
from experiments.validate_phiusiil_drift import DEFAULT_SPLIT_INDICES_PATH
from features.feature_extractor import extract_features

DEFAULT_PHIUSIIL_PATH = REPO_ROOT / "data" / "processed" / "features.csv"
DEFAULT_EXTERNAL_PATH = REPO_ROOT / "data" / "external" / "test_urls.csv"
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


def normalize_url_format(url: str) -> str:
    """Strip scheme, leading 'www.', and trailing slashes for format-normalised comparison."""
    s = _SCHEME_RE.sub("", str(url).strip())
    if s.lower().startswith("www."):
        s = s[4:]
    return s.rstrip("/")


def _extract_feature_frame(urls: Sequence[str], *, normalise_format: bool) -> pd.DataFrame:
    """Extract canonical 16 features from URLs as text only."""
    if normalise_format:
        rows = [extract_features(normalize_url_format(u)) for u in urls]
    else:
        rows = [extract_features(u) for u in urls]
    return pd.DataFrame(rows, columns=list(FEATURE_COLUMNS)).astype(float)


def _load_phiusiil_splits(
    features_path: Path,
    split_indices_path: Path,
) -> tuple[pd.DataFrame, pd.Series, pd.Series | None, pd.DataFrame, pd.Series, pd.Series | None, set[str]]:
    """Load PhiUSIIL train (reference) and grouped held-out test (control) pools.

    Normalizes raw PhiUSIIL labels (0=phishing, 1=legitimate) to project convention
    (0=legitimate, 1=phishing). Returns (ref_X, ref_y, ref_urls, ctrl_X, ctrl_y, ctrl_urls, known_urls).
    """
    df = pd.read_csv(features_path)
    splits = pd.read_csv(split_indices_path)

    required_feat = set(FEATURE_COLUMNS) | {"label"}
    missing_feat = sorted(required_feat - set(df.columns))
    if missing_feat:
        raise ValueError(f"PhiUSIIL features CSV missing columns: {missing_feat}")
    if "grouped_split" not in splits.columns or "row_index" not in splits.columns:
        raise ValueError("split_indices CSV must contain 'row_index' and 'grouped_split'.")
    if len(df) != len(splits):
        raise ValueError(
            f"Row count mismatch between {features_path} ({len(df)}) and {split_indices_path} ({len(splits)})."
        )

    split_tags = splits["grouped_split"].astype(str).str.strip().str.lower()
    train_mask = (split_tags == "train").to_numpy()
    test_mask = (split_tags == "test").to_numpy()
    if not train_mask.any() or not test_mask.any():
        raise ValueError("split_indices must contain both 'train' and 'test' rows in grouped_split.")

    # Raw PhiUSIIL: 0=phishing, 1=legitimate -> project: 1=phishing, 0=legitimate.
    raw_labels = pd.to_numeric(df["label"], errors="raise").astype(int)
    if not set(raw_labels.unique()).issubset({0, 1}):
        raise ValueError("PhiUSIIL labels must contain only 0 and 1.")
    project_labels = (raw_labels == 0).astype(int)

    known_urls: set[str] = set()
    ref_urls: pd.Series | None = None
    ctrl_urls: pd.Series | None = None
    if "url" in df.columns:
        known_urls = set(df["url"].dropna().astype(str).tolist())
        ref_urls = df.loc[train_mask, "url"].astype(str).reset_index(drop=True)
        ctrl_urls = df.loc[test_mask, "url"].astype(str).reset_index(drop=True)

    X_all = df[list(FEATURE_COLUMNS)].astype(float)
    ref_X = X_all.loc[train_mask].reset_index(drop=True)
    ref_y = project_labels.loc[train_mask].reset_index(drop=True)
    ctrl_X = X_all.loc[test_mask].reset_index(drop=True)
    ctrl_y = project_labels.loc[test_mask].reset_index(drop=True)
    return ref_X, ref_y, ref_urls, ctrl_X, ctrl_y, ctrl_urls, known_urls


def _load_external_urls(
    external_path: Path,
    known_urls: set[str],
    *,
    exclude_known_urls: bool = True,
) -> tuple[list[str], pd.Series, int]:
    """Load external URL strings and project-convention labels, removing PhiUSIIL overlaps."""
    ext = pd.read_csv(external_path).dropna(subset=["url", "label"]).drop_duplicates("url")
    ext_labels = pd.to_numeric(ext["label"], errors="raise").astype(int)
    if not set(ext_labels.unique()).issubset({0, 1}):
        raise ValueError("External dataset labels must use project convention {0, 1}.")

    overlap_removed = 0
    if exclude_known_urls and known_urls:
        overlap_mask = ext["url"].astype(str).isin(known_urls)
        overlap_removed = int(overlap_mask.sum())
        ext = ext.loc[~overlap_mask].copy()
        ext_labels = ext_labels.loc[ext.index]

    if ext.empty:
        raise ValueError("No external rows remain after filtering.")

    return ext["url"].astype(str).tolist(), ext_labels.reset_index(drop=True), overlap_removed


def _sample_windows(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    window_size: int,
    n_windows: int,
    mix_mode: str,
    target_phishing_rate: float,
    seed: int,
) -> list[tuple[pd.DataFrame, float]]:
    """Sample non-overlapping windows under 'natural' or 'matched' class mix."""
    rng = np.random.default_rng(seed)
    windows: list[tuple[pd.DataFrame, float]] = []

    if mix_mode == "natural":
        max_possible = min(n_windows, len(X) // window_size)
        if max_possible == 0:
            raise ValueError(f"Need at least {window_size} rows for natural sampling, got {len(X)}.")
        perm = rng.permutation(len(X))[: max_possible * window_size]
        for w_idx in range(max_possible):
            sl = perm[w_idx * window_size : (w_idx + 1) * window_size]
            windows.append((X.iloc[sl].reset_index(drop=True), float(y.iloc[sl].mean())))
        return windows

    if mix_mode == "matched":
        n_phish = int(round(target_phishing_rate * window_size))
        n_legit = window_size - n_phish
        if n_phish <= 0 or n_legit <= 0:
            raise ValueError(
                f"Matched class counts must both be positive, got n_phish={n_phish}, n_legit={n_legit}."
            )
        phish_idx = np.flatnonzero((y == 1).to_numpy())
        legit_idx = np.flatnonzero((y == 0).to_numpy())
        max_possible = min(n_windows, len(phish_idx) // n_phish, len(legit_idx) // n_legit)
        if max_possible == 0:
            raise ValueError(
                f"Insufficient per-class rows for matched windows of size {window_size} "
                f"(need {n_phish} phishing, {n_legit} legit; have {len(phish_idx)}, {len(legit_idx)})."
            )
        phish_perm = rng.permutation(phish_idx)
        legit_perm = rng.permutation(legit_idx)
        for w_idx in range(max_possible):
            p_slice = phish_perm[w_idx * n_phish : (w_idx + 1) * n_phish]
            l_slice = legit_perm[w_idx * n_legit : (w_idx + 1) * n_legit]
            combined = np.concatenate([p_slice, l_slice])
            rng.shuffle(combined)
            windows.append((X.iloc[combined].reset_index(drop=True), float(y.iloc[combined].mean())))
        return windows

    raise ValueError(f"Unsupported mix_mode: {mix_mode!r}. Expected 'natural' or 'matched'.")


def _evaluate_pool(
    reference_X: pd.DataFrame,
    pool_X: pd.DataFrame,
    pool_y: pd.Series,
    *,
    url_format: str,
    source_name: str,
    mix_mode: str,
    target_phishing_rate: float,
    seeds: Sequence[int],
    n_windows: int,
    cfg: DriftConfig,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate drift across seeds for one (url_format, mix_mode, source) combination."""
    records: list[dict[str, Any]] = []
    seed_alert_rates: list[float] = []
    feature_counts: Counter[str] = Counter()

    for seed in seeds:
        windows = _sample_windows(
            pool_X,
            pool_y,
            window_size=cfg.window_size,
            n_windows=n_windows,
            mix_mode=mix_mode,
            target_phishing_rate=target_phishing_rate,
            seed=int(seed),
        )
        alerts_in_seed = 0
        for w_id, (win_X, phish_frac) in enumerate(windows, start=1):
            res = detect_drift(
                reference_data=reference_X,
                current_window=win_X,
                window_id=w_id,
                config=cfg,
            )
            if res["drift_detected"]:
                alerts_in_seed += 1
            for feat in res["shifted_features"]:
                feature_counts[feat] += 1
            records.append({
                "url_format": url_format,
                "mix_mode": mix_mode,
                "source": source_name,
                "seed": int(seed),
                "window_id": w_id,
                "window_size": len(win_X),
                "phishing_fraction": round(phish_frac, 4),
                "drift_detected": bool(res["drift_detected"]),
                "drift_score": float(res["drift_score"]),
                "mean_psi": float(res["mean_psi"]),
                "max_psi": float(res["max_psi"]),
                "shifted_features": list(res["shifted_features"]),
                "feature_psi": dict(res["feature_psi"]),
            })
        seed_alert_rates.append(alerts_in_seed / len(windows))

    summary = {
        "url_format": url_format,
        "mix_mode": mix_mode,
        "source": source_name,
        "seeds": [int(s) for s in seeds],
        "total_windows": len(records),
        "alerts": sum(1 for r in records if r["drift_detected"]),
        "alert_rate_mean": round(float(np.mean(seed_alert_rates)), 4),
        "alert_rate_std": round(float(np.std(seed_alert_rates)), 4),
        "mean_drift_score": round(float(np.mean([r["drift_score"] for r in records])), 4),
        "mean_psi": round(float(np.mean([r["mean_psi"] for r in records])), 4),
        "max_psi_mean": round(float(np.mean([r["max_psi"] for r in records])), 4),
        "mean_phishing_fraction": round(float(np.mean([r["phishing_fraction"] for r in records])), 4),
        "shifted_feature_counts": [
            {"feature": feat, "windows_shifted": count}
            for feat, count in feature_counts.most_common()
        ],
    }
    return records, summary


def run_real_source_drift(
    *,
    phiusiil_path: str | Path = DEFAULT_PHIUSIIL_PATH,
    split_indices_path: str | Path = DEFAULT_SPLIT_INDICES_PATH,
    external_path: str | Path = DEFAULT_EXTERNAL_PATH,
    output_dir: str | Path = "evaluation/results",
    seeds: Sequence[int] = DEFAULT_SEEDS,
    n_windows: int = 20,
    exclude_known_urls: bool = True,
    config: DriftConfig | Mapping[str, Any] | str | Path | None = None,
) -> dict[str, Any]:
    """Run real-source cross-domain drift validation and persist CSV/JSON results."""
    cfg = load_drift_config(config)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_raw_X, ref_y, ref_urls, ctrl_raw_X, ctrl_y, ctrl_urls, known_urls = _load_phiusiil_splits(
        Path(phiusiil_path), Path(split_indices_path)
    )
    if ref_urls is None or ctrl_urls is None:
        raise ValueError("PhiUSIIL features CSV must include 'url' column for format-normalised evaluation.")

    ext_urls, ext_y, overlap_removed = _load_external_urls(
        Path(external_path), known_urls, exclude_known_urls=exclude_known_urls
    )
    ref_phish_rate = float(ref_y.mean())

    feature_pools = {
        "raw": (
            ref_raw_X,
            ctrl_raw_X,
            _extract_feature_frame(ext_urls, normalise_format=False),
        ),
        "format_normalised": (
            _extract_feature_frame(ref_urls.tolist(), normalise_format=True),
            _extract_feature_frame(ctrl_urls.tolist(), normalise_format=True),
            _extract_feature_frame(ext_urls, normalise_format=True),
        ),
    }

    all_records: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for url_format in ("raw", "format_normalised"):
        ref_X, ctrl_X, ext_X = feature_pools[url_format]
        for mix_mode in ("natural", "matched"):
            for source_name, pool_X, pool_y in (
                ("phiusiil_control", ctrl_X, ctrl_y),
                ("external_url_phish", ext_X, ext_y),
            ):
                recs, summary = _evaluate_pool(
                    ref_X,
                    pool_X,
                    pool_y,
                    url_format=url_format,
                    source_name=source_name,
                    mix_mode=mix_mode,
                    target_phishing_rate=ref_phish_rate,
                    seeds=seeds,
                    n_windows=n_windows,
                    cfg=cfg,
                )
                all_records.extend(recs)
                summaries.append(summary)

    csv_rows = [
        {
            "url_format": r["url_format"],
            "mix_mode": r["mix_mode"],
            "source": r["source"],
            "seed": r["seed"],
            "window_id": r["window_id"],
            "window_size": r["window_size"],
            "phishing_fraction": r["phishing_fraction"],
            "drift_detected": r["drift_detected"],
            "drift_score": r["drift_score"],
            "mean_psi": r["mean_psi"],
            "max_psi": r["max_psi"],
            "shifted_features": "|".join(r["shifted_features"]),
        }
        for r in all_records
    ]
    pd.DataFrame(csv_rows).to_csv(out_dir / "real_source_drift_windows.csv", index=False)

    report = {
        "status": "completed",
        "note": "Covariate drift validation only; does not evaluate or claim classifier recovery.",
        "config": {
            "window_size": cfg.window_size,
            "psi_feature_threshold": cfg.psi_feature_threshold,
            "drift_score_threshold": cfg.drift_score_threshold,
            "aggregation_method": cfg.aggregation_method,
            "bins": cfg.bins,
            "epsilon": cfg.epsilon,
        },
        "datasets": {
            "reference_rows": len(ref_raw_X),
            "reference_phishing_fraction": round(ref_phish_rate, 4),
            "control_rows": len(ctrl_raw_X),
            "control_phishing_fraction": round(float(ctrl_y.mean()), 4),
            "external_rows": len(ext_urls),
            "external_phishing_fraction": round(float(ext_y.mean()), 4),
            "external_overlap_removed": overlap_removed,
        },
        "summaries": summaries,
        "windows": all_records,
    }
    (out_dir / "real_source_drift_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phiusiil-path", type=Path, default=DEFAULT_PHIUSIIL_PATH)
    parser.add_argument("--split-indices", type=Path, default=DEFAULT_SPLIT_INDICES_PATH)
    parser.add_argument("--external-path", type=Path, default=DEFAULT_EXTERNAL_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation/results"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--n-windows", type=int, default=20)
    args = parser.parse_args()

    report = run_real_source_drift(
        phiusiil_path=args.phiusiil_path,
        split_indices_path=args.split_indices,
        external_path=args.external_path,
        output_dir=args.output_dir,
        seeds=args.seeds,
        n_windows=args.n_windows,
    )
    for s in report["summaries"]:
        metric_name = "FAR" if s["source"] == "phiusiil_control" else "TPR"
        feats = ", ".join(
            f"{item['feature']}({item['windows_shifted']})"
            for item in s["shifted_feature_counts"]
        )
        print(
            f"[{s['url_format']:17s} | {s['mix_mode']:7s}] {s['source']:18s} | "
            f"{metric_name}={s['alert_rate_mean']:.4f} +/- {s['alert_rate_std']:.4f} | "
            f"mean_score={s['mean_drift_score']:.4f} | shifted=[{feats}]"
        )


if __name__ == "__main__":
    main()
