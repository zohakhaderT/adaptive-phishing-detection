"""End-to-end pipeline (Member 5).

For every window of URL feature rows:
    predict (M1 model) -> check drift (M2) -> adapt if drift (M3) -> next window.
Three strategies are run on the same stream and compared:
    static    train once, never update
    periodic  retrain every N windows on the most recent labelled windows
    adaptive  monitor drift; update only when drift is detected, using a limited
              number of verified labels (most uncertain samples) plus replay

Run from the repo root:
    python main_pipeline.py --demo                      # synthetic data, no other files needed
    python main_pipeline.py --strategy all              # real data from data/processed/features.csv
Logs are written to evaluation/results/ (the files the backend and dashboard read).
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import metrics as mt
from evaluation.result_logger import ResultLogger
from integration import adapters as ad
from integration.publish import publish_model, reset_active

LABEL_NAMES = {"label", "class", "target", "phishing", "status", "y"}
LOG_FILES = ["predictions.csv", "drift_events.csv", "adaptation_events.csv",
             "model_versions.csv", "metrics.json", "distributions.json"]


@dataclass
class Config:
    data: str = "data/processed/features.csv"
    model: str = "models/xgboost_grouped.joblib"
    feature_columns: str = "models/feature_columns.joblib"
    label_col: str | None = None
    phishing_label: int = 1          # label value that means phishing (confirm with Member 1)
    window_size: int | None = None   # None = read stream.window_size from config.yaml
    n_windows: int = 12
    drift_start: int = 5             # first window with injected drift
    drift_kind: str = "sudden"       # sudden | gradual
    stream: str = "m2"              # own | m2 (Member 2 generate_stream)
    severity: float = 0.8            # features are scaled by (1 + severity) after the onset
    shift_features: tuple = ("url_length", "hostname_length", "path_length", "num_digits",
                             "num_hyphens", "num_subdomains")
    seed: int = 42
    retrain_every: int = 4
    retrain_lookback: int = 3
    label_budget: float = 0.05       # fraction of a drifted window whose labels get verified
    min_labels: int = 20
    detector: str = "m2"           # auto | m2 | stand-in | pkg.module:function
    adaptation: str = "m3"         # auto | stand-in | pkg.module:function (Member 3)
    out_dir: str = "evaluation/results"
    log_predictions: str = "sample"  # all | sample | none
    publish: str = "adaptive"        # strategy whose logs the backend/dashboard read
    models_dir: str | None = None
    split_indices: str = "evaluation/split_indices.csv"   # M1's split file (row_index, baseline_split, grouped_split)
    split_variant: str = "grouped"   # grouped | baseline
    allow_leaky_stream: bool = False # NOT for the presentation: stream may include training rows
    periodic_seed: bool = False      # give periodic the same 522 seed rows as adaptive

def resolve_config(cfg):
    """Fill window_size from config.yaml (stream.window_size) unless it was set explicitly."""
    if cfg.window_size is None:
        from drift.config import load_drift_config
        cfg.window_size = load_drift_config().window_size
    return cfg

# ------------------------------------------------------------------ data
def find_label_col(df, wanted=None):
    if wanted:
        if wanted not in df.columns:
            raise ValueError(f"Label column '{wanted}' not found. Columns: {list(df.columns)}")
        return wanted
    for c in df.columns:
        if str(c).lower() in LABEL_NAMES:
            return c
    raise ValueError(f"Could not find the label column. Use --label-col. Columns: {list(df.columns)}")


def to_int_labels(series, phishing_label):
    if series.dtype == object:
        low = series.astype(str).str.lower()
        return low.map(lambda v: phishing_label if "phish" in v or v in ("1", "bad", "malicious")
                       else 1 - phishing_label).astype(int)
    return 1 - series.astype(int)  # features.csv: 0 = phishing; M1 model: 1 = phishing


def load_dataset(cfg):
    df = pd.read_csv(cfg.data)
    label_col = find_label_col(df, cfg.label_col)
    cols = ad.load_feature_columns(cfg.feature_columns)
    if cols is None:
        cols = [c for c in df.select_dtypes("number").columns if c != label_col]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Feature columns missing from {cfg.data}: {missing}. "
                         f"Columns in file: {list(df.columns)}")
    return df[cols].astype(float), to_int_labels(df[label_col], cfg.phishing_label)

TEST_SPLIT_NAMES = {"test", "heldout", "held_out", "held-out"}


def heldout_indices(split_path, variant, total_rows):
    """Row positions of the held-out test split in Member 1's split file."""
    if variant not in ("grouped", "baseline"):
        raise ValueError(f"split variant must be 'grouped' or 'baseline', got {variant!r}.")
    path = Path(split_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Split file not found: {path}. Build it with Member 1's scripts. "
            "(--allow-leaky-stream skips this check, but the stream may then include training rows.)")
    sp = pd.read_csv(path)
    col = f"{variant}_split"
    for needed in ("row_index", col):
        if needed not in sp.columns:
            raise ValueError(f"{path} must have columns 'row_index' and '{col}'; found {list(sp.columns)}.")
    is_test = sp[col].astype(str).str.strip().str.lower().isin(TEST_SPLIT_NAMES)
    idx = np.sort(sp.loc[is_test, "row_index"].astype(int).to_numpy())
    if len(idx) == 0:
        raise ValueError(f"No held-out ('test') rows found in column '{col}' of {path}.")
    if idx.min() < 0 or idx.max() >= total_rows:
        raise ValueError(f"{path} refers to rows outside the dataset (dataset has {total_rows} rows).")
    return idx


def select_heldout(X, y, cfg):
    """Keep only held-out rows so the stream never contains rows the model trained on."""
    idx = heldout_indices(cfg.split_indices, cfg.split_variant, len(X))
    return X.iloc[idx], y.iloc[idx]
def build_stream_m2(X, y, cfg):
    """Windows from Member 2's generate_stream(). The label travels as an extra column
    that is never shifted, then is split off, so the window format stays {"id","X","y"}."""
    from drift.stream_generator import generate_stream
    need = cfg.window_size * cfg.n_windows
    if len(X) < need:
        raise ValueError(f"Need {need} rows for {cfg.n_windows} windows, have {len(X)}.")
    idx = np.random.default_rng(cfg.seed).permutation(len(X))[:need]
    X, y = X.iloc[idx].copy(), y.iloc[idx].copy()
    shift_cols = [c for c in cfg.shift_features if c in X.columns] or list(X.columns[:3])
    data = X.copy()
    data["__label__"] = y.to_numpy()
    kind = "none" if cfg.drift_start > cfg.n_windows else cfg.drift_kind
    gen = generate_stream(data, window_size=cfg.window_size, drift_type=kind,
                          drift_start_window=int(cfg.drift_start),
                          features_to_shift=shift_cols,
                          shift_magnitude=1.0 + float(cfg.severity),
                          random_seed=int(cfg.seed))
    windows = []
    for w in gen:
        d = w["data"]
        windows.append({
            "id": int(w["window_id"]),
            "X": d.drop(columns="__label__").astype(float),
            "y": d["__label__"].astype(int)
        })
    return windows[:cfg.n_windows], shift_cols


def build_stream(X, y, cfg):
    if getattr(cfg, "stream", "own") == "m2":
        return build_stream_m2(X, y, cfg)
    return build_stream_own(X, y, cfg)


def build_stream_own(X, y, cfg):
    """Cut the data into windows and inject drift from cfg.drift_start on.
    Placeholder for M2's generate_stream(): swap it in here once its signature is wired."""
    need = cfg.window_size * cfg.n_windows
    if len(X) < need:
        raise ValueError(f"Need {need} rows for {cfg.n_windows} windows, have {len(X)}.")
    idx = np.random.default_rng(cfg.seed).permutation(len(X))[:need]
    X, y = X.iloc[idx], y.iloc[idx]
    shift_cols = [c for c in cfg.shift_features if c in X.columns] or list(X.columns[:3])
    windows = []
    for w in range(cfg.n_windows):
        sl = slice(w * cfg.window_size, (w + 1) * cfg.window_size)
        Xw, yw, wid = X.iloc[sl].reset_index(drop=True), y.iloc[sl].reset_index(drop=True), w + 1
        if wid >= cfg.drift_start:
            ramp = min(1.0, (wid - cfg.drift_start + 1) / 3) if cfg.drift_kind == "gradual" else 1.0
            Xw[shift_cols] = Xw[shift_cols] * (1 + cfg.severity * ramp)
        windows.append({"id": wid, "X": Xw, "y": yw})
    return windows, shift_cols

def replay_seed_rows(X, y, cfg, n=500):
    """Labelled rows that are NOT part of the stream, used to seed replay."""
    used = cfg.window_size * cfg.n_windows
    pick = np.random.default_rng(cfg.seed).permutation(len(X))[used:used + n]
    if len(pick) == 0:
        raise ValueError("No rows left outside the stream to seed replay.")
    return X.iloc[pick], y.iloc[pick]

def development_seed_frame(columns, path="data/replay/development_seed.json"):
    """M3's 522 development rows (label 1 = phishing), for --periodic-seed."""
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    X = pd.DataFrame([r["features"] for r in rows], columns=rows[0]["feature_columns"])
    return X[columns].astype(float), pd.Series([int(r["label"]) for r in rows])


# ------------------------------------------------------------ label policy
def reveal_labels(y, p_phish, cfg, seed_offset=0):
    """Simulates an analyst verifying a reproducible seeded random sample of a drifted window.
    Does not use ground-truth labels or model uncertainty for selection.
    Returns the true labels for those rows and NaN for all others."""
    k = min(len(y), max(cfg.min_labels, int(cfg.label_budget * len(y))))
    rng = np.random.default_rng(cfg.seed + seed_offset)
    pick = rng.choice(len(y), size=k, replace=False)
    out = pd.Series(np.nan, index=y.index, dtype=float)
    out.iloc[pick] = y.iloc[pick].astype(float)
    return out


def make_retrainer(base_model):
    import xgboost as xgb
    params = base_model.get_params()

    def retrain(X, y):
        return xgb.XGBClassifier(**params).fit(X, y)
    return retrain


# ------------------------------------------------------------- one strategy
def run_strategy(name, windows, base_model, cfg, detector, adapt, retrain, out_dir):
    log = ResultLogger(out_dir)
    model, version, counter = base_model, "v1", 1
    reference = windows[0]["X"]
    f1_by_window, detected, rows, seen_versions = {}, [], [], set()
    updates = labels_used = 0
    update_seconds = 0.0
    last_drift_window = windows[-1]
    hist = []
    t_run = time.perf_counter()
    for win in windows:
        wid, X, y = win["id"], win["X"], win["y"]
        p = ad.phishing_proba(model, X, cfg.phishing_label)
        pred = p >= 0.5
        m = mt.window_metrics((y == cfg.phishing_label).to_numpy(), pred)
        rows.append(m)
        f1_by_window[wid] = m["macro_f1"]
        if version not in seen_versions:
            log.model_version(version, m["macro_f1"])
            seen_versions.add(version)
        if cfg.log_predictions != "none":
            n = len(y) if cfg.log_predictions == "all" else min(200, len(y))
            conf = np.where(pred, p, 1 - p)
            log.predictions(wid, X.index[:n], y.to_numpy()[:n],
                            pred[:n].astype(int), conf[:n], version)

        if name == "adaptive" and wid == 1:
            log.drift(wid, False, 0.0, m["macro_f1"], [])  # reference window
        if name == "adaptive" and wid > 1:
            res = detector(reference, X, wid)
            log.drift(wid, res["drift"], res["score"], m["macro_f1"], res["shifted_features"])
            if res["drift"]:
                detected.append(wid)
                last_drift_window = win
                event = {"drift": True, "score": res["score"], "drift_detected": True,
                         "drift_score": res["score"], "window_id": wid,
                         "shifted_features": res["shifted_features"]}
                data = {"window_id": wid, "urls": None, "features": X,
                        "labels": reveal_labels(y, p, cfg, seed_offset=wid)}
                out = adapt(event, data, model)
                if out["updated"]:
                    counter += 1
                    new_v = out["model_version"] if out["model_version"] not in (None, version) else f"v{counter}"
                    model, version, reference = out["model"], new_v, X
                    updates += 1
                    labels_used += out["samples_used"]
                    update_seconds += out["adaptation_seconds"]
                    if cfg.models_dir:
                        publish_model(model, version, cfg.models_dir)
                log.adaptation(wid, out["updated"], out["samples_used"], version,
                               out["adaptation_seconds"], out["status"], out["reason"])
        elif name == "periodic":
            hist.append((X, y))
            if wid % cfg.retrain_every == 0 and wid < len(windows):
                use = hist[-cfg.retrain_lookback:]
                Xtr, ytr = pd.concat([h[0] for h in use]), pd.concat([h[1] for h in use])
                new_labels = len(ytr)
                if cfg.periodic_seed:
                    sX, sy = development_seed_frame(list(Xtr.columns))
                    Xtr, ytr = pd.concat([Xtr, sX]), pd.concat([ytr, sy])
                t0 = time.perf_counter()
                model = retrain(Xtr, ytr)
                dt = time.perf_counter() - t0
                counter += 1
                version = f"v{counter}"
                updates += 1
                labels_used += new_labels
                update_seconds += dt
                log.adaptation(wid, True, new_labels, version, dt)

    onset = cfg.drift_start
    counts = {k: sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "tn")}
    tp, fp, fn, tn = (counts[k] for k in ("tp", "fp", "fn", "tn"))
    f1_phish = 2 * tp / max(2 * tp + fp + fn, 1)
    f1_legit = 2 * tn / max(2 * tn + fn + fp, 1)
    total = max(tp + fp + fn + tn, 1)
    summary = {
        "strategy": name, **mt.overall(rows), **counts,
        "fpr": fp / max(fp + tn, 1),
        "weighted_f1": (f1_phish * (tp + fn) + f1_legit * (tn + fp)) / total,
        "updates": updates, "labels_used": labels_used,
        "update_seconds": round(update_seconds, 3),
        "run_seconds": round(time.perf_counter() - t_run, 3),
        "detection_delay": mt.detection_delay(onset, detected) if name == "adaptive" else None,
        "false_alarms": mt.false_alarms(onset, detected) if name == "adaptive" else None,
        "recovery": mt.recovery(f1_by_window, onset),
        "macro_f1_before_drift": float(np.mean([v for w, v in f1_by_window.items() if w < onset] or [0])),
        "macro_f1_after_drift": float(np.mean([v for w, v in f1_by_window.items() if w >= onset] or [0])),
    }
    feats = [c for c in ("url_length", "num_subdomains") if c in reference.columns] or list(reference.columns[:2])
    log.distributions(windows[0]["X"], last_drift_window["X"], feats)
    log.close({"accuracy": summary["accuracy"], "phishingRecall": summary["recall"],
               "macroF1": summary["macro_f1"], **summary})
    return summary


# --------------------------------------------------------------- reporting
def write_comparison(summaries, out_dir):
    cols = ["strategy", "accuracy", "precision", "recall", "f1", "macro_f1", "updates",
            "labels_used", "update_seconds", "detection_delay", "false_alarms", "recovery",
            "macro_f1_before_drift", "macro_f1_after_drift",
            "weighted_f1", "fpr", "tp", "fp", "fn", "tn"]
    df = pd.DataFrame(summaries)[cols]
    df.to_csv(Path(out_dir) / "comparison.csv", index=False)

    int_cols = {"updates", "labels_used", "detection_delay", "false_alarms", "tp", "fp", "fn", "tn"}

    def fmt(v, c):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "N/A"
        if c in int_cols:
            return str(int(v))
        return f"{v:.4f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r[c], c) for c in cols) + " |" for r in df.to_dict("records")]
    (Path(out_dir) / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "\n".join(lines)


def publish(out_dir, strategy):
    src = Path(out_dir) / strategy
    for f in LOG_FILES:
        if (src / f).exists():
            shutil.copy(src / f, Path(out_dir) / f)


def run_all(cfg, X, y, base_model, strategies):
    windows, shift_cols = build_stream(X, y, cfg)
    detector, adapt = ad.load_detector(cfg.detector), ad.load_adaptation(cfg.adaptation)
    retrain = make_retrainer(base_model)
    if cfg.models_dir and "adaptive" in strategies:
        reset_active(cfg.models_dir)
    print(f"Stream: {cfg.n_windows} windows x {cfg.window_size}, drift from window "
          f"{cfg.drift_start} ({cfg.drift_kind}, severity {cfg.severity}) on {shift_cols}")
    print(f"Detector:   {detector.name}\nAdaptation: {adapt.name}")
    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
    summaries = []
    for s in strategies:
        print(f"Running {s} ...")
        if s == "adaptive" and hasattr(adapt, "seed"):
            seed_X, seed_y = replay_seed_rows(X, y, cfg)
            # The M3 adapter ignores these rows and loads data/replay/development_seed.json.
            # Only the fallback stand-in updater uses them.
            adapt.seed(seed_X, seed_y)
        summaries.append(run_strategy(s, windows, base_model, cfg, detector, adapt, retrain,
                                      Path(cfg.out_dir) / s))
    table = write_comparison(summaries, cfg.out_dir)
    if cfg.publish in strategies:
        publish(cfg.out_dir, cfg.publish)
    print("\n" + table)
    return summaries


# --------------------------------------------------------------------- CLI
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="use synthetic data and a small model trained here")
    ap.add_argument("--strategy", default="all", choices=["static", "periodic", "adaptive", "all"])
    d = Config()
    for f in ("data", "model", "feature_columns", "label_col", "detector", "adaptation", "out_dir",
              "log_predictions", "publish", "drift_kind", "stream", "split_indices", "split_variant", "models_dir"):
        ap.add_argument("--" + f.replace("_", "-"), default=getattr(d, f))
    for f in ("phishing_label", "window_size", "n_windows", "drift_start", "seed",
              "retrain_every", "retrain_lookback", "min_labels"):
        ap.add_argument("--" + f.replace("_", "-"), type=int, default=getattr(d, f))
    for f in ("severity", "label_budget"):
        ap.add_argument("--" + f.replace("_", "-"), type=float, default=getattr(d, f))
    ap.add_argument("--periodic-seed", action="store_true", dest="periodic_seed",
                    help="also train the periodic strategy on the replay seed rows")
    ap.add_argument("--allow-leaky-stream", action="store_true", dest="allow_leaky_stream",
                    help="do NOT restrict the stream to held-out rows (not for the presentation)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = Config(**{k: v for k, v in vars(args).items() if k in Config.__dataclass_fields__})
    cfg = resolve_config(cfg)
    strategies = ["static", "periodic", "adaptive"] if args.strategy == "all" else [args.strategy]
    if args.demo and cfg.models_dir:
        raise SystemExit("--models-dir cannot be used with --demo.")
    if args.demo:
        import xgboost as xgb
        from experiments.demo_data import FEATURES, make_demo
        df = make_demo(seed=cfg.seed)
        cfg.phishing_label = 1
        if cfg.out_dir == Config().out_dir:
            cfg.out_dir = "evaluation/results_demo"
        train, stream = df.iloc[:10000], df.iloc[10000:]
        base = xgb.XGBClassifier(n_estimators=60, max_depth=4, learning_rate=0.2, random_state=cfg.seed)
        base.fit(train[FEATURES], train["label"])
        X, y = stream[FEATURES], stream["label"]
        print("DEMO MODE: synthetic data, not real results.")
    else:
        X, y = load_dataset(cfg)
        base = ad.load_model(cfg.model)
        if cfg.allow_leaky_stream:
            print("WARNING: --allow-leaky-stream: the stream may include rows the model trained on. "
                  "Results are NOT valid evidence.")
        else:
            X, y = select_heldout(X, y, cfg)
            print(f"Stream drawn from held-out rows only ({cfg.split_variant}_split == test): "
                  f"{len(X)} rows.")
    run_all(cfg, X, y, base, strategies)
    print(f"\nLogs written to {cfg.out_dir}/ (published: {cfg.publish})")


if __name__ == "__main__":
    main()
