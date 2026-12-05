"""Adapters between the pipeline and the other members' modules (Member 5).

Everything specific to M1 / M2 / M3 lives in this one file. If a teammate renames a
function or changes a return format, the fix is here, not in main_pipeline.py.

Each loader prefers the teammate's real module and falls back to a clearly labelled
stand-in, so the pipeline can run end to end before every branch is merged.
"""
from __future__ import annotations

import importlib
import time
from pathlib import Path

import numpy as np
import pandas as pd


# ----------------------------------------------------------------- M1: model
def load_feature_columns(path):
    p = Path(path)
    if not p.exists():
        return None
    import joblib
    return list(joblib.load(p))


def load_model(path):
    """Load M1's model: .joblib (pickle) or .json/.ubj (portable xgboost format)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Model file not found: {p}")
    if p.suffix in (".json", ".ubj"):
        import xgboost as xgb
        model = xgb.XGBClassifier()
        model.load_model(str(p))
        return model
    import joblib
    try:
        return joblib.load(p)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"Could not load {p}. On Windows, run `pip install -r requirements.txt`, "
            "or ask Member 1 for a .json copy of the model."
        ) from exc


def phishing_proba(model, X, phishing_label=1):
    """Probability that each row is phishing, whatever the class order is."""
    proba = np.asarray(model.predict_proba(X))
    classes = list(getattr(model, "classes_", [0, 1]))
    if phishing_label not in classes:
        raise ValueError(f"phishing_label={phishing_label} not in model classes {classes}")
    return proba[:, classes.index(phishing_label)]


# ------------------------------------------------------------ M2: drift detector
def psi_detector(reference, window, window_id, psi_threshold=0.20,
                 score_threshold=0.25, bins=10, eps=1e-6):
    """Stand-in PSI detector with the same defaults as M2's. Used only if M2's
    module cannot be imported."""
    shifted = []
    for col in reference.columns:
        ref = reference[col].to_numpy(float)
        cur = window[col].to_numpy(float)
        inner = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1))[1:-1])
        if len(inner) == 0:
            continue
        r = np.bincount(np.digitize(ref, inner, right=True), minlength=len(inner) + 1) / len(ref)
        c = np.bincount(np.digitize(cur, inner, right=True), minlength=len(inner) + 1) / len(cur)
        r, c = np.clip(r, eps, None), np.clip(c, eps, None)
        if float(np.sum((c - r) * np.log(c / r))) > psi_threshold:
            shifted.append(col)
    score = len(shifted) / max(len(reference.columns), 1)
    return {"drift_detected": score >= score_threshold, "drift_score": score,
            "window_id": window_id, "shifted_features": shifted}


def normalise_drift(res, window_id):
    """M2 returns drift_detected / drift_score; the logs use drift / score."""
    return {
        "drift": bool(res.get("drift_detected", res.get("drift", False))),
        "score": float(res.get("drift_score", res.get("score", 0.0))),
        "window_id": res.get("window_id", window_id),
        "shifted_features": list(res.get("shifted_features") or []),
    }


def _import_callable(spec):
    module, _, func = spec.partition(":")
    return getattr(importlib.import_module(module), func)


def load_detector(spec="auto"):
    """Returns fn(reference_df, window_df, window_id) -> normalised dict."""
    if spec in ("auto", "m2"):
        try:
            from drift.drift_detector import detect_drift

            def fn(ref, win, wid):
                return normalise_drift(detect_drift(ref, win, wid), wid)
            fn.name = "M2 detect_drift (PSI)"
            return fn
        except Exception:  # noqa: BLE001
            if spec == "m2":
                raise
    elif spec not in ("stand-in",):
        target = _import_callable(spec)

        def fn(ref, win, wid):
            return normalise_drift(target(ref, win, wid), wid)
        fn.name = f"custom detector {spec}"
        return fn

    def fallback(ref, win, wid):
        return normalise_drift(psi_detector(ref, win, wid), wid)
    fallback.name = "pipeline stand-in PSI detector (NOT Member 2's module)"
    return fallback


# ----------------------------------------------------------- M3: adaptation
def normalise_adaptation(res, current_model):
    model = res.get("model")
    return {
        "updated": bool(res.get("updated", False)),
        "model": current_model if model is None else model,
        "model_version": res.get("model_version"),
        "samples_used": int(res.get("samples_used", 0)),
        "adaptation_seconds": float(res.get("adaptation_seconds", 0.0)),
        "status": res.get("status", ""),
        "reason": res.get("reason", ""),
    }


class StandInUpdater:
    """Simple verified-label update with a replay buffer, used until Member 3's
    module is wired in. It only trains on samples whose labels are verified."""
    name = "pipeline stand-in updater (NOT Member 3's module)"

    def __init__(self, replay_capacity=2000, extra_trees=50, seed=0):
        self.capacity, self.extra_trees = replay_capacity, extra_trees
        self.rng = np.random.default_rng(seed)
        self.buf_X = None
        self.buf_y = None

    def seed(self, X, y, n=500):
        """Fill the replay buffer with labelled pre-drift samples (the model's own
        training-era data), so the first update sees both classes."""
        pick = self.rng.choice(len(X), min(n, len(X)), replace=False)
        self.buf_X, self.buf_y = X.iloc[pick], y.iloc[pick].astype(int)

    def __call__(self, drift_event, window_data, pipeline, predict_proba=None):
        t0 = time.perf_counter()
        X, labels = window_data["features"], window_data["labels"]
        keep = labels.notna().to_numpy()
        no_update = {"updated": False, "model": pipeline, "samples_used": 0,
                     "adaptation_seconds": time.perf_counter() - t0}
        if keep.sum() == 0:
            return no_update
        Xn, yn = X[keep], labels[keep].astype(int)
        if self.buf_X is not None:
            Xtr, ytr = pd.concat([Xn, self.buf_X]), pd.concat([yn, self.buf_y])
        else:
            Xtr, ytr = Xn, yn
        if ytr.nunique() < 2:
            return no_update
        import xgboost as xgb
        params = pipeline.get_params()
        params["n_estimators"] = self.extra_trees
        new_model = xgb.XGBClassifier(**params)
        new_model.fit(Xtr, ytr, xgb_model=pipeline.get_booster())
        self.buf_X, self.buf_y = Xtr, ytr
        if len(self.buf_X) > self.capacity:
            pick = self.rng.choice(len(self.buf_X), self.capacity, replace=False)
            self.buf_X, self.buf_y = self.buf_X.iloc[pick], self.buf_y.iloc[pick]
        return {"updated": True, "model": new_model, "samples_used": int(len(Xn)),
                "adaptation_seconds": time.perf_counter() - t0}


def load_adaptation(spec="auto"):
    """Returns fn(drift_event, window_data, model) -> normalised dict.

    spec "auto"/"stand-in": the stand-in above. "pkg.module:function": Member 3's
    entry point, called as function(drift_event, window_data, pipeline=model,
    predict_proba=model.predict_proba)."""
    if spec in ("auto", "stand-in", "m3"):
        updater = importlib.import_module("integration.m3_adapter").M3Updater() if spec == "m3" else StandInUpdater()

        def fn(event, data, model):
            return normalise_adaptation(updater(event, data, model, model.predict_proba), model)
        fn.name = updater.name
        fn.seed = updater.seed
        return fn
    target = _import_callable(spec)

    def fn(event, data, model):
        return normalise_adaptation(
            target(event, data, pipeline=model, predict_proba=model.predict_proba), model)
    fn.name = f"custom adaptation {spec}"
    return fn
