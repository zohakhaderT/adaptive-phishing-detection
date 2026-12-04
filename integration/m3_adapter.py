"""Wrapper: runs Member 3's AdaptationPipeline inside the M5 pipeline.
Same call style as StandInUpdater, used via adapters.load_adaptation("m3")."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from adaptation.adaptation_pipeline import AdaptationPipeline
from adaptation.config import AdaptationConfig
from adaptation.model_updater import ModelUpdater
from integration.adapters import phishing_proba

# None = M3's own default (0.15: only uncertain samples are used).
# 0.5 = no uncertainty filtering (every verified sample is used).
UNCERTAINTY_THRESHOLD = 0.5
WORK_DIR = Path("evaluation") / "m3_runtime"


class M3Updater:
    name = "Member 3 AdaptationPipeline (via M5 wrapper)"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.seed_X = None
        self.seed_y = None
        self.pipe = None

    def seed(self, X, y, n=500):
        pick = self.rng.choice(len(X), min(n, len(X)), replace=False)
        self.seed_X, self.seed_y = X.iloc[pick], y.iloc[pick].astype(int)

    @staticmethod
    def _records(X, y, tag, conf=None):
        rows = X.to_numpy(float)
        out = []
        for i in range(len(rows)):
            rec = {"url": f"http://{tag}.local/{i}",
                   "features": [float(v) for v in rows[i]],
                   "label": int(y.iloc[i]), "verified": True}
            if conf is not None:
                rec["confidence"] = float(conf[i])
            out.append(rec)
        return out

    def _start(self, model):
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        cfg = AdaptationConfig(model_storage_dir=str(WORK_DIR / "models"),
                               replay_buffer_path=str(WORK_DIR / "replay_buffer.json"))
        if UNCERTAINTY_THRESHOLD is not None:
            cfg.uncertainty_threshold = UNCERTAINTY_THRESHOLD
        Path(cfg.replay_buffer_path).unlink(missing_ok=True)
        updater = ModelUpdater(base_estimator=model, model_storage_dir=cfg.model_storage_dir)
        self.pipe = AdaptationPipeline(config=cfg, model_updater=updater)
        if self.seed_X is not None:
            self.pipe.replay_buffer.add_samples(self._records(self.seed_X, self.seed_y, "seed"))

    def __call__(self, drift_event, window_data, pipeline, predict_proba=None):
        t0 = time.perf_counter()
        X, labels = window_data["features"], window_data["labels"]
        keep = labels.notna().to_numpy()
        no_update = {"updated": False, "model": pipeline, "samples_used": 0,
                     "adaptation_seconds": time.perf_counter() - t0}
        if keep.sum() == 0:
            return no_update
        if self.pipe is None:
            self._start(pipeline)
        Xn, yn = X[keep], labels[keep].astype(int)
        wid = drift_event.get("window_id") if isinstance(drift_event, dict) else None
        conf = phishing_proba(pipeline, Xn, 1)
        samples = self._records(Xn, yn, f"w{wid}", conf)
        report = self.pipe.run(samples, drift_detected=True, window_id=str(wid))
        print(f"  [M3] window {wid}: {report['status']} | selected {report['selected_count']}, "
              f"verified {report['verified_count']}, trained on {report['training_sample_count']} | "
              f"{report['reason']}")
        updated = bool(report.get("updated"))
        return {"updated": updated,
                "model": self.pipe.model_updater.model if updated else pipeline,
                "model_version": report.get("model_version"),
                "samples_used": int(report.get("verified_count", 0)),
                "adaptation_seconds": time.perf_counter() - t0,
                "status": report["status"],
                "reason": report["reason"],}
