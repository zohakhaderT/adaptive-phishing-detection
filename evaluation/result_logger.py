"""Writes the log files that the backend and dashboard read (Member 5).

Formats match backend/services.py:
  drift_events.csv       window_id,drift,score,timestamp,f1,affected_features ("|" separated)
  adaptation_events.csv  window_id,updated,samples_used,model_version,adaptation_seconds
  model_versions.csv     model_version,trained_at,f1
  predictions.csv        window_id,row_id,true_label,predicted_label,confidence,model_version
  metrics.json           accuracy, phishingRecall, macroF1 (+ extras)
  distributions.json     [{"feature":..., "points":[{"bin","reference","current"}]}]
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ResultLogger:
    def __init__(self, out_dir):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._pred = open(self.dir / "predictions.csv", "w", newline="", encoding="utf-8")
        self._pred_w = csv.writer(self._pred)
        self._pred_w.writerow(["window_id", "row_id", "true_label", "predicted_label",
                               "confidence", "model_version"])
        self.drift_rows, self.adapt_rows, self.versions = [], [], {}

    def predictions(self, window_id, row_ids, y_true, y_pred, confidence, version):
        for r, t, p, c in zip(row_ids, y_true, y_pred, confidence):
            self._pred_w.writerow([window_id, r, int(t), int(p), round(float(c), 6), version])

    def drift(self, window_id, drift, score, f1, shifted):
        self.drift_rows.append([window_id, str(bool(drift)).lower(), round(float(score), 4),
                                _now(), round(float(f1), 4), "|".join(shifted)])

    def adaptation(self, window_id, updated, samples_used, version, seconds, status="", reason=""):
        self.adapt_rows.append([window_id, str(bool(updated)).lower(), samples_used,
                                version, round(float(seconds), 4), status, reason])

    def model_version(self, version, f1=None):
        self.versions.setdefault(version, {"trained_at": _now(), "f1": f1})
        if self.versions[version]["f1"] is None and f1 is not None:
            self.versions[version]["f1"] = f1

    def distributions(self, reference, current, features, bins=5):
        out = []
        for col in features:
            if col not in reference.columns:
                continue
            ref, cur = reference[col].to_numpy(float), current[col].to_numpy(float)
            edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
            if len(edges) < 3:
                edges = np.linspace(ref.min(), ref.max() + 1e-9, bins + 1)
            inner = edges[1:-1]
            r = np.bincount(np.digitize(ref, inner), minlength=len(inner) + 1) / len(ref)
            c = np.bincount(np.digitize(cur, inner), minlength=len(inner) + 1) / len(cur)
            labels = [f"{edges[i]:.3g}-{edges[i + 1]:.3g}" for i in range(len(r))]
            out.append({"feature": col, "points": [
                {"bin": labels[i], "reference": round(float(r[i]) * 100, 1),
                 "current": round(float(c[i]) * 100, 1)} for i in range(len(r))]})
        (self.dir / "distributions.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    def close(self, metrics):
        self._pred.close()

        def write(name, header, rows):
            with open(self.dir / name, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(header)
                w.writerows(rows)
        write("drift_events.csv", ["window_id", "drift", "score", "timestamp", "f1",
                                   "affected_features"], self.drift_rows)
        write("adaptation_events.csv", ["window_id", "updated", "samples_used",
                                        "model_version", "adaptation_seconds", "status", "reason"], self.adapt_rows)
        write("model_versions.csv", ["model_version", "trained_at", "f1"],
              [[v, d["trained_at"], "" if d["f1"] is None else round(d["f1"], 4)]
               for v, d in self.versions.items()])
        (self.dir / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
