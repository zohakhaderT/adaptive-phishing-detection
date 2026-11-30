"""Metrics for the three-strategy comparison (Member 5). Positive class = phishing."""
from __future__ import annotations

import numpy as np


def _safe(num, den):
    return float(num) / den if den else 0.0


def confusion(y_true, y_pred):
    t, p = np.asarray(y_true, bool), np.asarray(y_pred, bool)
    return {"tp": int((t & p).sum()), "fp": int((~t & p).sum()),
            "fn": int((t & ~p).sum()), "tn": int((~t & ~p).sum())}


def from_confusion(c):
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    precision, recall = _safe(tp, tp + fp), _safe(tp, tp + fn)
    f1 = _safe(2 * precision * recall, precision + recall)
    l_prec, l_rec = _safe(tn, tn + fn), _safe(tn, tn + fp)
    l_f1 = _safe(2 * l_prec * l_rec, l_prec + l_rec)
    return {"accuracy": _safe(tp + tn, tp + fp + fn + tn), "precision": precision,
            "recall": recall, "f1": f1, "macro_f1": (f1 + l_f1) / 2,
            "n": tp + fp + fn + tn}


def window_metrics(y_true, y_pred):
    c = confusion(y_true, y_pred)
    return {**c, **from_confusion(c)}


def overall(rows):
    total = {k: sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "tn")}
    return from_confusion(total)


def detection_delay(onset, detected_windows):
    """Windows between the drift onset and the first detection at or after it."""
    hits = [w for w in detected_windows if w >= onset]
    return (min(hits) - onset) if hits else None


def false_alarms(onset, detected_windows):
    return sum(1 for w in detected_windows if w < onset)


def recovery(f1_by_window, onset, last_k=3):
    """F1 at the end (mean of the last k windows) minus the worst F1 since the onset."""
    after = [f for w, f in sorted(f1_by_window.items()) if w >= onset]
    if len(after) < 2:
        return None
    return float(np.mean(after[-last_k:]) - min(after))
