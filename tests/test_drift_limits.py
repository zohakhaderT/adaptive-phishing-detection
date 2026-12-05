import numpy as np
import pandas as pd

from drift.drift_detector import detect_drift
from drift.schema import FEATURE_COLUMNS


def _frame(rows, seed=0):
    values = np.random.default_rng(seed).integers(0, 50, (rows, len(FEATURE_COLUMNS)))
    return pd.DataFrame(values, columns=FEATURE_COLUMNS)


def test_small_window_is_marked_unreliable():
    assert detect_drift(_frame(500), _frame(50, 1), 1)["low_sample"] is True


def test_full_window_is_not_marked():
    assert detect_drift(_frame(500), _frame(500, 1), 1)["low_sample"] is False
