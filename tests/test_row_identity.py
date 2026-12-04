import numpy as np
import pandas as pd
import pytest
from drift.schema import FEATURE_COLUMNS
from drift.stream_generator import generate_stream

@pytest.mark.parametrize("kind", ["none", "sudden", "gradual", "recurring"])
@pytest.mark.parametrize("shuffle", [False, True])
def test_every_source_row_keeps_its_index(kind, shuffle):
    values = np.random.default_rng(0).integers(0, 50, (2000, len(FEATURE_COLUMNS)))
    df = pd.DataFrame(values, columns=FEATURE_COLUMNS, index=np.arange(10000, 12000))
    windows = generate_stream(df, window_size=300, drift_type=kind,
                              drift_start_window=2, shuffle_within_window=shuffle)
    seen = [i for w in windows for i in w["data"].index]
    assert sorted(seen) == list(df.index)