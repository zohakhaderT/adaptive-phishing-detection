
from collections.abc import Iterator
from typing import Any

import pandas as pd


def generate_stream(
    data: pd.DataFrame,
    window_size: int = 500,
) -> Iterator[dict[str, Any]]:
    """Divide a dataset into sequential windows."""
    if window_size <= 0:
        raise ValueError("window_size must be greater than zero")

    for start in range(0, len(data), window_size):
        window = data.iloc[start:start + window_size].copy()

        yield {
            "window_id": (start // window_size) + 1,
            "start_index": start,
            "end_index": start + len(window) - 1,
            "data": window,
        }
