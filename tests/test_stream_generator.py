
import pandas as pd
import pytest

from drift.stream_generator import generate_stream


def test_stream_splits_data_into_windows():
    data = pd.DataFrame({"url_length": range(1200)})

    windows = list(generate_stream(data, window_size=500))

    assert [len(w["data"]) for w in windows] == [500, 500, 200]
    assert [w["window_id"] for w in windows] == [1, 2, 3]


def test_stream_preserves_all_rows():
    data = pd.DataFrame({"url_length": range(1200)})

    windows = list(generate_stream(data, window_size=500))
    combined = pd.concat([w["data"] for w in windows])

    assert len(combined) == len(data)
    assert combined["url_length"].tolist() == data["url_length"].tolist()


def test_invalid_window_size():
    data = pd.DataFrame({"url_length": [10, 20]})

    with pytest.raises(ValueError):
        list(generate_stream(data, window_size=0))


def test_empty_data():
    data = pd.DataFrame({"url_length": []})

    assert list(generate_stream(data, window_size=500)) == []
