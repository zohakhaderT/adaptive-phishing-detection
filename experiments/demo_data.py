"""Synthetic 16-feature URL data so the pipeline can run without M1's dataset.
Used by `python main_pipeline.py --demo` and by the tests. Not real results."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["url_length", "hostname_length", "path_length", "query_length", "num_digits",
            "num_dots", "num_hyphens", "num_underscores", "num_at_symbols",
            "num_percent_symbols", "num_slashes", "num_query_parameters", "num_subdomains",
            "has_ip_address", "uses_https", "has_suspicious_keyword"]


def make_demo(n=24000, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)  # 1 = phishing
    ph = y == 1

    def pick(a, b):
        return np.where(ph, a, b)
    df = pd.DataFrame({
        "url_length": np.clip(rng.normal(pick(75, 35), 12), 10, None).round(),
        "hostname_length": np.clip(rng.normal(pick(28, 16), 5), 4, None).round(),
        "path_length": np.clip(rng.normal(pick(30, 8), 8), 0, None).round(),
        "query_length": np.clip(rng.normal(pick(12, 3), 5), 0, None).round(),
        "num_digits": np.clip(rng.normal(pick(8, 1.5), 3), 0, None).round(),
        "num_dots": np.clip(rng.normal(pick(3.5, 2), 1), 1, None).round(),
        "num_hyphens": np.clip(rng.normal(pick(2.5, 0.4), 1), 0, None).round(),
        "num_underscores": rng.poisson(pick(0.6, 0.2)),
        "num_at_symbols": rng.binomial(1, pick(0.15, 0.01)),
        "num_percent_symbols": rng.poisson(pick(0.5, 0.1)),
        "num_slashes": np.clip(rng.normal(pick(5, 3), 1), 2, None).round(),
        "num_query_parameters": rng.poisson(pick(1.5, 0.3)),
        "num_subdomains": np.clip(rng.normal(pick(2.8, 1), 0.8), 0, None).round(),
        "has_ip_address": rng.binomial(1, pick(0.25, 0.005)),
        "uses_https": rng.binomial(1, pick(0.4, 0.9)),
        "has_suspicious_keyword": rng.binomial(1, pick(0.6, 0.05)),
    }).astype(float)
    df["label"] = y
    return df
