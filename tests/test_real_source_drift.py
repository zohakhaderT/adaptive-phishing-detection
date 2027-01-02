"""Unit tests for experiments/real_source_drift.py (real-source cross-domain drift)."""

from __future__ import annotations

import json
import numpy as np
import pandas as pd

from drift.schema import FEATURE_COLUMNS
from experiments import real_source_drift as rsd


def _make_phiusiil_fixture(tmp_path, n_train: int = 300, n_test: int = 300, seed: int = 0):
    rng = np.random.default_rng(seed)
    n_total = n_train + n_test
    binary = {"has_ip_address", "uses_https", "has_suspicious_keyword"}
    data = {}
    for col in FEATURE_COLUMNS:
        if col in binary:
            data[col] = rng.integers(0, 2, n_total)
        elif col in ("url_length", "hostname_length", "path_length"):
            data[col] = rng.integers(10, 40, n_total)
        else:
            data[col] = rng.integers(0, 5, n_total)
    # Raw PhiUSIIL convention: 0 = phishing, 1 = legitimate (~40% phishing)
    data["label"] = rng.choice([0, 1], size=n_total, p=[0.4, 0.6])
    data["url"] = [f"https://www.phiusiil-{i}.example.org" for i in range(n_total)]

    features_path = tmp_path / "features.csv"
    pd.DataFrame(data).to_csv(features_path, index=False)

    splits_path = tmp_path / "split_indices.csv"
    pd.DataFrame({
        "row_index": np.arange(n_total),
        "baseline_split": ["train"] * n_train + ["test"] * n_test,
        "grouped_split": ["train"] * n_train + ["test"] * n_test,
    }).to_csv(splits_path, index=False)

    return features_path, splits_path


def _make_external_fixture(tmp_path, n_rows: int = 300, overlap_url: str | None = None):
    # Project convention: 0 = legitimate, 1 = phishing
    urls = []
    labels = []
    for i in range(n_rows):
        if i == 0 and overlap_url is not None:
            urls.append(overlap_url)
            labels.append(0)
        elif i % 5 == 0:
            urls.append(f"http://login-verify-{i}.sub.bad-domain.example.net/auth/step{i}?id={i}&k=1")
            labels.append(1)
        else:
            urls.append(f"http://repo-{i}.external-archive.example.org/records/item/{i}/details?v={i}")
            labels.append(0)
    ext_path = tmp_path / "test_urls.csv"
    pd.DataFrame({"url": urls, "label": labels}).to_csv(ext_path, index=False)
    return ext_path


def test_normalize_url_format():
    assert rsd.normalize_url_format("https://www.example.com/") == "example.com"
    assert rsd.normalize_url_format("http://WWW.Example.org/path/sub///") == "Example.org/path/sub"
    assert rsd.normalize_url_format("https://sub.domain.org/a") == "sub.domain.org/a"


def test_real_source_drift_end_to_end_raw_and_format_normalised(tmp_path):
    features_path, splits_path = _make_phiusiil_fixture(tmp_path, n_train=300, n_test=300, seed=1)
    ext_path = _make_external_fixture(tmp_path, n_rows=300, overlap_url="https://www.phiusiil-0.example.org")
    out_dir = tmp_path / "out"

    report = rsd.run_real_source_drift(
        phiusiil_path=features_path,
        split_indices_path=splits_path,
        external_path=ext_path,
        output_dir=out_dir,
        seeds=(0, 1),
        n_windows=2,
        config={"stream": {"window_size": 50}},
    )

    assert report["status"] == "completed"
    assert report["datasets"]["external_overlap_removed"] == 1
    assert report["datasets"]["external_rows"] == 299

    summaries = {(s["url_format"], s["mix_mode"], s["source"]): s for s in report["summaries"]}
    assert len(summaries) == 8
    for url_format in ("raw", "format_normalised"):
        for mix_mode in ("natural", "matched"):
            for src in ("phiusiil_control", "external_url_phish"):
                assert (url_format, mix_mode, src) in summaries
                assert "shifted_feature_counts" in summaries[(url_format, mix_mode, src)]

    assert summaries[("raw", "natural", "external_url_phish")]["alert_rate_mean"] == 1.0
    assert summaries[("raw", "matched", "external_url_phish")]["alert_rate_mean"] == 1.0

    # Matched mode should match reference phishing fraction (within 1/window_size rounding).
    ref_rate = report["datasets"]["reference_phishing_fraction"]
    for url_format in ("raw", "format_normalised"):
        for src in ("phiusiil_control", "external_url_phish"):
            assert abs(summaries[(url_format, "matched", src)]["mean_phishing_fraction"] - ref_rate) <= 0.02

    csv_df = pd.read_csv(out_dir / "real_source_drift_windows.csv")
    assert len(csv_df) == 32  # 2 url_formats * 2 mix_modes * 2 sources * 2 seeds * 2 windows
    assert {"url_format", "mix_mode", "source", "seed", "window_id", "drift_detected", "drift_score", "shifted_features"} <= set(csv_df.columns)
    assert (out_dir / "real_source_drift_summary.json").is_file()


def test_real_source_drift_never_prints_urls(tmp_path, capsys):
    features_path, splits_path = _make_phiusiil_fixture(tmp_path, n_train=200, n_test=200, seed=2)
    secret_url = "http://secret-never-print-this-url.example.test/login?token=xyz"
    ext_path = _make_external_fixture(tmp_path, n_rows=200, overlap_url=None)
    df = pd.read_csv(ext_path)
    df.loc[1, "url"] = secret_url
    df.to_csv(ext_path, index=False)

    out_dir = tmp_path / "out_cli"
    report = rsd.run_real_source_drift(
        phiusiil_path=features_path,
        split_indices_path=splits_path,
        external_path=ext_path,
        output_dir=out_dir,
        seeds=(0,),
        n_windows=1,
        config={"stream": {"window_size": 50}},
    )
    captured = capsys.readouterr()
    assert "secret-never-print-this-url" not in captured.out
    assert "secret-never-print-this-url" not in captured.err
    assert "secret-never-print-this-url" not in json.dumps(report)
