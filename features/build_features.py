"""Build reproducible URL feature dataset from raw PhiUSIIL CSV."""

from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from features.feature_extractor import FEATURE_COLUMNS, extract_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_CANDIDATES = [
    PROJECT_ROOT / "data" / "raw" / "PhiUSIIL_Phishing_URL_Dataset.csv",
    PROJECT_ROOT / "data" / "raw" / "urls.csv",
]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "features.csv"


def _resolve_input_path(input_path: str | Path | None) -> Path:
    if input_path is not None:
        path = Path(input_path)
        if not path.exists():
            raise FileNotFoundError(f"Raw dataset not found: {path}")
        return path

    for candidate in DEFAULT_RAW_CANDIDATES:
        if candidate.exists():
            return candidate

    searched = ", ".join(str(p) for p in DEFAULT_RAW_CANDIDATES)
    raise FileNotFoundError(
        f"No raw dataset found. Checked: {searched}. "
        "Pass --input <path-to-raw-csv>."
    )


def build_features(
    input_path: str | Path | None = None,
    output_path: str | Path = DEFAULT_OUTPUT,
    include_url: bool = True,
) -> Path:
    """Extract 16 URL features + label (+ url if available) to features.csv."""
    raw_path = _resolve_input_path(input_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_path)

    url_col = "URL" if "URL" in df.columns else ("url" if "url" in df.columns else None)
    if url_col is None:
        raise ValueError("Raw dataset must contain a 'URL' or 'url' column.")
    if "label" not in df.columns:
        raise ValueError("Raw dataset must contain a 'label' column.")

    df = df[[url_col, "label"]].copy()
    df = df.dropna(subset=[url_col, "label"])
    df[url_col] = df[url_col].astype(str).str.strip()
    df = df[df[url_col] != ""]
    df["label"] = df["label"].astype(int)

    valid_labels = set(df["label"].unique())
    if not valid_labels.issubset({0, 1}):
        raise ValueError(f"Unexpected label values: {sorted(valid_labels)}. Expected 0 and 1.")

    records = [extract_features(u) for u in df[url_col]]
    feat_df = pd.DataFrame(records, columns=FEATURE_COLUMNS)
    feat_df["label"] = df["label"].to_numpy()
    if include_url:
        feat_df["url"] = df[url_col].to_numpy()

    feat_df.to_csv(out_path, index=False)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build data/processed/features.csv from raw PhiUSIIL CSV.")
    parser.add_argument("--input", type=str, default=None, help="Path to raw PhiUSIIL CSV.")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT), help="Output features.csv path.")
    parser.add_argument("--no-url", action="store_true", help="Omit the 'url' column from output.")
    args = parser.parse_args()

    out_path = build_features(
        input_path=args.input,
        output_path=args.output,
        include_url=not args.no_url,
    )
    print(f"Saved features to {out_path}")


if __name__ == "__main__":
    main()
