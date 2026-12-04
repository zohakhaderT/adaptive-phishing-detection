import argparse
import json
from pathlib import Path

import pandas as pd

from .metrics import evaluate_pseudo_label_quality


def main():
    parser = argparse.ArgumentParser(
        description="Offline pseudo-label audit using oracle labels; never feeds training."
    )
    parser.add_argument("--input", required=True, type=Path)
    args = parser.parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    frame = pd.read_csv(args.input)
    required = ["pseudo_label", "oracle_label"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Audit CSV is missing required columns: {missing}")
    report = evaluate_pseudo_label_quality(
        pseudo_labels=frame["pseudo_label"].tolist(),
        oracle_labels=frame["oracle_label"].tolist(),
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
