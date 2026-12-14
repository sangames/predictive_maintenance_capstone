"""Create leakage-safe train/test workflow artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from validate_data import EXPECTED_COLUMNS, TARGET_COLUMN, validate_dataframe


FEATURE_COLUMNS = [column for column in EXPECTED_COLUMNS if column != TARGET_COLUMN]


def prepare(data_path: Path, output_dir: Path, test_size: float, random_state: int) -> dict[str, object]:
    data = pd.read_csv(data_path)
    validate_dataframe(data)

    # Keep the six sensor features and recorded binary condition target.
    clean = data[FEATURE_COLUMNS + [TARGET_COLUMN]].drop_duplicates().dropna().copy()
    finite_mask = np.isfinite(clean[FEATURE_COLUMNS]).all(axis=1)
    clean = clean.loc[finite_mask].reset_index(drop=True)

    train, test = train_test_split(
        clean,
        test_size=test_size,
        random_state=random_state,
        stratify=clean[TARGET_COLUMN],
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)

    summary = {
        "rows_before": int(len(data)),
        "rows_after": int(len(clean)),
        "rows_removed": int(len(data) - len(clean)),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_fault_pct": round(float((train[TARGET_COLUMN] == 0).mean() * 100), 2),
        "test_fault_pct": round(float((test[TARGET_COLUMN] == 0).mean() * 100), 2),
        "random_state": random_state,
        "test_size": test_size,
    }
    (output_dir / "split_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/engine_data.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("workflow_artifacts"))
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    prepare(args.data, args.output_dir, args.test_size, args.random_state)


if __name__ == "__main__":
    main()
