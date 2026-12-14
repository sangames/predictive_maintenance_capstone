"""Validate the engine dataset used by the predictive-maintenance pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


EXPECTED_COLUMNS = [
    "Engine rpm",
    "Lub oil pressure",
    "Fuel pressure",
    "Coolant pressure",
    "lub oil temp",
    "Coolant temp",
    "Engine Condition",
]
TARGET_COLUMN = "Engine Condition"


def validate_dataframe(data: pd.DataFrame) -> dict[str, object]:
    """Validate schema and return a compact, reproducible summary."""
    missing = sorted(set(EXPECTED_COLUMNS) - set(data.columns))
    unexpected = sorted(set(data.columns) - set(EXPECTED_COLUMNS))
    if missing or unexpected:
        raise ValueError(f"Schema mismatch. Missing={missing}; unexpected={unexpected}")

    if data[TARGET_COLUMN].isna().any():
        raise ValueError("Engine Condition contains missing values")
    labels = set(data[TARGET_COLUMN].unique())
    if not labels.issubset({0, 1}):
        raise ValueError(f"Engine Condition must contain only 0 and 1, found {sorted(labels)}")

    return {
        "rows": int(len(data)),
        "columns": int(len(data.columns)),
        "missing_values": int(data.isna().sum().sum()),
        "duplicate_rows": int(data.duplicated().sum()),
        "target_counts": {str(k): int(v) for k, v in data[TARGET_COLUMN].value_counts().sort_index().items()},
        "target_definition": "0=fault/unhealthy; 1=healthy/no failure",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/engine_data.csv"))
    args = parser.parse_args()

    data = pd.read_csv(args.data)
    summary = validate_dataframe(data)
    print(f"Validated: {args.data}")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
