"""Checks for the data steps and for the model files the app loads."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prepare_data import FEATURE_COLUMNS, prepare  # noqa: E402
from validate_data import TARGET_COLUMN, validate_dataframe  # noqa: E402


@pytest.fixture
def engines():
    rng = np.random.default_rng(0)
    data = pd.DataFrame(rng.normal(50, 5, size=(200, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    return data.assign(**{TARGET_COLUMN: [0, 1, 1, 1] * 50})


def test_registered_dataset_is_valid():
    summary = validate_dataframe(pd.read_csv(ROOT / "data" / "engine_data.csv"))
    assert summary["rows"] > 0
    assert set(summary["target_counts"]) == {"0", "1"}


def test_missing_sensor_is_refused(engines):
    with pytest.raises(ValueError, match="Coolant temp"):
        validate_dataframe(engines.drop(columns="Coolant temp"))


def test_unknown_label_is_refused(engines):
    with pytest.raises(ValueError, match="only 0 and 1"):
        validate_dataframe(engines.assign(**{TARGET_COLUMN: 2}))


def test_split_has_no_shared_rows_and_keeps_the_fault_share(engines, tmp_path):
    source = tmp_path / "engines.csv"
    dirty = pd.concat([engines, engines.head(3)])
    dirty.to_csv(source, index=False)
    summary = prepare(source, tmp_path / "out", 0.20, 42)
    assert summary["rows_removed"] == 3
    train, test = (pd.read_csv(tmp_path / "out" / f"{part}.csv") for part in ("train", "test"))
    assert train.merge(test, on=FEATURE_COLUMNS).empty
    assert (train[TARGET_COLUMN] == 0).mean() == (test[TARGET_COLUMN] == 0).mean() == 0.25


def test_saved_threshold_matches_the_reported_one():
    threshold = json.loads((ROOT / "models" / "decision_threshold.json").read_text())
    metrics = json.loads((ROOT / "models" / "metrics.json").read_text())
    assert threshold == {"fault_label": 0, "threshold": metrics["threshold"]}


def test_app_scores_one_engine():
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    app = app_test.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[0].label == "Estimated fault probability"
