"""Smoke tests run by CI after training, before the model is committed."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config  # noqa: E402
from register_data import validate  # noqa: E402


def test_raw_data_matches_schema():
    df = pd.read_csv(config.RAW_DATA)
    assert validate(df) == []


def test_validation_catches_missing_column():
    df = pd.read_csv(config.RAW_DATA, nrows=50).drop(columns=["Coolant temp"])
    assert any("Missing columns" in e for e in validate(df))


@pytest.mark.skipif(not config.MODEL_FILE.exists(), reason="model not trained yet")
def test_model_loads_and_predicts():
    model = joblib.load(config.MODEL_FILE)
    meta = json.loads(config.METADATA_FILE.read_text())
    assert meta["features"] == config.FEATURES
    row = pd.DataFrame([{f: meta["feature_stats"][f]["median"] for f in config.FEATURES}])
    p = model.predict_proba(row)[0, 1]
    assert 0.0 <= p <= 1.0
    assert 0.0 < meta["decision_threshold"] < 1.0


@pytest.mark.skipif(not config.METRICS_FILE.exists(), reason="model not trained yet")
def test_model_beats_baseline():
    m = json.loads(config.METRICS_FILE.read_text())
    assert m["test_at_threshold_0.5"]["roc_auc"] > 0.60
    assert m["test_at_threshold_0.5"]["accuracy"] > m["baseline_always_faulty"]["accuracy"]
