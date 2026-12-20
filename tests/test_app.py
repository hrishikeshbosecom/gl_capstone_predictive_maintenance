"""Headless smoke test of the Streamlit app against the freshly trained model."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / "models" / "best_model.joblib").exists(),
                    reason="model not trained yet")
def test_app_predicts():
    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert len(at.sidebar.number_input) == 6
    at.button[0].click().run()
    assert not at.exception
    alerts = list(at.success) + list(at.warning) + list(at.error)
    assert len(alerts) == 1
