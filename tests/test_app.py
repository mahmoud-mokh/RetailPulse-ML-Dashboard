"""Headless Streamlit AppTest UI smoke test for RetailPulse-ML-Dashboard."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_retailpulse_app_all_four_views_and_batch_scoring() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=25).run()
    assert not at.exception
    # 6 executive KPI cards rendered on initial load
    assert len(at.metric) == 6

    # Switch to Data cleaning audit
    at.segmented_control(key="main_section_nav").set_value("Data cleaning audit").run()
    assert not at.exception
    assert len(at.metric) == 4

    # Switch to ML model lab (trains Random Forest, XGBoost, Logistic Regression)
    at.segmented_control(key="main_section_nav").set_value("ML model lab").run(timeout=30)
    assert not at.exception
    assert at.success  # winning model banner

    # Switch to Live predictions and run 1-click sample batch scoring
    at.segmented_control(key="main_section_nav").set_value("Live predictions").run(timeout=20)
    assert not at.exception
    at.segmented_control(key="pred_mode_selector").set_value("Batch CSV / Excel upload").run()
    assert not at.exception
    at.button(key="load_sample_batch_btn").click().run()
    assert not at.exception
    assert len(at.metric) == 4
    assert at.metric[0].value == "25"
