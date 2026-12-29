"""Unit tests for RetailPulse data generation, automated cleaning, KPIs, export, and ML pipeline."""

from __future__ import annotations

import io

import openpyxl

from src.analytics import compute_kpis, filter_retail_data
from src.data_cleaning import clean_retail_dataframe
from src.data_generator import generate_retail_dataset, generate_sample_batch_customers
from src.exporter import export_dashboard_to_excel
from src.ml_pipeline import (
    predict_batch_dataframe,
    predict_single_record,
    train_model_suite,
)


def test_data_cleaning_removes_duplicates_fills_missing_and_caps_outliers() -> None:
    raw_df = generate_retail_dataset(n_rows=600, seed=42, inject_dirty_records=True)
    assert len(raw_df) > 600  # includes injected duplicates
    assert int(raw_df.isna().sum().sum()) > 0

    clean_df, audit = clean_retail_dataframe(raw_df, iqr_multiplier=3.0)
    assert audit.duplicates_removed > 0
    assert audit.missing_values_filled > 0
    assert audit.outliers_capped > 0
    assert audit.negative_values_fixed > 0
    assert audit.text_values_standardized > 0
    assert int(clean_df.isna().sum().sum()) == 0
    assert (clean_df["shipping_days"] >= 0).all()
    assert set(clean_df["branch"].unique()).issubset({"Cairo", "Alexandria", "Giza", "Riyadh", "Dubai"})


def test_kpis_and_excel_export_produce_valid_multi_sheet_workbook() -> None:
    raw_df = generate_retail_dataset(n_rows=400, seed=7, inject_dirty_records=True)
    clean_df, audit = clean_retail_dataframe(raw_df)
    sliced = filter_retail_data(clean_df, branches=["Cairo", "Dubai"])
    assert not sliced.empty
    assert set(sliced["branch"].unique()).issubset({"Cairo", "Dubai"})

    kpis = compute_kpis(sliced)
    assert kpis.total_orders == len(sliced)
    assert kpis.total_revenue > 0
    assert 0.0 <= kpis.churn_rate_pct <= 100.0

    xlsx_bytes = export_dashboard_to_excel(sliced, kpis, audit)
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    assert "Executive KPIs" in wb.sheetnames
    assert "Branch Summary" in wb.sheetnames
    assert "Filtered Orders" in wb.sheetnames
    assert "Data Cleaning Audit" in wb.sheetnames


def test_ml_classification_suite_and_predictions() -> None:
    raw_df = generate_retail_dataset(n_rows=900, seed=42, inject_dirty_records=True)
    clean_df, _ = clean_retail_dataframe(raw_df)

    suite = train_model_suite(clean_df, task="classification", test_size=0.20)
    assert set(suite.models.keys()) == {"XGBoost", "Random Forest", "Logistic Regression"}
    best = suite.models[suite.best_model_name]
    assert best.metrics["ROC-AUC"] >= 0.78
    assert best.metrics["Accuracy"] >= 0.72
    assert not best.feature_importance.empty

    # Single prediction
    sample_row = clean_df[suite.feature_columns].iloc[0].to_dict()
    single = predict_single_record(best, sample_row, suite.feature_columns)
    assert 0.0 <= single["churn_probability"] <= 1.0
    assert single["risk_tier"] in ("Low Risk", "Medium Risk", "High Risk")

    # Batch prediction
    batch_df = generate_sample_batch_customers(n_rows=15, seed=11)
    scored = predict_batch_dataframe(best, batch_df, suite.feature_columns)
    assert len(scored) == 15
    assert {"churn_probability", "predicted_churn", "risk_tier", "recommended_action"}.issubset(
        scored.columns
    )


def test_ml_regression_suite_predicts_revenue() -> None:
    raw_df = generate_retail_dataset(n_rows=800, seed=42, inject_dirty_records=True)
    clean_df, _ = clean_retail_dataframe(raw_df)

    suite = train_model_suite(clean_df, task="regression", test_size=0.20)
    assert set(suite.models.keys()) == {"XGBoost", "Random Forest", "Linear Regression"}
    best = suite.models[suite.best_model_name]
    assert best.metrics["R²"] >= 0.75
    assert best.metrics["RMSE ($)"] > 0
