"""RetailPulse-ML-Dashboard — Executive Retail BI, Automated Cleaning & Live ML Predictions."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.analytics import (
    build_branch_channel_chart,
    build_category_revenue_chart,
    build_churn_driver_chart,
    build_monthly_trend_chart,
    compute_kpis,
    filter_retail_data,
)
from src.data_cleaning import (
    REQUIRED_ANALYTICS_COLUMNS,
    CleaningAuditReport,
    clean_retail_dataframe,
    load_tabular_file,
)
from src.data_generator import (
    BRANCHES,
    CATEGORIES,
    CHANNELS,
    SEGMENTS,
    generate_retail_dataset,
    generate_sample_batch_customers,
)
from src.exporter import export_dashboard_to_excel, export_dataframe_to_excel
from src.ml_pipeline import (
    TaskType,
    TrainingSuiteResult,
    build_actual_vs_predicted_chart,
    build_confusion_matrix_chart,
    build_feature_importance_chart,
    build_roc_comparison_chart,
    predict_batch_dataframe,
    predict_single_record,
    train_model_suite,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "retail_pulse_raw.csv"
SAMPLE_BATCH_PATH = DATA_DIR / "sample_batch_customers.csv"

st.set_page_config(
    page_title="RetailPulse — Executive BI & ML analytics",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Cached data loading, cleaning, and ML training
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading bundled retail dataset...")
def load_bundled_raw_data() -> pd.DataFrame:
    if RAW_DATA_PATH.exists():
        return pd.read_csv(RAW_DATA_PATH)
    return generate_retail_dataset(n_rows=2400, seed=42, inject_dirty_records=True)


@st.cache_data(show_spinner="Loading sample batch customers...")
def load_sample_batch_data() -> pd.DataFrame:
    if SAMPLE_BATCH_PATH.exists():
        return pd.read_csv(SAMPLE_BATCH_PATH)
    return generate_sample_batch_customers(n_rows=25, seed=99)


@st.cache_data(show_spinner="Running automated data cleaning pipeline...")
def run_cached_cleaning(
    raw_df: pd.DataFrame, iqr_multiplier: float
) -> tuple[pd.DataFrame, CleaningAuditReport]:
    return clean_retail_dataframe(raw_df, iqr_multiplier=iqr_multiplier)


@st.cache_resource(show_spinner="Training Random Forest, XGBoost & Linear/Logistic models...")
def run_cached_training(
    clean_df_hash: str,
    _clean_df: pd.DataFrame,
    task: TaskType,
    test_size: float,
) -> TrainingSuiteResult:
    return train_model_suite(_clean_df, task=task, test_size=test_size, random_state=42)


def _df_fingerprint(df: pd.DataFrame) -> str:
    return f"{len(df)}_{len(df.columns)}_{round(float(df['revenue'].sum()), 2) if 'revenue' in df.columns else 0}"


# ---------------------------------------------------------------------------
# Sidebar — Data Upload, Cleaning Controls & Dynamic Executive Slicers
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### :material/monitoring: RetailPulse ML")
    st.caption("End-to-end retail BI, automated data cleaning & live ML predictions.")
    st.divider()

    st.markdown("#### Data source")
    uploaded_data = st.file_uploader(
        "Upload sales/customer CSV or Excel",
        type=["csv", "xlsx"],
        key="main_data_uploader",
        help="Upload your own CSV or Excel file, or explore the bundled 2,400-order retail dataset.",
    )

    if uploaded_data is not None:
        try:
            raw_df = load_tabular_file(uploaded_data.name, uploaded_data.getvalue())
            data_source_label = f"Uploaded: {uploaded_data.name}"
        except Exception as exc:
            st.error(str(exc), title="Failed to read file")
            raw_df = load_bundled_raw_data()
            data_source_label = "Bundled RetailPulse dataset"
    else:
        raw_df = load_bundled_raw_data()
        data_source_label = "Bundled RetailPulse dataset (2025–2026)"

    iqr_multiplier = st.slider(
        "Outlier IQR sensitivity",
        min_value=1.5,
        max_value=4.5,
        value=3.0,
        step=0.5,
        key="iqr_slider",
        help="Monetary values beyond Q3 + k*IQR are safely winsorized during automated cleaning.",
    )

    clean_df, audit_report = run_cached_cleaning(raw_df, iqr_multiplier=iqr_multiplier)
    has_full_schema = REQUIRED_ANALYTICS_COLUMNS.issubset(set(clean_df.columns))

    st.divider()
    st.markdown("#### Executive slicers")

    if has_full_schema and not clean_df.empty:
        min_date = clean_df["order_date"].min().date()
        max_date = clean_df["order_date"].max().date()

        def reset_slicers() -> None:
            st.session_state["date_slicer"] = (min_date, max_date)
            st.session_state["branch_slicer"] = []
            st.session_state["category_slicer"] = []
            st.session_state["channel_slicer"] = []
            st.session_state["segment_slicer"] = []

        date_selection = st.date_input(
            "Order date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            key="date_slicer",
        )
        if isinstance(date_selection, tuple) and len(date_selection) == 2:
            date_range = (pd.Timestamp(date_selection[0]), pd.Timestamp(date_selection[1]))
        else:
            date_range = (pd.Timestamp(min_date), pd.Timestamp(max_date))

        branch_options = sorted(clean_df["branch"].dropna().unique().tolist())
        cat_options = sorted(clean_df["category"].dropna().unique().tolist())
        channel_options = sorted(clean_df["channel"].dropna().unique().tolist())
        segment_options = (
            sorted(clean_df["customer_segment"].dropna().unique().tolist())
            if "customer_segment" in clean_df.columns
            else []
        )

        selected_branches = st.multiselect(
            "Branch", options=branch_options, placeholder="All branches", key="branch_slicer"
        )
        selected_categories = st.multiselect(
            "Category", options=cat_options, placeholder="All categories", key="category_slicer"
        )
        selected_channels = st.multiselect(
            "Channel", options=channel_options, placeholder="All channels", key="channel_slicer"
        )
        selected_segments = (
            st.multiselect(
                "Customer segment",
                options=segment_options,
                placeholder="All segments",
                key="segment_slicer",
            )
            if segment_options
            else []
        )

        st.button(
            "Reset filters",
            icon=":material/restart_alt:",
            width="stretch",
            on_click=reset_slicers,
            key="reset_slicers_btn",
        )

        filtered_df = filter_retail_data(
            clean_df,
            date_range=date_range,
            branches=selected_branches or None,
            categories=selected_categories or None,
            channels=selected_channels or None,
            segments=selected_segments or None,
        )
    else:
        filtered_df = clean_df
        st.caption("Custom schema detected — showing cleaning audit & table preview.")

    st.divider()
    st.caption(
        f"**Source:** {data_source_label}  \n"
        f"Showing **{len(filtered_df):,}** of **{len(clean_df):,}** clean orders"
    )


# ---------------------------------------------------------------------------
# Main Header & Navigation
# ---------------------------------------------------------------------------
st.title("RetailPulse ML Dashboard")
st.caption(
    "Automated data cleaning, interactive executive KPIs with 1-click Excel export, "
    "transparent Scikit-learn & XGBoost model benchmarking, and live browser predictions."
)

with st.container(horizontal=True):
    st.badge(f"{len(filtered_df):,} active orders", icon=":material/receipt_long:", color="blue")
    st.badge(
        f"{audit_report.duplicates_removed} dups · {audit_report.missing_values_filled} imputed · {audit_report.outliers_capped} capped",
        icon=":material/cleaning_services:",
        color="green",
    )
    st.badge("Scikit-learn + XGBoost", icon=":material/model_training:", color="violet")

VIEW_LABELS = {
    "Executive KPIs & EDA": ":material/monitoring: Executive KPIs & EDA",
    "Data cleaning audit": ":material/cleaning_services: Data cleaning audit",
    "ML model lab": ":material/model_training: ML model lab",
    "Live predictions": ":material/online_prediction: Live predictions",
}

active_view = st.segmented_control(
    "Dashboard section",
    options=list(VIEW_LABELS.keys()),
    format_func=lambda k: VIEW_LABELS[k],
    default="Executive KPIs & EDA",
    label_visibility="collapsed",
    key="main_section_nav",
)
if active_view is None:
    active_view = "Executive KPIs & EDA"


# ---------------------------------------------------------------------------
# VIEW 1: Executive KPIs & Interactive Plotly EDA Dashboard
# ---------------------------------------------------------------------------
if active_view == "Executive KPIs & EDA":
    if not has_full_schema:
        st.warning(
            f"Uploaded file does not include all standard retail columns ({', '.join(sorted(REQUIRED_ANALYTICS_COLUMNS))}). "
            "You can still inspect the automated cleaning audit in the **Data cleaning audit** view.",
            title="Custom dataset schema",
            icon=":material/warning:",
        )
        st.dataframe(
            filtered_df.head(100),
            width="stretch",
            hide_index=True,
            alt="Preview of uploaded custom dataset",
        )
    elif filtered_df.empty:
        st.info(
            "No orders match the current filter combination. Click **Reset filters** in the sidebar.",
            title="No matching orders",
            icon=":material/filter_alt_off:",
        )
    else:
        kpis = compute_kpis(filtered_df)

        # 1-Click Export Toolbar
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("Executive performance overview", anchor=False)
            excel_bytes = export_dashboard_to_excel(filtered_df, kpis, audit_report)
            csv_bytes = filtered_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "Export Excel report (.xlsx)",
                data=excel_bytes,
                file_name="retailpulse_executive_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                icon=":material/table_view:",
                type="primary",
                key="export_excel_btn",
            )
            st.download_button(
                "Export filtered CSV",
                data=csv_bytes,
                file_name="retailpulse_filtered_orders.csv",
                mime="text/csv",
                icon=":material/download:",
                key="export_csv_btn",
            )

        # 6 Executive KPI Cards (3x2 grid, equal height, sparklines)
        with st.grid(3, gap="medium"):
            st.metric(
                "Total revenue",
                f"${kpis.total_revenue:,.0f}",
                f"{kpis.revenue_mom_pct:+.1f}%",
                delta_description="MoM",
                chart_data=kpis.monthly_revenue_spark or None,
                chart_type="area",
                border=True,
                height="stretch",
            )
            st.metric(
                "Net profit",
                f"${kpis.total_profit:,.0f}",
                f"{kpis.profit_margin_pct:.1f}% margin",
                chart_data=kpis.monthly_profit_spark or None,
                chart_type="line",
                border=True,
                height="stretch",
            )
            st.metric(
                "Total orders",
                f"{kpis.total_orders:,}",
                f"{kpis.orders_mom_pct:+.1f}%",
                delta_description="MoM",
                chart_data=kpis.monthly_orders_spark or None,
                chart_type="bar",
                border=True,
                height="stretch",
            )
            st.metric(
                "Average order value",
                f"${kpis.avg_order_value:,.2f}",
                "Per completed order",
                delta_color="off",
                border=True,
                height="stretch",
            )
            st.metric(
                "Customer churn rate",
                f"{kpis.churn_rate_pct:.1f}%",
                "Lower is better",
                delta_color="off",
                border=True,
                height="stretch",
            )
            st.metric(
                "Customer satisfaction",
                f"{kpis.avg_satisfaction:.2f} / 5.0",
                "Verified post-delivery score",
                delta_color="off",
                border=True,
                height="stretch",
            )

        # 2x2 Interactive Plotly Charts inside Titled Cards
        row1_col1, row1_col2 = st.columns(2, gap="medium")
        with row1_col1.card(
            "Monthly revenue & net profit",
            icon=":material/trending_up:",
            caption="Time-series trend across filtered period",
        ):
            st.plotly_chart(
                build_monthly_trend_chart(filtered_df),
                width="stretch",
                alt="Monthly revenue and net profit trends across the selected date range",
            )

        with row1_col2.card(
            "Revenue & margin by category",
            icon=":material/category:",
            caption="Ranked product lines with hover margin details",
        ):
            st.plotly_chart(
                build_category_revenue_chart(filtered_df),
                width="stretch",
                alt="Horizontal bar chart comparing total revenue and profit margin across product categories",
            )

        row2_col1, row2_col2 = st.columns(2, gap="medium")
        with row2_col1.card(
            "Branch performance by channel",
            icon=":material/storefront:",
            caption="Sales mix across regional hubs and digital channels",
        ):
            st.plotly_chart(
                build_branch_channel_chart(filtered_df),
                width="stretch",
                alt="Grouped bar chart of revenue by branch broken down across sales channels",
            )

        with row2_col2.card(
            "Customer churn rate by channel",
            icon=":material/person_off:",
            caption="Churn exposure and average support tickets per channel",
        ):
            st.plotly_chart(
                build_churn_driver_chart(filtered_df),
                width="stretch",
                alt="Bar chart comparing customer churn rate percentages across sales channels",
            )

        # Filtered Orders Table
        with st.card(
            "Filtered orders explorer",
            icon=":material/table_rows:",
            caption=f"Showing latest 200 of {len(filtered_df):,} filtered records",
        ):
            display_cols = [
                c
                for c in [
                    "order_id",
                    "order_date",
                    "branch",
                    "category",
                    "channel",
                    "customer_segment",
                    "quantity",
                    "revenue",
                    "profit",
                    "profit_margin_pct",
                    "customer_satisfaction",
                    "churned",
                ]
                if c in filtered_df.columns
            ]
            st.dataframe(
                filtered_df[display_cols].sort_values("order_date", ascending=False).head(200),
                width="stretch",
                hide_index=True,
                alt="Filtered retail order transactions with revenue, profit margin, satisfaction, and churn indicator",
                column_config={
                    "order_date": st.column_config.DateColumn("Order date", format="YYYY-MM-DD"),
                    "revenue": st.column_config.NumberColumn("Revenue", format="$%.2f"),
                    "profit": st.column_config.NumberColumn("Profit", format="$%.2f"),
                    "profit_margin_pct": st.column_config.NumberColumn("Margin", format="%.1f%%"),
                    "customer_satisfaction": st.column_config.ProgressColumn(
                        "Satisfaction", min_value=1.0, max_value=5.0, format="%.1f"
                    ),
                },
            )


# ---------------------------------------------------------------------------
# VIEW 2: Automated Data Cleaning Audit
# ---------------------------------------------------------------------------
elif active_view == "Data cleaning audit":
    st.subheader("Automated data cleaning audit", anchor=False)
    st.markdown(
        "Every raw CSV or Excel spreadsheet passes through an auditable, deterministic cleaning "
        "pipeline before KPI aggregation or ML model training."
    )

    with st.grid(4, gap="medium"):
        st.metric(
            "Rows retained",
            f"{audit_report.rows_clean:,}",
            f"From {audit_report.rows_raw:,} raw rows",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Duplicates removed",
            f"{audit_report.duplicates_removed:,}",
            "Exact / duplicate order IDs",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Missing values filled",
            f"{audit_report.missing_values_filled:,}",
            "Median (numeric) / Mode (text)",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Outliers & fixes",
            f"{audit_report.outliers_capped + audit_report.negative_values_fixed + audit_report.text_values_standardized:,}",
            f"{audit_report.outliers_capped} capped · {audit_report.negative_values_fixed} neg · {audit_report.text_values_standardized} text",
            delta_color="off",
            border=True,
            height="stretch",
        )

    c1, c2 = st.columns(2, gap="medium")
    with c1.card("Cleaning actions summary", icon=":material/checklist:"):
        st.dataframe(
            audit_report.to_summary_dataframe(),
            width="stretch",
            hide_index=True,
            alt="Summary table of automated data cleaning metrics",
        )

    with c2.card("Per-column missing value imputation", icon=":material/build:"):
        if audit_report.column_audits:
            col_df = pd.DataFrame(
                [
                    {
                        "Column": ca.column,
                        "Missing before": ca.missing_before,
                        "Missing after": ca.missing_after,
                        "Strategy applied": ca.strategy,
                    }
                    for ca in audit_report.column_audits
                ]
            )
            st.dataframe(
                col_df,
                width="stretch",
                hide_index=True,
                alt="Per-column missing value counts before and after automated imputation",
            )
        else:
            st.success(
                "Zero missing values detected in the uploaded dataset.",
                title="Clean schema",
                icon=":material/check_circle:",
            )

    with st.card("Cleaned dataset preview", icon=":material/table_chart:"):
        st.download_button(
            "Download cleaned dataset (.csv)",
            data=clean_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="retailpulse_cleaned_data.csv",
            mime="text/csv",
            icon=":material/download:",
            key="download_cleaned_csv_btn",
        )
        st.dataframe(
            clean_df.head(50),
            width="stretch",
            hide_index=True,
            alt="First 50 rows of the cleaned retail dataset",
        )


# ---------------------------------------------------------------------------
# VIEW 3: Transparent ML Model Lab (Scikit-learn + XGBoost)
# ---------------------------------------------------------------------------
elif active_view == "ML model lab":
    st.subheader("Transparent ML model comparison", anchor=False)
    st.markdown(
        "Benchmarks **XGBoost**, **Random Forest**, and **Logistic / Linear Regression** inside "
        "leak-free `ColumnTransformer` pipelines with standardized scaling and one-hot encoding."
    )

    with st.container(horizontal=True, vertical_alignment="bottom"):
        task_label = st.segmented_control(
            "Prediction task",
            options=["Customer churn (Classification)", "Order revenue (Regression)"],
            default="Customer churn (Classification)",
            key="ml_task_selector",
        )
        test_split_pct = st.slider(
            "Test holdout (%)",
            min_value=15,
            max_value=35,
            value=20,
            step=5,
            key="ml_test_split_slider",
        )

    task_key: TaskType = (
        "classification" if task_label != "Order revenue (Regression)" else "regression"
    )
    required_target = "churned" if task_key == "classification" else "revenue"

    if required_target not in clean_df.columns:
        st.error(
            f"Target column `{required_target}` is missing from the current dataset.",
            title="Cannot train ML models",
        )
    else:
        suite = run_cached_training(
            clean_df_hash=_df_fingerprint(clean_df),
            _clean_df=clean_df,
            task=task_key,
            test_size=test_split_pct / 100.0,
        )
        best = suite.models[suite.best_model_name]

        primary_metric_name = "ROC-AUC" if task_key == "classification" else "R²"
        primary_metric_val = best.metrics[primary_metric_name]

        st.success(
            f"**{suite.best_model_name}** achieved the strongest holdout performance "
            f"(**{primary_metric_name} = {primary_metric_val:.4f}**) across **{suite.test_rows:,}** "
            f"test records (trained on **{suite.train_rows:,}** records).",
            title="Top-performing model selected",
            icon=":material/emoji_events:",
        )

        # Model Comparison Table
        with st.card(
            "Model leaderboard",
            icon=":material/leaderboard:",
            caption=f"Evaluated on {test_split_pct}% holdout split · Zero-leakage preprocessing pipeline",
        ):
            if task_key == "classification":
                st.dataframe(
                    suite.comparison_df,
                    width="stretch",
                    hide_index=True,
                    alt="Classification model comparison table showing Accuracy, F1-Score, ROC-AUC, Precision, Recall, and training time",
                    column_config={
                        "Accuracy": st.column_config.ProgressColumn(
                            "Accuracy", min_value=0.0, max_value=1.0, format="%.4f"
                        ),
                        "F1-Score": st.column_config.ProgressColumn(
                            "F1-Score", min_value=0.0, max_value=1.0, format="%.4f"
                        ),
                        "ROC-AUC": st.column_config.ProgressColumn(
                            "ROC-AUC", min_value=0.0, max_value=1.0, format="%.4f"
                        ),
                    },
                )
            else:
                st.dataframe(
                    suite.comparison_df,
                    width="stretch",
                    hide_index=True,
                    alt="Regression model comparison table showing R-squared, RMSE, MAE, and training time",
                    column_config={
                        "R²": st.column_config.ProgressColumn(
                            "R²", min_value=0.0, max_value=1.0, format="%.4f"
                        ),
                        "RMSE ($)": st.column_config.NumberColumn("RMSE ($)", format="$%.2f"),
                        "MAE ($)": st.column_config.NumberColumn("MAE ($)", format="$%.2f"),
                    },
                )

        # Inspect individual model diagnostics & feature importance
        inspected_model_name = st.selectbox(
            "Inspect model diagnostics & feature importance",
            options=list(suite.models.keys()),
            index=list(suite.models.keys()).index(suite.best_model_name),
            key=f"inspect_model_{task_key}",
        )
        inspected = suite.models[inspected_model_name]

        diag_col1, diag_col2 = st.columns(2, gap="medium")
        with diag_col1.card(
            f"Top feature importance — {inspected_model_name}",
            icon=":material/bar_chart:",
            caption="Normalized contribution of top 12 predictive features",
        ):
            st.plotly_chart(
                build_feature_importance_chart(inspected, top_n=12),
                width="stretch",
                alt=f"Horizontal bar chart of top 12 most important features for {inspected_model_name}",
            )

        if task_key == "classification":
            with diag_col2.card(
                "ROC curve comparison",
                icon=":material/show_chart:",
                caption="All three classifiers evaluated on the same holdout set",
            ):
                st.plotly_chart(
                    build_roc_comparison_chart(suite),
                    width="stretch",
                    alt="ROC curve comparison across XGBoost, Random Forest, and Logistic Regression",
                )

            with st.card(
                f"Confusion matrix — {inspected_model_name}",
                icon=":material/grid_on:",
                caption="Holdout true vs predicted churn classification counts",
            ):
                st.plotly_chart(
                    build_confusion_matrix_chart(inspected),
                    width="stretch",
                    alt=f"2x2 confusion matrix for {inspected_model_name} on test data",
                )
        else:
            with diag_col2.card(
                f"Actual vs predicted revenue — {inspected_model_name}",
                icon=":material/scatter_plot:",
                caption="Holdout sample scatter against the ideal 45-degree fit line",
            ):
                st.plotly_chart(
                    build_actual_vs_predicted_chart(inspected),
                    width="stretch",
                    alt=f"Scatter plot comparing actual versus predicted order revenue for {inspected_model_name}",
                )


# ---------------------------------------------------------------------------
# VIEW 4: Non-Technical Live Predictions (Single What-If + Batch CSV/Excel)
# ---------------------------------------------------------------------------
else:
    st.subheader("Live browser ML predictions", anchor=False)
    st.markdown(
        "Score individual customer scenarios (**What-If Simulator**) or upload a CSV / Excel file "
        "for instant **batch scoring** — no Python required."
    )

    with st.container(horizontal=True, vertical_alignment="bottom"):
        pred_task_label = st.segmented_control(
            "Prediction objective",
            options=["Customer churn risk", "Order revenue forecast"],
            default="Customer churn risk",
            key="pred_task_selector",
        )
        pred_mode = st.segmented_control(
            "Prediction mode",
            options=["Single what-if form", "Batch CSV / Excel upload"],
            default="Single what-if form",
            key="pred_mode_selector",
        )

    pred_task: TaskType = (
        "classification" if pred_task_label != "Order revenue forecast" else "regression"
    )
    target_needed = "churned" if pred_task == "classification" else "revenue"

    if target_needed not in clean_df.columns:
        st.error(
            f"Current dataset does not contain `{target_needed}`. Switch back to the bundled dataset to score.",
            title="Model unavailable",
        )
    else:
        suite = run_cached_training(
            clean_df_hash=_df_fingerprint(clean_df),
            _clean_df=clean_df,
            task=pred_task,
            test_size=0.20,
        )
        selected_deploy_model = st.selectbox(
            "Active prediction model",
            options=list(suite.models.keys()),
            index=list(suite.models.keys()).index(suite.best_model_name),
            key=f"deploy_model_{pred_task}",
        )
        active_model = suite.models[selected_deploy_model]

        if pred_mode != "Batch CSV / Excel upload":
            # === SINGLE WHAT-IF PREDICTOR FORM ===
            with st.form("what_if_prediction_form", border=True):
                st.markdown("#### Customer & order attributes")
                f1, f2, f3, f4 = st.columns(4)
                branch_val = f1.selectbox("Branch", BRANCHES, index=0)
                category_val = f2.selectbox("Product category", CATEGORIES, index=0)
                channel_val = f3.selectbox("Sales channel", CHANNELS, index=3)
                segment_val = f4.selectbox("Customer segment", SEGMENTS, index=3)

                n1, n2, n3, n4 = st.columns(4)
                unit_price_val = n1.number_input("Unit price ($)", min_value=5.0, max_value=2000.0, value=120.0, step=10.0)
                quantity_val = n2.number_input("Quantity", min_value=1, max_value=20, value=2, step=1)
                discount_val = n3.slider("Discount (%)", min_value=0, max_value=45, value=10) / 100.0
                shipping_val = n4.slider("Shipping days", min_value=0, max_value=14, value=5)

                b1, b2, b3, b4 = st.columns(4)
                tenure_val = b1.slider("Customer tenure (months)", min_value=1, max_value=48, value=8)
                freq_val = b2.slider("Past orders count", min_value=1, max_value=36, value=3)
                days_last_val = b3.slider("Days since last order", min_value=1, max_value=180, value=72)
                tickets_val = b4.slider("Support tickets (90d)", min_value=0, max_value=10, value=3)

                c1, c2, c3 = st.columns(3)
                sat_val = c1.slider("Customer satisfaction (1–5)", min_value=1.0, max_value=5.0, value=2.4, step=0.1)
                return_val = c2.slider("Historical return rate (%)", min_value=0, max_value=65, value=22) / 100.0
                aov_val = c3.number_input("Historical avg order value ($)", min_value=15.0, max_value=2500.0, value=195.0, step=10.0)

                submitted = st.form_submit_button(
                    "Run live prediction",
                    icon=":material/bolt:",
                    type="primary",
                    width="stretch",
                )

            if submitted:
                record = {
                    "branch": branch_val,
                    "category": category_val,
                    "channel": channel_val,
                    "customer_segment": segment_val,
                    "unit_price": float(unit_price_val),
                    "quantity": int(quantity_val),
                    "discount_pct": float(discount_val),
                    "shipping_days": float(shipping_val),
                    "tenure_months": int(tenure_val),
                    "order_frequency": int(freq_val),
                    "days_since_last_order": int(days_last_val),
                    "support_tickets": int(tickets_val),
                    "return_rate": float(return_val),
                    "customer_satisfaction": float(sat_val),
                    "avg_order_value": float(aov_val),
                }
                pred = predict_single_record(active_model, record, suite.feature_columns)

                if pred_task == "classification":
                    prob = pred["churn_probability"]
                    tier = pred["risk_tier"]
                    action = pred["recommended_action"]

                    r1, r2, r3 = st.columns(3)
                    r1.metric(
                        "Churn probability",
                        f"{prob * 100:.1f}%",
                        f"Model: {selected_deploy_model}",
                        delta_color="off",
                        border=True,
                        height="stretch",
                    )
                    r2.metric(
                        "Risk classification",
                        tier,
                        "Threshold: 50% churn cutoff",
                        delta_color="off",
                        border=True,
                        height="stretch",
                    )
                    r3.metric(
                        "Predicted status",
                        "Likely to churn" if pred["predicted_churn"] == 1 else "Likely to retain",
                        f"ROC-AUC {active_model.metrics['ROC-AUC']:.3f}",
                        delta_color="off",
                        border=True,
                        height="stretch",
                    )

                    st.progress(prob, text=f"Estimated churn risk: {prob * 100:.1f}% ({tier})")
                    if tier == "High Risk":
                        st.error(action, title="Recommended retention playbook", icon=":material/priority_high:")
                    elif tier == "Medium Risk":
                        st.warning(action, title="Recommended retention playbook", icon=":material/campaign:")
                    else:
                        st.success(action, title="Recommended retention playbook", icon=":material/verified:")
                else:
                    est_rev = pred["predicted_revenue"]
                    st.metric(
                        "Predicted net order revenue",
                        f"${est_rev:,.2f}",
                        f"{selected_deploy_model} (R² = {active_model.metrics['R²']:.3f})",
                        delta_color="off",
                        border=True,
                    )
        else:
            # === BATCH CSV / EXCEL SCORING ===
            sample_batch_df = load_sample_batch_data()

            with st.container(horizontal=True, vertical_alignment="center"):
                st.download_button(
                    "Download sample batch template (.csv)",
                    data=sample_batch_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name="sample_batch_customers.csv",
                    mime="text/csv",
                    icon=":material/description:",
                    key="download_batch_template_btn",
                )
                use_sample_batch = st.button(
                    "Load sample batch (25 customers)",
                    icon=":material/bolt:",
                    type="primary",
                    key="load_sample_batch_btn",
                )

            batch_upload = st.file_uploader(
                "Upload customer batch file (.csv or .xlsx)",
                type=["csv", "xlsx"],
                key="batch_prediction_uploader",
            )

            if use_sample_batch:
                st.session_state["active_batch_df"] = sample_batch_df
                st.session_state["active_batch_name"] = "sample_batch_customers.csv"
            elif batch_upload is not None:
                try:
                    st.session_state["active_batch_df"] = load_tabular_file(
                        batch_upload.name, batch_upload.getvalue()
                    )
                    st.session_state["active_batch_name"] = batch_upload.name
                except Exception as exc:
                    st.error(str(exc), title="Batch upload failed")

            batch_input = st.session_state.get("active_batch_df")
            if batch_input is not None:
                try:
                    scored_df = predict_batch_dataframe(
                        active_model, batch_input, suite.feature_columns
                    )
                    batch_name = st.session_state.get("active_batch_name", "batch")

                    if pred_task == "classification":
                        high_cnt = int((scored_df["risk_tier"] == "High Risk").sum())
                        med_cnt = int((scored_df["risk_tier"] == "Medium Risk").sum())
                        avg_prob = float(scored_df["churn_probability"].mean() * 100.0)
                        with st.grid(4, gap="medium"):
                            st.metric("Customers scored", f"{len(scored_df):,}", border=True, height="stretch")
                            st.metric("High-risk accounts", f"{high_cnt:,}", border=True, height="stretch")
                            st.metric("Medium-risk accounts", f"{med_cnt:,}", border=True, height="stretch")
                            st.metric("Average churn risk", f"{avg_prob:.1f}%", border=True, height="stretch")
                    else:
                        st.metric(
                            "Total predicted batch revenue",
                            f"${scored_df['predicted_revenue'].sum():,.2f}",
                            f"Across {len(scored_df):,} orders",
                            delta_color="off",
                            border=True,
                        )

                    st.caption(f"Scored results for `{batch_name}` using **{selected_deploy_model}**:")
                    st.dataframe(
                        scored_df,
                        width="stretch",
                        hide_index=True,
                        alt="Batch prediction results table with churn probability, risk tier, and retention actions",
                        column_config={
                            "churn_probability": st.column_config.ProgressColumn(
                                "Churn probability", min_value=0.0, max_value=1.0, format="%.2f"
                            ),
                            "predicted_revenue": st.column_config.NumberColumn(
                                "Predicted revenue", format="$%.2f"
                            ),
                        },
                    )

                    with st.container(horizontal=True):
                        st.download_button(
                            "Download scored Excel (.xlsx)",
                            data=export_dataframe_to_excel(scored_df, sheet_name="ML Predictions"),
                            file_name="retailpulse_batch_predictions.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            icon=":material/table_view:",
                            type="primary",
                            key="download_scored_xlsx_btn",
                        )
                        st.download_button(
                            "Download scored CSV",
                            data=scored_df.to_csv(index=False).encode("utf-8-sig"),
                            file_name="retailpulse_batch_predictions.csv",
                            mime="text/csv",
                            icon=":material/download:",
                            key="download_scored_csv_btn",
                        )
                except ValueError as exc:
                    st.error(str(exc), title="Batch schema mismatch", icon=":material/error:")
            else:
                st.info(
                    "Click **Load sample batch (25 customers)** above for an instant demo, or upload "
                    "your own CSV/Excel file matching the downloadable template.",
                    title="Ready for batch scoring",
                    icon=":material/upload_file:",
                )
