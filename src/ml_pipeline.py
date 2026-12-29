"""Transparent Scikit-learn + XGBoost ML pipeline for Churn Classification & Revenue Regression."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

TaskType = Literal["classification", "regression"]

CATEGORICAL_FEATURES = ["branch", "category", "channel", "customer_segment"]

CHURN_NUMERIC_FEATURES = [
    "unit_price",
    "quantity",
    "discount_pct",
    "shipping_days",
    "tenure_months",
    "order_frequency",
    "days_since_last_order",
    "support_tickets",
    "return_rate",
    "customer_satisfaction",
    "avg_order_value",
]

REVENUE_NUMERIC_FEATURES = [
    "unit_price",
    "quantity",
    "discount_pct",
    "shipping_days",
    "tenure_months",
    "order_frequency",
    "customer_satisfaction",
]


@dataclass
class TrainedModelResult:
    name: str
    task: TaskType
    pipeline: Pipeline
    metrics: dict[str, float]
    train_seconds: float
    feature_importance: pd.DataFrame
    roc_curve_data: dict[str, list[float]] = field(default_factory=dict)
    confusion_matrix_data: list[list[int]] = field(default_factory=list)
    y_test_sample: list[float] = field(default_factory=list)
    y_pred_sample: list[float] = field(default_factory=list)


@dataclass
class TrainingSuiteResult:
    task: TaskType
    target_column: str
    feature_columns: list[str]
    categorical_features: list[str]
    numeric_features: list[str]
    train_rows: int
    test_rows: int
    best_model_name: str
    models: dict[str, TrainedModelResult]
    comparison_df: pd.DataFrame


def _build_preprocessor(
    numeric_cols: list[str], categorical_cols: list[str]
) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ],
        remainder="drop",
    )


def _extract_feature_importance(pipeline: Pipeline) -> pd.DataFrame:
    """Extract normalized, readable feature importances from tree or linear estimators."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]
    raw_names = preprocessor.get_feature_names_out()
    clean_names = [
        name.replace("num__", "").replace("cat__", "").replace("_", " ").title()
        for name in raw_names
    ]

    if hasattr(estimator, "feature_importances_"):
        raw_scores = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=float)
        raw_scores = np.abs(coef.ravel())
    else:
        raw_scores = np.zeros(len(clean_names), dtype=float)

    total = float(raw_scores.sum())
    pct_scores = (raw_scores / total * 100.0) if total > 0 else raw_scores

    return (
        pd.DataFrame({"feature": clean_names, "importance_pct": np.round(pct_scores, 2)})
        .sort_values("importance_pct", ascending=False)
        .reset_index(drop=True)
    )


def train_model_suite(
    df: pd.DataFrame,
    task: TaskType = "classification",
    test_size: float = 0.20,
    random_state: int = 42,
) -> TrainingSuiteResult:
    """Train and benchmark Random Forest, XGBoost, and Logistic/Linear Regression."""
    target_col = "churned" if task == "classification" else "revenue"
    if target_col not in df.columns:
        raise ValueError(f"Required target column '{target_col}' not found in dataset.")

    candidate_num = CHURN_NUMERIC_FEATURES if task == "classification" else REVENUE_NUMERIC_FEATURES
    numeric_cols = [c for c in candidate_num if c in df.columns]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    feature_cols = numeric_cols + cat_cols

    X = df[feature_cols].copy()
    y = df[target_col].copy()

    stratify = y if task == "classification" and y.nunique() == 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    if task == "classification":
        pos_count = int((y_train == 1).sum())
        neg_count = int((y_train == 0).sum())
        pos_weight = round(neg_count / max(1, pos_count), 2)

        estimators: dict[str, Any] = {
            "XGBoost": XGBClassifier(
                n_estimators=140,
                max_depth=4,
                learning_rate=0.07,
                subsample=0.85,
                colsample_bytree=0.85,
                scale_pos_weight=pos_weight,
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=1,
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=160,
                max_depth=10,
                min_samples_leaf=4,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=1,
            ),
            "Logistic Regression": LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=random_state,
            ),
        }
    else:
        estimators = {
            "XGBoost": XGBRegressor(
                n_estimators=140,
                max_depth=4,
                learning_rate=0.07,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=random_state,
                n_jobs=1,
            ),
            "Random Forest": RandomForestRegressor(
                n_estimators=160,
                max_depth=12,
                min_samples_leaf=3,
                random_state=random_state,
                n_jobs=1,
            ),
            "Linear Regression": LinearRegression(),
        }

    trained_models: dict[str, TrainedModelResult] = {}
    comparison_rows: list[dict[str, Any]] = []

    for name, estimator in estimators.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor(numeric_cols, cat_cols)),
                ("model", estimator),
            ]
        )
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        elapsed = round(time.perf_counter() - t0, 3)

        feat_imp = _extract_feature_importance(pipe)

        if task == "classification":
            y_pred = pipe.predict(X_test)
            y_prob = pipe.predict_proba(X_test)[:, 1]
            acc = float(accuracy_score(y_test, y_pred))
            f1 = float(f1_score(y_test, y_pred, zero_division=0))
            auc = float(roc_auc_score(y_test, y_prob))
            prec = float(precision_score(y_test, y_pred, zero_division=0))
            rec = float(recall_score(y_test, y_pred, zero_division=0))
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            cm = confusion_matrix(y_test, y_pred).tolist()

            metrics = {
                "Accuracy": round(acc, 4),
                "F1-Score": round(f1, 4),
                "ROC-AUC": round(auc, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
            }
            comparison_rows.append({"Model": name, **metrics, "Train (s)": elapsed})
            trained_models[name] = TrainedModelResult(
                name=name,
                task=task,
                pipeline=pipe,
                metrics=metrics,
                train_seconds=elapsed,
                feature_importance=feat_imp,
                roc_curve_data={"fpr": fpr.tolist(), "tpr": tpr.tolist()},
                confusion_matrix_data=cm,
            )
        else:
            y_pred = pipe.predict(X_test)
            r2 = float(r2_score(y_test, y_pred))
            rmse = float(root_mean_squared_error(y_test, y_pred))
            mae = float(mean_absolute_error(y_test, y_pred))

            metrics = {
                "R²": round(r2, 4),
                "RMSE ($)": round(rmse, 2),
                "MAE ($)": round(mae, 2),
            }
            comparison_rows.append({"Model": name, **metrics, "Train (s)": elapsed})
            sample_n = min(250, len(y_test))
            trained_models[name] = TrainedModelResult(
                name=name,
                task=task,
                pipeline=pipe,
                metrics=metrics,
                train_seconds=elapsed,
                feature_importance=feat_imp,
                y_test_sample=[float(v) for v in y_test.iloc[:sample_n].tolist()],
                y_pred_sample=[float(v) for v in y_pred[:sample_n].tolist()],
            )

    sort_col = "ROC-AUC" if task == "classification" else "R²"
    comparison_df = (
        pd.DataFrame(comparison_rows)
        .sort_values(sort_col, ascending=False)
        .reset_index(drop=True)
    )
    best_model_name = str(comparison_df.iloc[0]["Model"])

    return TrainingSuiteResult(
        task=task,
        target_column=target_col,
        feature_columns=feature_cols,
        categorical_features=cat_cols,
        numeric_features=numeric_cols,
        train_rows=len(X_train),
        test_rows=len(X_test),
        best_model_name=best_model_name,
        models=trained_models,
        comparison_df=comparison_df,
    )


def classify_risk_tier(prob: float) -> tuple[str, str]:
    """Map churn probability to a business-friendly risk tier and retention playbook."""
    if prob >= 0.65:
        return "High Risk", "Immediate outreach + 15% retention voucher & priority support callback"
    if prob >= 0.35:
        return "Medium Risk", "Send personalized win-back email & free-shipping offer"
    return "Low Risk", "Keep in standard loyalty & upsell campaign"


def predict_single_record(
    model_result: TrainedModelResult,
    record: dict[str, Any],
    feature_columns: list[str],
) -> dict[str, Any]:
    """Run live prediction for a single what-if customer/order record."""
    row_df = pd.DataFrame([{col: record[col] for col in feature_columns}])
    if model_result.task == "classification":
        prob = float(model_result.pipeline.predict_proba(row_df)[0, 1])
        pred_label = int(prob >= 0.50)
        tier, action = classify_risk_tier(prob)
        return {
            "churn_probability": round(prob, 4),
            "predicted_churn": pred_label,
            "risk_tier": tier,
            "recommended_action": action,
        }
    pred_val = float(model_result.pipeline.predict(row_df)[0])
    return {"predicted_revenue": round(max(0.0, pred_val), 2)}


def predict_batch_dataframe(
    model_result: TrainedModelResult,
    batch_df: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """Score a batch CSV/Excel DataFrame and return an enriched results DataFrame."""
    df = batch_df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    missing = [col for col in feature_columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"Uploaded batch file is missing required feature column(s): {', '.join(missing)}"
        )

    X_batch = df[feature_columns].copy()
    # Defensive fill for any missing cells in uploaded batch files
    for col in X_batch.columns:
        if X_batch[col].isna().any():
            if pd.api.types.is_numeric_dtype(X_batch[col]):
                X_batch[col] = X_batch[col].fillna(float(X_batch[col].median() or 0.0))
            else:
                mode_vals = X_batch[col].dropna().mode()
                X_batch[col] = X_batch[col].fillna(
                    str(mode_vals.iloc[0]) if not mode_vals.empty else "Unknown"
                )

    result_df = df.copy()
    if model_result.task == "classification":
        probs = model_result.pipeline.predict_proba(X_batch)[:, 1]
        preds = (probs >= 0.50).astype(int)
        tiers_actions = [classify_risk_tier(float(p)) for p in probs]
        result_df["churn_probability"] = np.round(probs, 4)
        result_df["predicted_churn"] = preds
        result_df["risk_tier"] = [t for t, _ in tiers_actions]
        result_df["recommended_action"] = [a for _, a in tiers_actions]
        result_df = result_df.sort_values("churn_probability", ascending=False).reset_index(
            drop=True
        )
    else:
        preds = np.maximum(0.0, model_result.pipeline.predict(X_batch))
        result_df["predicted_revenue"] = np.round(preds, 2)
        result_df = result_df.sort_values("predicted_revenue", ascending=False).reset_index(
            drop=True
        )

    return result_df


def build_feature_importance_chart(model_result: TrainedModelResult, top_n: int = 12) -> go.Figure:
    """Build horizontal Plotly bar chart of top-N feature importances."""
    top_df = model_result.feature_importance.head(top_n).sort_values(
        "importance_pct", ascending=True
    )
    fig = px.bar(
        top_df,
        x="importance_pct",
        y="feature",
        orientation="h",
        text=top_df["importance_pct"].map(lambda v: f"{v:.1f}%"),
        labels={"importance_pct": "Relative importance (%)", "feature": "Feature"},
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(
        margin=dict(l=10, r=45, t=20, b=10),
        height=360,
        yaxis_title=None,
    )
    return fig


def build_roc_comparison_chart(suite: TrainingSuiteResult) -> go.Figure:
    """Overlay ROC curves for all trained classification models."""
    fig = go.Figure()
    for name, res in suite.models.items():
        if not res.roc_curve_data:
            continue
        auc = res.metrics.get("ROC-AUC", 0.0)
        fig.add_trace(
            go.Scatter(
                x=res.roc_curve_data["fpr"],
                y=res.roc_curve_data["tpr"],
                mode="lines",
                name=f"{name} (AUC = {auc:.3f})",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random baseline",
            line=dict(dash="dash", color="gray"),
        )
    )
    fig.update_layout(
        margin=dict(l=10, r=10, t=20, b=10),
        height=340,
        xaxis_title="False positive rate",
        yaxis_title="True positive rate",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_confusion_matrix_chart(model_result: TrainedModelResult) -> go.Figure:
    """Plot annotated 2x2 confusion matrix for the selected classifier."""
    cm = model_result.confusion_matrix_data
    labels = ["Retained (0)", "Churned (1)"]
    fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        labels=dict(x="Predicted label", y="Actual label", color="Count"),
    )
    fig.update_layout(margin=dict(l=10, r=10, t=20, b=10), height=320)
    return fig


def build_actual_vs_predicted_chart(model_result: TrainedModelResult) -> go.Figure:
    """Plot Actual vs Predicted order revenue scatter for regression models."""
    df_pts = pd.DataFrame(
        {"Actual ($)": model_result.y_test_sample, "Predicted ($)": model_result.y_pred_sample}
    )
    max_val = max(df_pts["Actual ($)"].max(), df_pts["Predicted ($)"].max()) if not df_pts.empty else 100.0
    fig = px.scatter(df_pts, x="Actual ($)", y="Predicted ($)", opacity=0.65)
    fig.add_trace(
        go.Scatter(
            x=[0, max_val],
            y=[0, max_val],
            mode="lines",
            name="Perfect fit",
            line=dict(dash="dash", color="gray"),
        )
    )
    fig.update_layout(margin=dict(l=10, r=10, t=20, b=10), height=340)
    return fig
