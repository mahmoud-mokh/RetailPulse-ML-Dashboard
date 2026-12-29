"""KPI aggregations, dynamic slicing, and Plotly chart builders for RetailPulse."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


@dataclass
class KPISummary:
    total_revenue: float
    revenue_mom_pct: float
    total_profit: float
    profit_margin_pct: float
    total_orders: int
    orders_mom_pct: float
    avg_order_value: float
    churn_rate_pct: float
    avg_satisfaction: float
    monthly_revenue_spark: list[float]
    monthly_profit_spark: list[float]
    monthly_orders_spark: list[int]


def filter_retail_data(
    df: pd.DataFrame,
    date_range: tuple[pd.Timestamp, pd.Timestamp] | None = None,
    branches: list[str] | None = None,
    categories: list[str] | None = None,
    channels: list[str] | None = None,
    segments: list[str] | None = None,
) -> pd.DataFrame:
    """Apply dynamic executive slicers to the cleaned retail DataFrame."""
    filtered = df.copy()
    if date_range and "order_date" in filtered.columns:
        start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        filtered = filtered[
            (filtered["order_date"] >= start) & (filtered["order_date"] <= end)
        ]
    if branches and "branch" in filtered.columns:
        filtered = filtered[filtered["branch"].isin(branches)]
    if categories and "category" in filtered.columns:
        filtered = filtered[filtered["category"].isin(categories)]
    if channels and "channel" in filtered.columns:
        filtered = filtered[filtered["channel"].isin(channels)]
    if segments and "customer_segment" in filtered.columns:
        filtered = filtered[filtered["customer_segment"].isin(segments)]
    return filtered


def compute_kpis(df: pd.DataFrame) -> KPISummary:
    """Compute executive KPIs and monthly sparklines from the filtered dataset."""
    if df.empty:
        return KPISummary(
            total_revenue=0.0,
            revenue_mom_pct=0.0,
            total_profit=0.0,
            profit_margin_pct=0.0,
            total_orders=0,
            orders_mom_pct=0.0,
            avg_order_value=0.0,
            churn_rate_pct=0.0,
            avg_satisfaction=0.0,
            monthly_revenue_spark=[],
            monthly_profit_spark=[],
            monthly_orders_spark=[],
        )

    total_rev = float(df["revenue"].sum()) if "revenue" in df.columns else 0.0
    total_profit = float(df["profit"].sum()) if "profit" in df.columns else 0.0
    margin_pct = (total_profit / total_rev * 100.0) if total_rev > 0 else 0.0
    total_orders = len(df)
    aov = total_rev / total_orders if total_orders > 0 else 0.0
    churn_pct = float(df["churned"].mean() * 100.0) if "churned" in df.columns else 0.0
    avg_sat = (
        float(df["customer_satisfaction"].mean())
        if "customer_satisfaction" in df.columns
        else 0.0
    )

    rev_spark: list[float] = []
    profit_spark: list[float] = []
    orders_spark: list[int] = []
    rev_mom = 0.0
    orders_mom = 0.0

    if "order_month" in df.columns:
        monthly = (
            df.groupby("order_month", as_index=False)
            .agg(
                revenue=("revenue", "sum"),
                profit=("profit", "sum"),
                orders=("revenue", "count"),
            )
            .sort_values("order_month")
        )
        rev_spark = [round(float(v), 2) for v in monthly["revenue"].tolist()]
        profit_spark = [round(float(v), 2) for v in monthly["profit"].tolist()]
        orders_spark = [int(v) for v in monthly["orders"].tolist()]

        if len(monthly) >= 2:
            prev_rev = float(monthly["revenue"].iloc[-2])
            curr_rev = float(monthly["revenue"].iloc[-1])
            rev_mom = ((curr_rev - prev_rev) / prev_rev * 100.0) if prev_rev > 0 else 0.0

            prev_ord = float(monthly["orders"].iloc[-2])
            curr_ord = float(monthly["orders"].iloc[-1])
            orders_mom = ((curr_ord - prev_ord) / prev_ord * 100.0) if prev_ord > 0 else 0.0

    return KPISummary(
        total_revenue=round(total_rev, 2),
        revenue_mom_pct=round(rev_mom, 1),
        total_profit=round(total_profit, 2),
        profit_margin_pct=round(margin_pct, 1),
        total_orders=total_orders,
        orders_mom_pct=round(orders_mom, 1),
        avg_order_value=round(aov, 2),
        churn_rate_pct=round(churn_pct, 1),
        avg_satisfaction=round(avg_sat, 2),
        monthly_revenue_spark=rev_spark,
        monthly_profit_spark=profit_spark,
        monthly_orders_spark=orders_spark,
    )


def build_monthly_trend_chart(df: pd.DataFrame) -> go.Figure:
    """Build interactive Plotly monthly revenue & profit trend chart."""
    monthly = (
        df.groupby("order_month", as_index=False)
        .agg(revenue=("revenue", "sum"), profit=("profit", "sum"))
        .sort_values("order_month")
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=monthly["order_month"],
            y=monthly["revenue"],
            mode="lines+markers",
            name="Revenue ($)",
            fill="tozeroy",
            hovertemplate="<b>%{x}</b><br>Revenue: $%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=monthly["order_month"],
            y=monthly["profit"],
            mode="lines+markers",
            name="Net Profit ($)",
            hovertemplate="<b>%{x}</b><br>Profit: $%{y:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(
        margin=dict(l=10, r=10, t=20, b=10),
        height=320,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis_title=None,
        yaxis_title="USD ($)",
    )
    return fig


def build_category_revenue_chart(df: pd.DataFrame) -> go.Figure:
    """Build interactive Plotly horizontal bar chart of revenue and margin by category."""
    cat_df = (
        df.groupby("category", as_index=False)
        .agg(revenue=("revenue", "sum"), profit=("profit", "sum"), orders=("revenue", "count"))
        .sort_values("revenue", ascending=True)
    )
    cat_df["margin_pct"] = (cat_df["profit"] / cat_df["revenue"] * 100.0).round(1)
    fig = px.bar(
        cat_df,
        x="revenue",
        y="category",
        orientation="h",
        text=cat_df["revenue"].map(lambda v: f"${v:,.0f}"),
        hover_data={"profit": ":,.0f", "margin_pct": ":.1f", "orders": ":,"},
        labels={"revenue": "Revenue ($)", "category": "Category", "margin_pct": "Margin %"},
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(
        margin=dict(l=10, r=40, t=20, b=10),
        height=320,
        yaxis_title=None,
    )
    return fig


def build_branch_channel_chart(df: pd.DataFrame) -> go.Figure:
    """Build grouped Plotly bar chart comparing branches across sales channels."""
    bc_df = (
        df.groupby(["branch", "channel"], as_index=False)
        .agg(revenue=("revenue", "sum"))
    )
    fig = px.bar(
        bc_df,
        x="branch",
        y="revenue",
        color="channel",
        barmode="group",
        labels={"branch": "Branch", "revenue": "Revenue ($)", "channel": "Channel"},
    )
    fig.update_layout(
        margin=dict(l=10, r=10, t=20, b=10),
        height=320,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
        xaxis_title=None,
    )
    return fig


def build_churn_driver_chart(df: pd.DataFrame) -> go.Figure:
    """Compare key churn drivers (days since last order vs satisfaction) by churn status."""
    plot_df = df.copy()
    plot_df["Churn status"] = plot_df["churned"].map({0: "Retained", 1: "Churned"})
    summary = (
        plot_df.groupby(["channel", "Churn status"], as_index=False)
        .agg(customers=("churned", "count"))
    )
    # Convert to channel churn rates for crisp executive readability
    pivot = (
        plot_df.groupby("channel", as_index=False)
        .agg(
            churn_rate=("churned", lambda s: round(float(s.mean()) * 100.0, 1)),
            avg_tickets=("support_tickets", "mean"),
            orders=("churned", "count"),
        )
        .sort_values("churn_rate", ascending=False)
    )
    fig = px.bar(
        pivot,
        x="channel",
        y="churn_rate",
        text=pivot["churn_rate"].map(lambda v: f"{v:.1f}%"),
        hover_data={"avg_tickets": ":.2f", "orders": ":,"},
        labels={
            "channel": "Channel",
            "churn_rate": "Churn rate (%)",
            "avg_tickets": "Avg support tickets",
        },
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(
        margin=dict(l=10, r=10, t=20, b=10),
        height=320,
        xaxis_title=None,
        yaxis_range=[0, max(35.0, float(pivot["churn_rate"].max()) * 1.25)],
    )
    return fig
