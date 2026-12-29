"""1-Click Excel (.xlsx) and CSV export utilities for filtered dashboards & ML batch scores."""

from __future__ import annotations

import io

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from src.analytics import KPISummary
from src.data_cleaning import CleaningAuditReport

HEADER_FILL = PatternFill(start_color="1D4ED8", end_color="1D4ED8", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True, size=11)


def _style_worksheet(ws) -> None:
    """Apply clean header styling, autofilter, and auto-sized column widths."""
    if ws.max_row < 1 or ws.max_column < 1:
        return

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    for cell in ws[1]:
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for col_idx in range(1, ws.max_column + 1):
        col_letter = get_column_letter(col_idx)
        max_len = 10
        for row_idx in range(1, min(ws.max_row + 1, 200)):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is not None:
                max_len = max(max_len, min(len(str(val)) + 3, 42))
        ws.column_dimensions[col_letter].width = max_len


def export_dashboard_to_excel(
    filtered_df: pd.DataFrame,
    kpis: KPISummary,
    audit_report: CleaningAuditReport | None = None,
) -> bytes:
    """Build a multi-sheet executive Excel workbook with filtered data, KPIs, and audit summary."""
    output = io.BytesIO()

    kpi_df = pd.DataFrame(
        [
            {"KPI": "Total Revenue ($)", "Value": kpis.total_revenue},
            {"KPI": "Revenue MoM Change (%)", "Value": kpis.revenue_mom_pct},
            {"KPI": "Total Net Profit ($)", "Value": kpis.total_profit},
            {"KPI": "Profit Margin (%)", "Value": kpis.profit_margin_pct},
            {"KPI": "Total Orders", "Value": kpis.total_orders},
            {"KPI": "Average Order Value ($)", "Value": kpis.avg_order_value},
            {"KPI": "Customer Churn Rate (%)", "Value": kpis.churn_rate_pct},
            {"KPI": "Average Satisfaction (1-5)", "Value": kpis.avg_satisfaction},
        ]
    )

    branch_df = (
        filtered_df.groupby("branch", as_index=False)
        .agg(
            orders=("revenue", "count"),
            revenue=("revenue", "sum"),
            profit=("profit", "sum"),
            churn_rate_pct=("churned", lambda s: round(float(s.mean()) * 100.0, 2)),
        )
        .sort_values("revenue", ascending=False)
        if not filtered_df.empty and {"branch", "revenue", "profit", "churned"}.issubset(filtered_df.columns)
        else pd.DataFrame()
    )

    export_rows = filtered_df.copy()
    if "order_date" in export_rows.columns:
        export_rows["order_date"] = pd.to_datetime(export_rows["order_date"]).dt.strftime("%Y-%m-%d")

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        kpi_df.to_excel(writer, sheet_name="Executive KPIs", index=False)
        if not branch_df.empty:
            branch_df.to_excel(writer, sheet_name="Branch Summary", index=False)
        export_rows.to_excel(writer, sheet_name="Filtered Orders", index=False)
        if audit_report is not None:
            audit_report.to_summary_dataframe().to_excel(
                writer, sheet_name="Data Cleaning Audit", index=False
            )

        for sheet in writer.book.worksheets:
            _style_worksheet(sheet)

    return output.getvalue()


def export_dataframe_to_excel(df: pd.DataFrame, sheet_name: str = "Predictions") -> bytes:
    """Export any DataFrame (e.g. batch ML predictions) to a cleanly formatted Excel file."""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name=sheet_name, index=False)
        _style_worksheet(writer.book[sheet_name])
    return output.getvalue()
