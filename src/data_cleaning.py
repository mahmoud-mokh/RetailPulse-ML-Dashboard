"""Automated retail data ingestion, validation, cleaning, and audit reporting."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_ANALYTICS_COLUMNS = {
    "order_date",
    "branch",
    "category",
    "channel",
    "revenue",
    "profit",
}

TEXT_COLUMNS_TO_NORMALIZE = ("branch", "category", "channel", "customer_segment")
OUTLIER_CLIP_COLUMNS = ("unit_price", "revenue", "profit", "avg_order_value")


@dataclass
class ColumnMissingAudit:
    column: str
    missing_before: int
    missing_after: int
    strategy: str


@dataclass
class CleaningAuditReport:
    """Structured audit summary of every automated data-cleaning action."""

    rows_raw: int
    rows_clean: int
    columns_count: int
    duplicates_removed: int
    missing_values_filled: int
    outliers_capped: int
    negative_values_fixed: int
    text_values_standardized: int
    date_parse_failures: int
    column_audits: list[ColumnMissingAudit] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_summary_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {"Audit metric": "Raw rows ingested", "Value": self.rows_raw},
                {"Audit metric": "Clean rows retained", "Value": self.rows_clean},
                {"Audit metric": "Duplicate rows removed", "Value": self.duplicates_removed},
                {"Audit metric": "Missing values imputed", "Value": self.missing_values_filled},
                {"Audit metric": "IQR outliers winsorized", "Value": self.outliers_capped},
                {"Audit metric": "Invalid negative values fixed", "Value": self.negative_values_fixed},
                {"Audit metric": "Text labels standardized", "Value": self.text_values_standardized},
                {"Audit metric": "Unparseable dates dropped", "Value": self.date_parse_failures},
            ]
        )


def load_tabular_file(filename: str, data: bytes) -> pd.DataFrame:
    """Load CSV or Excel (.xlsx/.xls) bytes into a pandas DataFrame."""
    ext = Path(filename).suffix.lower()
    if ext == ".csv":
        for encoding in ("utf-8-sig", "utf-8", "cp1256", "latin-1"):
            try:
                return pd.read_csv(io.BytesIO(data), encoding=encoding)
            except UnicodeDecodeError:
                continue
        raise ValueError(f"Unable to decode CSV file '{filename}'.")
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(io.BytesIO(data), engine="openpyxl")
    raise ValueError(f"Unsupported file format '{ext}'. Upload a .csv or .xlsx file.")


def clean_retail_dataframe(
    raw_df: pd.DataFrame,
    iqr_multiplier: float = 3.0,
) -> tuple[pd.DataFrame, CleaningAuditReport]:
    """Run an automated, auditable cleaning pipeline on raw retail/e-commerce data.

    Steps:
    1. Normalize column names & strip/title-case categorical text labels.
    2. Remove exact duplicates (and duplicate order_id rows if present).
    3. Parse order_date safely and drop unparseable date rows.
    4. Fix invalid negative durations/prices (e.g., negative shipping_days).
    5. Impute missing numeric values (median) and categorical values (mode).
    6. Winsorize extreme numeric outliers via IQR fencing.
    """
    df = raw_df.copy()
    rows_raw = len(df)
    notes: list[str] = []

    # Standardize column names cleanly
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    # 1. Text normalization on key categorical columns
    text_standardized = 0
    for col in TEXT_COLUMNS_TO_NORMALIZE:
        if col in df.columns:
            before = df[col].astype("string")
            cleaned_col = df[col].astype("string").str.strip()
            # Preserve intentional acronyms like VIP and title-case others cleanly
            normalized = cleaned_col.apply(
                lambda x: x
                if pd.isna(x) or x.upper() in ("VIP",)
                else (" ".join(w.capitalize() if w.lower() != "&" else "&" for w in x.split()))
            )
            # Handle hyphenated labels like In-Store / At-Risk cleanly
            normalized = normalized.str.replace("In-store", "In-Store", regex=False).str.replace(
                "At-risk", "At-Risk", regex=False
            )
            changed = int((before.fillna("") != normalized.fillna("")).sum())
            text_standardized += changed
            df[col] = normalized.where(df[col].notna(), np.nan)

    # 2. Remove duplicates
    dup_before = len(df)
    if "order_id" in df.columns:
        df = df.drop_duplicates(subset=["order_id"], keep="first")
    else:
        df = df.drop_duplicates(keep="first")
    duplicates_removed = dup_before - len(df)
    if duplicates_removed:
        notes.append(f"Removed {duplicates_removed} duplicate order record(s).")

    # 3. Parse order_date if present
    date_parse_failures = 0
    if "order_date" in df.columns:
        parsed_dates = pd.to_datetime(df["order_date"], errors="coerce")
        date_parse_failures = int(parsed_dates.isna().sum())
        df["order_date"] = parsed_dates
        if date_parse_failures:
            df = df.dropna(subset=["order_date"])
            notes.append(f"Dropped {date_parse_failures} row(s) with invalid order_date.")

    # 4. Fix invalid negative values in strictly non-negative operational columns
    negative_fixed = 0
    for non_neg_col in ("shipping_days", "unit_price", "quantity", "tenure_months", "days_since_last_order"):
        if non_neg_col in df.columns and pd.api.types.is_numeric_dtype(df[non_neg_col]):
            neg_mask = df[non_neg_col] < 0
            count = int(neg_mask.sum())
            if count > 0:
                negative_fixed += count
                df.loc[neg_mask, non_neg_col] = np.nan

    # 5. Missing value imputation with per-column audit trail
    column_audits: list[ColumnMissingAudit] = []
    total_missing_filled = 0

    for col in df.columns:
        missing_before = int(df[col].isna().sum())
        if missing_before == 0:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            median_val = float(df[col].median()) if df[col].notna().any() else 0.0
            df[col] = df[col].fillna(median_val)
            strategy = f"Median ({median_val:.2f})"
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            continue
        else:
            mode_series = df[col].dropna().mode()
            fill_val = str(mode_series.iloc[0]) if not mode_series.empty else "Unknown"
            df[col] = df[col].fillna(fill_val)
            strategy = f"Mode ('{fill_val}')"

        missing_after = int(df[col].isna().sum())
        filled = missing_before - missing_after
        total_missing_filled += filled
        column_audits.append(
            ColumnMissingAudit(
                column=col,
                missing_before=missing_before,
                missing_after=missing_after,
                strategy=strategy,
            )
        )

    # 6. IQR outlier winsorization on monetary columns
    outliers_capped = 0
    for col in OUTLIER_CLIP_COLUMNS:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            q1 = float(df[col].quantile(0.25))
            q3 = float(df[col].quantile(0.75))
            iqr = q3 - q1
            if iqr <= 0:
                continue
            upper = q3 + iqr_multiplier * iqr
            lower = max(0.0, q1 - iqr_multiplier * iqr) if col != "profit" else (q1 - iqr_multiplier * iqr)
            mask = (df[col] > upper) | (df[col] < lower)
            count = int(mask.sum())
            if count > 0:
                outliers_capped += count
                df[col] = df[col].clip(lower=lower, upper=upper).round(2)

    if outliers_capped:
        notes.append(
            f"Winsorized {outliers_capped} extreme monetary outlier(s) using {iqr_multiplier:.1f}x IQR bounds."
        )

    # Ensure clean derived columns for dashboarding
    if "revenue" in df.columns and "profit" in df.columns:
        df["profit_margin_pct"] = np.where(
            df["revenue"] > 0, np.round((df["profit"] / df["revenue"]) * 100.0, 2), 0.0
        )
    if "order_date" in df.columns:
        df["order_month"] = df["order_date"].dt.to_period("M").astype(str)

    df = df.reset_index(drop=True)

    report = CleaningAuditReport(
        rows_raw=rows_raw,
        rows_clean=len(df),
        columns_count=len(df.columns),
        duplicates_removed=duplicates_removed,
        missing_values_filled=total_missing_filled,
        outliers_capped=outliers_capped,
        negative_values_fixed=negative_fixed,
        text_values_standardized=text_standardized,
        date_parse_failures=date_parse_failures,
        column_audits=column_audits,
        notes=notes,
    )
    return df, report
