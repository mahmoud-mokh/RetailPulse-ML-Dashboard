"""Realistic synthetic Retail & E-Commerce dataset generator with controlled raw-data noise."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BRANCHES = ["Cairo", "Alexandria", "Giza", "Riyadh", "Dubai"]
CATEGORIES = ["Electronics", "Fashion", "Home & Living", "Beauty & Care", "Sports"]
CHANNELS = ["Website", "Mobile App", "In-Store", "Marketplace"]
SEGMENTS = ["VIP", "Regular", "New", "At-Risk"]

CATEGORY_PRICE_PARAMS: dict[str, tuple[float, float, float]] = {
    # (mean_unit_price, std_unit_price, base_margin)
    "Electronics": (260.0, 95.0, 0.24),
    "Fashion": (68.0, 26.0, 0.44),
    "Home & Living": (115.0, 42.0, 0.36),
    "Beauty & Care": (48.0, 18.0, 0.52),
    "Sports": (92.0, 34.0, 0.38),
}

BRANCH_WEIGHTS = [0.30, 0.16, 0.16, 0.20, 0.18]
CATEGORY_WEIGHTS = [0.24, 0.25, 0.20, 0.17, 0.14]
CHANNEL_WEIGHTS = [0.34, 0.31, 0.21, 0.14]


def generate_retail_dataset(
    n_rows: int = 2400,
    seed: int = 42,
    inject_dirty_records: bool = True,
) -> pd.DataFrame:
    """Generate realistic multi-branch retail orders & customer churn features."""
    rng = np.random.default_rng(seed)

    # 18 months of daily dates with realistic Q4 / Ramadan-style seasonality
    dates = pd.date_range("2025-07-01", "2026-12-25", freq="D")
    month_weights = np.array(
        [1.35 if d.month in (11, 12) else (1.18 if d.month in (3, 4) else 1.0) for d in dates]
    )
    month_weights = month_weights / month_weights.sum()
    order_dates = rng.choice(dates, size=n_rows, p=month_weights)

    branches = rng.choice(BRANCHES, size=n_rows, p=BRANCH_WEIGHTS)
    categories = rng.choice(CATEGORIES, size=n_rows, p=CATEGORY_WEIGHTS)
    channels = rng.choice(CHANNELS, size=n_rows, p=CHANNEL_WEIGHTS)

    unit_prices = np.empty(n_rows, dtype=float)
    margins = np.empty(n_rows, dtype=float)
    for idx, cat in enumerate(categories):
        mean_p, std_p, base_m = CATEGORY_PRICE_PARAMS[cat]
        # Regional price lift for Riyadh/Dubai
        regional_mult = 1.15 if branches[idx] in ("Riyadh", "Dubai") else 1.0
        unit_prices[idx] = max(12.0, rng.normal(mean_p * regional_mult, std_p * 0.7))
        margins[idx] = np.clip(rng.normal(base_m, 0.04), 0.12, 0.65)

    quantities = rng.choice([1, 2, 3, 4, 5], size=n_rows, p=[0.46, 0.27, 0.15, 0.08, 0.04])
    discount_pct = np.round(
        np.clip(rng.beta(1.5, 9.0, size=n_rows) * 0.45, 0.0, 0.40), 3
    )

    gross_sales = unit_prices * quantities
    revenue = np.round(gross_sales * (1.0 - discount_pct), 2)
    profit = np.round(revenue * margins - (discount_pct * gross_sales * 0.25), 2)

    # Customer behavioral features
    tenure_months = rng.integers(1, 49, size=n_rows)
    order_frequency = np.clip(
        rng.poisson(lam=np.maximum(1.2, tenure_months / 4.0)) + 1, 1, 36
    )
    days_since_last_order = np.clip(
        np.round(rng.exponential(scale=34.0, size=n_rows)).astype(int), 1, 180
    )
    support_tickets = rng.poisson(lam=1.1, size=n_rows)
    shipping_days = np.clip(
        np.where(
            channels == "In-Store",
            0,
            np.round(rng.normal(loc=3.4, scale=1.5, size=n_rows)),
        ),
        0,
        14,
    ).astype(float)
    return_rate = np.round(np.clip(rng.beta(1.3, 8.5, size=n_rows), 0.0, 0.65), 3)

    # Satisfaction inversely correlated with shipping delays, support tickets, and returns
    sat_raw = (
        4.45
        - 0.28 * support_tickets
        - 0.11 * np.maximum(0, shipping_days - 2)
        - 1.45 * return_rate
        + rng.normal(0.0, 0.45, size=n_rows)
    )
    customer_satisfaction = np.round(np.clip(sat_raw, 1.0, 5.0), 1)

    avg_order_value = np.round(
        np.clip(revenue * rng.normal(1.0, 0.18, size=n_rows), 15.0, 2500.0), 2
    )

    # Realistic churn log-odds model (~26-30% churn rate, learnable by ML models)
    channel_risk = np.where(channels == "Marketplace", 0.55, np.where(channels == "Mobile App", -0.35, 0.0))
    logits = (
        -2.35
        + 0.036 * days_since_last_order
        + 0.62 * support_tickets
        - 0.85 * (customer_satisfaction - 3.0)
        + 3.10 * return_rate
        - 0.045 * tenure_months
        - 0.12 * np.minimum(order_frequency, 15)
        + 0.15 * np.maximum(0, shipping_days - 4)
        + channel_risk
        + rng.normal(0.0, 0.55, size=n_rows)
    )
    churn_prob = 1.0 / (1.0 + np.exp(-logits))
    churned = (rng.random(n_rows) < churn_prob).astype(int)

    # Derive readable customer segment
    segments = np.where(
        (tenure_months >= 18) & (avg_order_value >= 220) & (order_frequency >= 6),
        "VIP",
        np.where(
            days_since_last_order >= 65,
            "At-Risk",
            np.where(tenure_months <= 4, "New", "Regular"),
        ),
    )

    df = pd.DataFrame(
        {
            "order_id": [f"ORD-{100001 + i}" for i in range(n_rows)],
            "customer_id": [f"CUST-{20001 + int(rng.integers(0, 1400))}" for _ in range(n_rows)],
            "order_date": pd.to_datetime(order_dates).strftime("%Y-%m-%d"),
            "branch": branches,
            "category": categories,
            "channel": channels,
            "customer_segment": segments,
            "unit_price": np.round(unit_prices, 2),
            "quantity": quantities,
            "discount_pct": discount_pct,
            "revenue": revenue,
            "profit": profit,
            "shipping_days": shipping_days,
            "tenure_months": tenure_months,
            "order_frequency": order_frequency,
            "days_since_last_order": days_since_last_order,
            "support_tickets": support_tickets,
            "return_rate": return_rate,
            "customer_satisfaction": customer_satisfaction,
            "avg_order_value": avg_order_value,
            "churned": churned,
        }
    )

    if not inject_dirty_records:
        return df

    # --- Inject realistic raw business spreadsheet defects for the Cleaning Audit ---
    # 1. Missing values (~2.5-3.5% across selected columns)
    for col, frac in (
        ("discount_pct", 0.03),
        ("customer_satisfaction", 0.035),
        ("shipping_days", 0.025),
        ("channel", 0.015),
    ):
        miss_idx = rng.choice(df.index, size=int(n_rows * frac), replace=False)
        df.loc[miss_idx, col] = np.nan

    # 2. Text whitespace / casing noise
    noisy_branch_idx = rng.choice(df.index, size=35, replace=False)
    df.loc[noisy_branch_idx, "branch"] = (
        " " + df.loc[noisy_branch_idx, "branch"].str.lower() + " "
    )

    # 3. Realistic data-entry outliers (e.g. decimal typo 10x price or negative shipping)
    outlier_price_idx = rng.choice(df.index, size=18, replace=False)
    df.loc[outlier_price_idx, "unit_price"] = np.round(
        df.loc[outlier_price_idx, "unit_price"] * 12.0, 2
    )
    df.loc[outlier_price_idx, "revenue"] = np.round(
        df.loc[outlier_price_idx, "unit_price"] * df.loc[outlier_price_idx, "quantity"], 2
    )
    neg_ship_idx = rng.choice(df.index, size=10, replace=False)
    df.loc[neg_ship_idx, "shipping_days"] = -2.0

    # 4. Exact duplicate order rows (~2%)
    dup_rows = df.sample(n=48, random_state=seed)
    df = pd.concat([df, dup_rows], ignore_index=True)

    # Shuffle rows for realism
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def generate_sample_batch_customers(n_rows: int = 25, seed: int = 99) -> pd.DataFrame:
    """Generate an unlabeled customer batch CSV for 1-click live batch scoring demos."""
    df = generate_retail_dataset(n_rows=n_rows, seed=seed, inject_dirty_records=False)
    cols = [
        "customer_id",
        "branch",
        "category",
        "channel",
        "customer_segment",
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
    return df[cols].reset_index(drop=True)


def save_bundled_datasets(data_dir: Path) -> tuple[Path, Path]:
    """Generate and persist bundled raw dataset and sample batch prediction CSV."""
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_path = data_dir / "retail_pulse_raw.csv"
    batch_path = data_dir / "sample_batch_customers.csv"

    raw_df = generate_retail_dataset(n_rows=2400, seed=42, inject_dirty_records=True)
    raw_df.to_csv(raw_path, index=False)

    batch_df = generate_sample_batch_customers(n_rows=25, seed=99)
    batch_df.to_csv(batch_path, index=False)

    return raw_path, batch_path
