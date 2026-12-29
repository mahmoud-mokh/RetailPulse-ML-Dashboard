# RetailPulse-ML-Dashboard — End-to-End Business Analytics & ML Web App

An end-to-end **Retail & E-Commerce Business Intelligence + Machine Learning** web application built with **Python, Pandas, Scikit-learn, XGBoost, Plotly, OpenPyXL, and Streamlit**. Designed for non-technical business owners and operations managers who want to turn messy CSV/Excel sales and customer records into clean KPI dashboards, formatted Excel reports, transparent ML benchmarks, and live browser predictions—without writing a single line of code.

---

## Key Features

1. **Automated Data Cleaning Pipeline + Audit Trail (`src/data_cleaning.py`)**
   - Ingests raw **CSV or Excel (`.xlsx`)** files (ships with a realistic 2,448-row multi-branch dataset containing intentional duplicates, missing values, negative durations, text inconsistencies, and extreme outliers).
   - Automatically normalizes categorical text labels, removes duplicate order IDs, fixes invalid negative operational values, imputes missing numeric (median) and categorical (mode) columns, and winsorizes extreme monetary outliers via configurable **IQR fencing**.
   - Surfaces a complete **Data Cleaning Audit** report with before/after per-column imputation strategies and 1-click cleaned CSV download.

2. **Interactive Executive KPI & EDA Dashboard (`src/analytics.py` + `src/exporter.py`)**
   - Dynamic sidebar slicers for **Order Date Range**, **Branch**, **Product Category**, **Sales Channel**, and **Customer Segment** with 1-click filter reset.
   - **6 Executive KPI Cards** with monthly sparklines (`Total Revenue` + MoM %, `Net Profit` + Margin %, `Total Orders` + MoM %, `Average Order Value`, `Customer Churn Rate`, and `Customer Satisfaction`).
   - Interactive **Plotly** charts inside titled dashboard cards: Monthly Revenue & Net Profit trend, Category Revenue & Margin ranking, Branch × Channel sales mix, and Channel Churn Exposure.
   - **1-Click Multi-Sheet Excel Export (`.xlsx`)** styled with `openpyxl` (`Executive KPIs`, `Branch Summary`, `Filtered Orders`, and `Data Cleaning Audit`) plus filtered CSV export.

3. **Transparent ML Model Lab (`src/ml_pipeline.py`)**
   - Leak-free `Scikit-learn` `Pipeline` + `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`) with automatic class-imbalance handling (`scale_pos_weight` / `class_weight="balanced"`).
   - Supports two business modeling modes:
     - **Customer Churn Prediction (Classification):** Benchmarks **XGBoost**, **Random Forest**, and **Logistic Regression** across `Accuracy`, `F1-Score`, `ROC-AUC`, `Precision`, `Recall`, ROC Curve overlays, Confusion Matrix, and Top-12 Feature Importance.
     - **Order Revenue Forecasting (Regression):** Benchmarks **XGBoost**, **Random Forest**, and **Linear Regression** across `R²`, `RMSE ($)`, `MAE ($)`, Actual vs. Predicted scatter, and Feature Importance.

4. **Non-Technical Live Browser Predictions**
   - **Single "What-If" Simulator:** Interactive form outputting live churn probability, risk tier (`High Risk` / `Medium Risk` / `Low Risk`), and tailored retention playbooks (or estimated order revenue in Regression mode).
   - **Batch CSV / Excel Scoring:** Includes 1-click **"Load sample batch (25 customers)"** and downloadable template; scores uploaded files instantly and exports enriched predictions to styled **Excel (`.xlsx`)** or **CSV**.

---

## Verified Benchmark Results (Bundled Dataset: 2,448 Raw → 2,400 Clean Orders)

### Automated Data Cleaning Audit
- **Duplicates removed:** `48` exact duplicate order rows
- **Missing values imputed:** `261` cells across `discount_pct`, `customer_satisfaction`, `shipping_days`, `channel`
- **Outliers & anomalies fixed:** `205` IQR monetary outliers winsorized, `10` negative shipping durations fixed, `35` branch labels standardized

### Holdout ML Leaderboard (80/20 Split)

**Customer Churn Classification (Class-Balanced):**

| Model | Accuracy | F1-Score | ROC-AUC | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| **XGBoost** | **87.9%** | 0.623 | **0.889** | 0.571 | 0.686 |
| **Random Forest** | 87.3% | **0.626** | 0.887 | 0.548 | 0.729 |
| **Logistic Regression** | 81.7% | 0.551 | 0.886 | 0.429 | **0.771** |

**Order Revenue Regression:**

| Model | R² | RMSE ($) | MAE ($) |
| --- | ---: | ---: | ---: |
| **XGBoost** | **0.996** | **$14.63** | $8.13 |
| **Random Forest** | 0.995 | $16.78 | **$7.44** |
| **Linear Regression** | 0.876 | $85.90 | $58.68 |

---

## Project Structure

```text
RetailPulse-ML-Dashboard/
├── app.py                        # Streamlit web application (KPIs, Cleaning Audit, ML Lab, Predictions)
├── .streamlit/
│   └── config.toml               # Light/Dark dual-mode executive BI theme configuration
├── data/
│   ├── retail_pulse_raw.csv      # Realistic 2,448-row raw dataset with controlled noise
│   └── sample_batch_customers.csv# 25-row unlabeled sample batch for instant live scoring
├── src/
│   ├── data_generator.py         # Synthetic multi-branch retail & churn dataset generator
│   ├── data_cleaning.py          # Automated CSV/Excel cleaning pipeline & audit report
│   ├── analytics.py              # Dynamic slicers, KPI calculations, and Plotly chart builders
│   ├── exporter.py               # Styled multi-sheet Excel (.xlsx) & CSV export utilities
│   └── ml_pipeline.py            # Scikit-learn + XGBoost training, diagnostics & scoring
├── tests/
│   ├── test_pipeline.py          # Unit tests for cleaning, KPIs, Excel export & ML models
│   └── test_app.py               # Headless Streamlit AppTest smoke test across all 4 views
├── requirements.txt
└── README.md
```

---

## Quick Start (Local)

### 1. Clone & Create Virtual Environment
```bash
git clone https://github.com/mahmoud-mokh/RetailPulse-ML-Dashboard.git
cd RetailPulse-ML-Dashboard
python -m venv .venv
```

Activate the environment:
- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit Dashboard
```bash
streamlit run app.py
```

### 4. Run Automated Tests
```bash
pytest -v tests/
```

---

## Author
**Mahmoud Mokhtar** — AI & Machine Learning Engineer  
GitHub: [mahmoud-mokh](https://github.com/mahmoud-mokh)
