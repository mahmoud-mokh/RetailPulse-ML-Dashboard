# RetailPulse-ML-Dashboard — End-to-End Business Analytics & ML Web App

An end-to-end **Retail & E-Commerce Analytics + Machine Learning** web application built with **Python, Scikit-learn/XGBoost, Plotly, and Streamlit**. Designed for non-technical business owners who have raw CSV/Excel sales and customer files and want clear KPIs, visual trends, and live ML predictions in a browser—without touching code.

> **Status:** Active build — automated data cleaning, KPI dashboard, and ML prediction pipeline in active development.

---

## Business Problem Solved
Small and mid-sized retail businesses keep sales, branch, and customer records in messy spreadsheets. They need:
1. **Automated Data Cleaning** — Handle missing values, duplicate orders, and outliers cleanly.
2. **Executive KPI Dashboard** — Track revenue, growth, category/branch performance, and export filtered views to Excel.
3. **Transparent ML Modeling** — Compare multiple models (`Random Forest`, `XGBoost`, `Logistic/Linear Regression`) with clear evaluation metrics and feature importance.
4. **Live Browser Predictions** — Interactive "What-If" predictor and batch CSV scoring so staff can use the model without Python.

---

## Planned Architecture & Core Features
- **Data Cleaning Pipeline (`Pandas`):** Automated ingestion, validation, missing-value handling, and cleaning summary report for CSV/Excel files.
- **Interactive KPI & EDA Dashboard (`Streamlit + Plotly`):** Dynamic slicers (date, branch, category, channel), 5+ executive KPI cards, interactive charts, and 1-click Excel/CSV export.
- **End-to-End ML Pipeline (`Scikit-learn / XGBoost`):** Train/test split, model comparison table (`Accuracy`, `F1-Score`, `ROC-AUC` / `R²`), and visual feature importance.
- **Non-Technical Prediction Tab:** Single-record form + batch CSV upload returning predictions and downloadable results.

---

## Tech Stack
- **Language:** Python 3.10+
- **Data & ML:** Pandas, NumPy, Scikit-learn, XGBoost
- **Visualization & UI:** Streamlit, Plotly, OpenPyXL
- **Deployment:** Streamlit Community Cloud

---

## Author
**Mahmoud Mokhtar** — AI & Machine Learning Engineer  
GitHub: [mahmoud-mokh](https://github.com/mahmoud-mokh)