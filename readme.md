# Predictive Maintenance & Failure Risk Dashboard

An end-to-end data science portfolio project that predicts whether operational equipment is likely to fail within the next 14 days and translates model outputs into actionable risk tiers (Low / Medium / High). The project spans the full data science lifecycle, including data simulation, exploratory data analysis (EDA), model training and evaluation, and deployment via an interactive Streamlit dashboard.

## Why this project
Operational teams rely on early warning signals to reduce downtime, prevent service disruptions, and avoid costly equipment failures. This project simulates realistic maintenance and sensor patterns and applies machine learning to support preventative maintenance decision-making.

## Key Insights
- Equipment with longer maintenance gaps and unstable operating conditions exhibits the highest short-term failure risk.
- A Random Forest classifier can reliably identify high-risk assets up to 14 days in advance.
- Translating raw model probabilities into Low / Medium / High risk tiers makes predictions usable for operational decision-making.
- The Streamlit dashboard enables maintenance prioritization and CSV export for planning and reporting.

## What I built
- Synthetic dataset representing equipment usage and operating conditions
- Exploratory Data Analysis (EDA) to validate drivers of failure risk and class imbalance
- Random Forest classifier to predict failure within a 14-day window
- Model evaluation using a classification report and confusion matrix
- Risk score translation into operational risk tiers
- Streamlit dashboard with filters, KPIs, high-risk asset table, and CSV export

## Dataset (Synthetic)
Each row represents an equipment record with features such as:
- avg_daily_usage_hours
- days_since_last_maintenance
- temperature_fluctuation
- vibration_level
- operating_age_years

Target variable:
- failure_within_14_days (1 = failure likely within 14 days, 0 = not likely)

## Model
- Algorithm: RandomForestClassifier (scikit-learn)
- Output: failure probability (risk score) and operational risk tier
- Evaluation: classification report and confusion matrix (see notebook)

## Dashboard
The Streamlit application includes:
- Risk level filters (Low / Medium / High)
- Minimum risk score and maintenance-gap filters
- KPIs for total assets, filtered assets, high-risk count, and average risk score
- High-risk asset table for operational action
- CSV export of filtered results

## How to run locally

### 1) Install dependencies
```bash
python3 -m pip install numpy pandas scikit-learn matplotlib seaborn joblib streamlit

streamlit run app.py
