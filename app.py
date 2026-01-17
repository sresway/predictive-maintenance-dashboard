import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Predictive Maintenance Dashboard", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv("equipment_failure_data.csv")

@st.cache_resource
def load_model():
    model = joblib.load("models/rf_model.joblib")
    with open("models/feature_columns.json", "r") as f:
        feature_cols = json.load(f)
    return model, feature_cols

def risk_bucket(score: float) -> str:
    if score < 0.30:
        return "Low"
    elif score < 0.60:
        return "Medium"
    return "High"

df = load_data()
model, feature_cols = load_model()

# Ensure expected columns exist
missing = [c for c in feature_cols if c not in df.columns]
if missing:
    st.error(f"Dataset is missing required columns: {missing}")
    st.stop()

X = df[feature_cols].copy()
df["failure_risk_score"] = model.predict_proba(X)[:, 1]
df["risk_level"] = df["failure_risk_score"].apply(risk_bucket)

st.title("Predictive Maintenance & Failure Risk Dashboard")
st.caption("Predicts whether equipment is likely to fail within the next 14 days and translates risk into operational tiers.")

# ---- Sidebar filters ----
st.sidebar.header("Filters")
risk_filter = st.sidebar.multiselect(
    "Risk Level",
    options=["Low", "Medium", "High"],
    default=["High", "Medium", "Low"]
)

min_score = st.sidebar.slider("Minimum Risk Score", 0.0, 1.0, 0.0, 0.01)

max_maint_days = int(df["days_since_last_maintenance"].max())
maint_threshold = st.sidebar.slider("Minimum Days Since Last Maintenance", 0, max_maint_days, 0, 1)

filtered = df[
    (df["risk_level"].isin(risk_filter)) &
    (df["failure_risk_score"] >= min_score) &
    (df["days_since_last_maintenance"] >= maint_threshold)
].copy()

# ---- KPI row ----
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Assets", f"{len(df):,}")
col2.metric("Filtered Assets", f"{len(filtered):,}")
col3.metric("High Risk Assets", f"{(df['risk_level'] == 'High').sum():,}")
col4.metric("Avg Risk Score (Filtered)", f"{filtered['failure_risk_score'].mean():.2f}" if len(filtered) else "N/A")

st.divider()

# ---- Charts + table ----
left, right = st.columns([1, 1])

with left:
    st.subheader("Risk Level Distribution (Filtered)")
    risk_counts = filtered["risk_level"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0)
    st.bar_chart(risk_counts)

with right:
    st.subheader("Top High-Risk Assets")
    cols = ["equipment_id", "failure_risk_score", "risk_level", "days_since_last_maintenance",
            "avg_daily_usage_hours", "temperature_fluctuation", "vibration_level", "operating_age_years"]
    show_cols = [c for c in cols if c in filtered.columns]
    top = filtered.sort_values("failure_risk_score", ascending=False).head(25)[show_cols]
    st.dataframe(top, use_container_width=True)

st.subheader("Filtered Dataset")
st.dataframe(filtered, use_container_width=True)

# ---- Download button ----
csv = filtered.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download Filtered Results (CSV)",
    data=csv,
    file_name="filtered_equipment_risk.csv",
    mime="text/csv"
)
