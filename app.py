"""Streamlit Dashboard: Operations Anomaly Monitor & Statistical Insights (UCI Bike Sharing)."""

from __future__ import annotations

import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from src.anomaly_engine import DB_PATH, build_ops_warehouse, detect_daily_anomalies, run_statistical_tests
from src.incident_rag import IncidentRAG

load_dotenv()

st.set_page_config(page_title="Ops Anomaly Detector & RAG Digest", page_icon="🚨", layout="wide")

if not DB_PATH.exists():
    with st.spinner("Loading UCI Bike Sharing data (17,379 hourly + 731 daily rows) into DuckDB..."):
        build_ops_warehouse(db_path=DB_PATH)

df = detect_daily_anomalies(DB_PATH)
stat_results = run_statistical_tests(DB_PATH)
anomalies = df[df["is_anomaly"]].sort_values("pct_deviation")

st.title("🚨 Operations Demand Anomaly Detector & RAG Incident Brief")
st.caption("Real UCI Capital Bikeshare dataset (3.29M+ total rides across 731 days / 17,379 hours) • DuckDB + Isolation Forest + SciPy + RAG.")

with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input(
        "Gemini API Key (optional)",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
    )
    st.divider()
    st.write(f"**Daily Records:** {len(df):,}")
    st.write(f"**Flagged Anomalies:** {len(anomalies)}")

tab1, tab2 = st.tabs(["1. Anomaly Monitor & RAG Brief", "2. Statistical Hypothesis Testing"])

with tab1:
    total_rides = int(df["cnt"].sum())
    worst_row = anomalies.iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Rides Analyzed", f"{total_rides:,}")
    c2.metric("Daily Average Rides", f"{int(df['cnt'].mean()):,}")
    c3.metric("Anomalies Detected", f"{len(anomalies)}")
    c4.metric("Largest Drop", f"{worst_row['pct_deviation']:.1f}% ({pd.to_datetime(worst_row['dteday']).strftime('%Y-%m-%d')})")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["dteday"], y=df["cnt"], mode="lines", name="Daily Rides", line=dict(width=1.5)))
    fig.add_trace(go.Scatter(x=df["dteday"], y=df["expected_cnt"], mode="lines", name="Rolling Baseline", line=dict(dash="dot", width=1.5)))
    fig.add_trace(
        go.Scatter(
            x=anomalies["dteday"],
            y=anomalies["cnt"],
            mode="markers",
            name="Flagged Anomaly",
            marker=dict(color="red", size=9),
        )
    )
    fig.update_layout(title="Daily Ridership vs. Rolling Baseline (Red = Flagged Anomalies)", height=420)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("RAG Executive Incident Brief Generator")
    anom_dates = anomalies["dteday"].dt.strftime("%Y-%m-%d").tolist()
    selected_date = st.selectbox("Inspect Flagged Anomaly Date:", anom_dates)
    row = anomalies[anomalies["dteday"].dt.strftime("%Y-%m-%d") == selected_date].iloc[0]

    rag = IncidentRAG(api_key=api_key.strip() or None)
    brief_out = rag.generate_brief(row)
    st.info(brief_out["brief"])

    st.dataframe(
        anomalies[["dteday", "cnt", "expected_cnt", "pct_deviation", "z_score", "weather_label", "anomaly_type"]],
        use_container_width=True,
    )

with tab2:
    st.subheader("Welch's t-Tests: Segment Behavior & Weather Impact")
    cas = stat_results["casual_weekend_vs_workday"]
    reg = stat_results["registered_workday_vs_weekend"]
    wx = stat_results["weather_clear_vs_rain"]

    s1, s2, s3 = st.columns(3)
    s1.metric("Casual Riders (Weekend vs Workday)", f"{cas['lift_pct']:+.1f}%", f"p = {cas['p_value']:.2e}")
    s2.metric("Registered Riders (Workday vs Weekend)", f"{reg['lift_pct']:+.1f}%", f"p = {reg['p_value']:.2e}")
    s3.metric("Rain/Snow Impact vs Clear Weather", f"-{wx['drop_pct']:.1f}%", f"p = {wx['p_value']:.2e}")

    hourly = stat_results["hourly_profile"]
    fig_hr = px.line(
        hourly,
        x="hr",
        y="avg_registered",
        color="day_type",
        markers=True,
        title="Hourly Registered Commuter Ridership: Working Day vs. Weekend/Holiday",
        labels={"hr": "Hour of Day", "avg_registered": "Avg Registered Rides/Hr"},
    )
    st.plotly_chart(fig_hr, use_container_width=True)
