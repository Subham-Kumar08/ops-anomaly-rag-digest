"""Streamlit Dashboard: User-Friendly Operations Anomaly Monitor & Statistical Insights."""

from __future__ import annotations

from datetime import datetime
import json
import os
import tempfile
import uuid
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from src.anomaly_engine import (
    DB_PATH,
    build_custom_ops_warehouse,
    build_ops_warehouse,
    detect_daily_anomalies,
    parse_uploaded_ops_file,
    run_statistical_tests,
)
from src.incident_rag import IncidentRAG

load_dotenv()

st.set_page_config(
    page_title="Ops Anomaly Monitor & Incident Brief",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        padding: 14px 16px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if not DB_PATH.exists():
    with st.spinner("Loading real UCI Capital Bikeshare dataset (17,379 hourly + 731 daily rows)..."):
        build_ops_warehouse(db_path=DB_PATH)


def _guess_col(cols: list[str], keywords: tuple[str, ...], fallback: int = 0) -> str:
    for c in cols:
        if any(k in c.lower() for k in keywords):
            return c
    return cols[min(fallback, len(cols) - 1)]


with st.sidebar:
    st.header("1. Choose Your Data")
    data_mode = st.radio(
        "Data source:",
        ["Demo: UCI Bike Sharing (731 days / 17.3K hrs)", "Upload Your Own CSV / Excel"],
    )

    active_db_path = DB_PATH
    dataset_label = "Real UCI Capital Bikeshare Dataset (3.29M+ rides)"

    hist_dir = Path(tempfile.gettempdir()) / "ops_rag_uploads"
    hist_file = hist_dir / "upload_history.json"

    def _load_ops_history() -> list[dict]:
        if not hist_file.exists():
            return []
        try:
            items = json.loads(hist_file.read_text())
            return [h for h in items if Path(h["db_path"]).exists()]
        except Exception:
            return []

    def _save_ops_history(items: list[dict]) -> None:
        hist_dir.mkdir(parents=True, exist_ok=True)
        hist_file.write_text(json.dumps(items[:15], indent=2))

    if data_mode == "Upload Your Own CSV / Excel":
        uploaded = st.file_uploader("Upload a daily/time-series .csv or .xlsx", type=["csv", "xlsx"])
        sample_ops_csv = (
            "date,daily_orders\n"
            "2026-01-01,420\n2026-01-02,435\n2026-01-03,390\n2026-01-04,380\n2026-01-05,450\n"
            "2026-01-06,460\n2026-01-07,445\n2026-01-08,455\n2026-01-09,470\n2026-01-10,400\n"
            "2026-01-11,395\n2026-01-12,465\n2026-01-13,475\n2026-01-14,480\n2026-01-15,95\n"
            "2026-01-16,470\n2026-01-17,410\n2026-01-18,405\n2026-01-19,490\n2026-01-20,890\n"
        )
        st.download_button(
            "Download Sample Time-Series CSV",
            data=sample_ops_csv.encode("utf-8"),
            file_name="sample_daily_metrics.csv",
            mime="text/csv",
            use_container_width=True,
        )
        if uploaded is not None:
            try:
                raw_df = parse_uploaded_ops_file(uploaded.getvalue(), uploaded.name)
                cols = list(raw_df.columns)
                date_col = st.selectbox("Date column", cols, index=cols.index(_guess_col(cols, ("date", "day", "time", "dt"), 0)))
                metric_col = st.selectbox("Numeric Metric column", cols, index=cols.index(_guess_col(cols, ("cnt", "count", "order", "sales", "rev", "value", "metric", "total"), len(cols) - 1)))

                upload_sig = f"{uploaded.name}:{uploaded.size}:{date_col}:{metric_col}"
                if st.button("Detect Anomalies", type="primary", use_container_width=True) or st.session_state.get("ops_upload_sig") == upload_sig:
                    if st.session_state.get("ops_upload_sig") != upload_sig:
                        custom_db = hist_dir / f"{uuid.uuid4().hex}.duckdb"
                        counts = build_custom_ops_warehouse(raw_df, date_col=date_col, metric_col=metric_col, db_path=custom_db)
                        st.session_state["ops_upload_sig"] = upload_sig
                        st.session_state["ops_upload_db"] = str(custom_db)
                        st.session_state["ops_upload_name"] = uploaded.name
                        st.session_state["ops_upload_days"] = counts["daily_rows"]

                        hist = [h for h in _load_ops_history() if h["filename"] != uploaded.name]
                        hist.insert(
                            0,
                            {
                                "filename": uploaded.name,
                                "days": counts["daily_rows"],
                                "db_path": str(custom_db),
                                "uploaded_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                            },
                        )
                        _save_ops_history(hist)
            except Exception as exc:
                st.error(f"Could not process file: {exc}")

        if st.session_state.get("ops_upload_db") and Path(st.session_state["ops_upload_db"]).exists():
            active_db_path = Path(st.session_state["ops_upload_db"])
            dataset_label = f"Custom File: {st.session_state['ops_upload_name']} ({st.session_state['ops_upload_days']} days)"
            st.success(f"Loaded `{st.session_state['ops_upload_name']}`")

        ops_hist = _load_ops_history()
        with st.expander(f"📜 Upload History ({len(ops_hist)})", expanded=len(ops_hist) > 0):
            if not ops_hist:
                st.caption("No uploaded files yet.")
            else:
                for idx, item in enumerate(ops_hist):
                    h1, h2 = st.columns([3, 1])
                    h1.caption(f"**{item['filename']}**\n{item['days']} days • {item['uploaded_at']}")
                    if h2.button("Open", key=f"ops_hist_{idx}"):
                        st.session_state["ops_upload_sig"] = f"hist:{item['db_path']}"
                        st.session_state["ops_upload_db"] = item["db_path"]
                        st.session_state["ops_upload_name"] = item["filename"]
                        st.session_state["ops_upload_days"] = item["days"]
                        st.rerun()
                if st.button("Clear History", key="clear_ops_hist"):
                    _save_ops_history([])
                    st.rerun()

    st.divider()
    st.header("2. AI Settings (Optional)")
    api_key = st.text_input(
        "Gemini API Key",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="Works out of the box without a key! Add a Gemini key for custom AI incident briefs.",
    )

if data_mode == "Upload Your Own CSV / Excel" and active_db_path == DB_PATH:
    st.title("🚨 Operations Demand Anomaly Monitor")
    st.info("👈 Upload a `.csv` or `.xlsx` file with a Date and Metric column in the left sidebar (or open one from **Upload History**), then click **Detect Anomalies**.")
    st.stop()

df = detect_daily_anomalies(active_db_path)
stat_results = run_statistical_tests(active_db_path)
anomalies = df[df["is_anomaly"]].sort_values("pct_deviation")

st.title("🚨 Operations Demand Anomaly Monitor & Incident Brief")
st.caption(f"Active Dataset: **{dataset_label}** • Rolling Baseline + Isolation Forest + Welch's t-Tests + RAG Playbooks.")

total_volume = df["cnt"].sum()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Volume Analyzed", f"{total_volume:,.0f}")
c2.metric("Daily Average", f"{df['cnt'].mean():,.1f}")
c3.metric("Anomalies Flagged", f"{len(anomalies)}", f"out of {len(df)} days")
if not anomalies.empty:
    worst_row = anomalies.iloc[0]
    c4.metric("Largest Shock", f"{worst_row['pct_deviation']:+.1f}%", pd.to_datetime(worst_row["dteday"]).strftime("%Y-%m-%d"))
else:
    c4.metric("Largest Shock", "None", "All days normal")

tab1, tab2 = st.tabs(["📈 Anomaly Monitor & Incident Brief", "🧪 Statistical Hypothesis Tests"])

with tab1:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["dteday"], y=df["cnt"], mode="lines", name="Actual Daily Volume", line=dict(width=1.8)))
    fig.add_trace(go.Scatter(x=df["dteday"], y=df["expected_cnt"], mode="lines", name="Expected Baseline", line=dict(dash="dot", width=1.5)))
    if not anomalies.empty:
        fig.add_trace(
            go.Scatter(
                x=anomalies["dteday"],
                y=anomalies["cnt"],
                mode="markers",
                name="Flagged Anomaly",
                marker=dict(color="red", size=10),
            )
        )
    fig.update_layout(title="Daily Volume vs. Expected Rolling Baseline (Red Dots = Flagged Anomalies)", height=420)
    st.plotly_chart(fig, use_container_width=True)

    if anomalies.empty:
        st.success("No major statistical anomalies were flagged in this dataset.")
    else:
        st.subheader("AI + RAG Executive Incident Brief")
        anom_dates = anomalies["dteday"].dt.strftime("%Y-%m-%d").tolist()
        selected_date = st.selectbox("Select any flagged anomaly date to inspect:", anom_dates)
        row = anomalies[anomalies["dteday"].dt.strftime("%Y-%m-%d") == selected_date].iloc[0]

        rag = IncidentRAG(api_key=api_key.strip() or None)
        brief_out = rag.generate_brief(row)
        st.info(brief_out["brief"])

        st.subheader("All Flagged Anomalies")
        disp_cols = [c for c in ["dteday", "cnt", "expected_cnt", "pct_deviation", "z_score", "weather_label", "anomaly_type"] if c in anomalies.columns]
        st.dataframe(anomalies[disp_cols], use_container_width=True)
        st.download_button(
            "Download Flagged Anomalies (CSV)",
            data=anomalies[disp_cols].to_csv(index=False).encode("utf-8"),
            file_name="flagged_anomalies.csv",
            mime="text/csv",
        )

with tab2:
    st.subheader("Welch's t-Tests (Weekday vs. Weekend & Weather Impact)")
    if stat_results.get("has_segments"):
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
            title="Hourly Commuter Profile: Working Day vs. Weekend/Holiday",
            labels={"hr": "Hour of Day", "avg_registered": "Avg Registered Rides/Hr"},
        )
        st.plotly_chart(fig_hr, use_container_width=True)
    else:
        wd = stat_results["weekday_vs_weekend"]
        s1, s2, s3 = st.columns(3)
        s1.metric("Workday Average", f"{wd['workday_avg']:,.1f}")
        s2.metric("Weekend Average", f"{wd['weekend_avg']:,.1f}")
        s3.metric("Workday vs Weekend Diff", f"{wd['diff_pct']:+.1f}%", f"p = {wd['p_value']:.2e}")
