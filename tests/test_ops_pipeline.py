"""Tests for Project 3: UCI Bike Sharing + Custom Upload, Anomaly Detection, t-tests, and RAG."""

import io
import pandas as pd
import pytest

from src.anomaly_engine import (
    DB_PATH,
    build_custom_ops_warehouse,
    build_ops_warehouse,
    detect_daily_anomalies,
    parse_uploaded_ops_file,
    run_statistical_tests,
)
from src.incident_rag import IncidentRAG


@pytest.fixture(scope="session", autouse=True)
def setup_ops():
    counts = build_ops_warehouse(db_path=DB_PATH)
    assert counts["daily_rows"] == 731
    assert counts["hourly_rows"] == 17379


def test_detects_hurricane_sandy_anomaly():
    df = detect_daily_anomalies(DB_PATH)
    sandy = df[df["dteday"] == pd.Timestamp("2012-10-29")].iloc[0]
    assert bool(sandy["is_anomaly"]) is True
    assert sandy["anomaly_type"] == "Demand Drop"
    assert sandy["cnt"] == 22


def test_statistical_hypothesis_tests_are_significant():
    res = run_statistical_tests(DB_PATH)
    assert res["has_segments"] is True
    assert res["casual_weekend_vs_workday"]["p_value"] < 1e-5
    assert res["registered_workday_vs_weekend"]["p_value"] < 1e-5
    assert res["weather_clear_vs_rain"]["p_value"] < 1e-5


def test_incident_rag_brief():
    df = detect_daily_anomalies(DB_PATH)
    worst = df[df["is_anomaly"]].sort_values("pct_deviation").iloc[0]
    out = IncidentRAG().generate_brief(worst)
    assert len(out["playbooks"]) == 2
    assert out["playbooks"][0]["score"] > 0
    assert "Incident Brief" in out["brief"]


def test_custom_uploaded_timeseries_xlsx(tmp_path):
    dates = pd.date_range("2026-01-01", periods=25, freq="D")
    vals = [500.0] * 25
    vals[20] = 50.0  # Clear anomaly drop
    buf = io.BytesIO()
    pd.DataFrame({"day": dates, "orders": vals}).to_excel(buf, index=False, engine="openpyxl")

    parsed = parse_uploaded_ops_file(buf.getvalue(), "ops_orders.xlsx")
    custom_db = tmp_path / "custom_ops.duckdb"
    counts = build_custom_ops_warehouse(parsed, date_col="day", metric_col="orders", db_path=custom_db)
    assert counts["daily_rows"] == 25

    anom_df = detect_daily_anomalies(custom_db)
    flagged = anom_df[anom_df["is_anomaly"]]
    assert len(flagged) >= 1
    assert flagged.iloc[0]["cnt"] == 50.0
