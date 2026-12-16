"""Tests for Project 3: UCI Bike Sharing + Custom Upload, Anomaly Detection, t-tests, and RAG."""

import io

import duckdb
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
    # Use the committed warehouse when it exists, so tests run offline and in CI;
    # rebuild from the UCI download only when it is missing.
    if not DB_PATH.exists():
        build_ops_warehouse(db_path=DB_PATH)
    con = duckdb.connect(str(DB_PATH), read_only=True)
    daily_rows = con.execute("SELECT COUNT(*) FROM daily_rides").fetchone()[0]
    hourly_rows = con.execute("SELECT COUNT(*) FROM hourly_rides").fetchone()[0]
    con.close()
    assert daily_rows == 731
    assert hourly_rows == 17379


def test_detects_hurricane_sandy_anomaly():
    df = detect_daily_anomalies(DB_PATH)
    sandy = df[df["dteday"] == pd.Timestamp("2012-10-29")].iloc[0]
    assert bool(sandy["is_anomaly"]) is True
    assert sandy["anomaly_type"] == "Demand Drop"
    assert sandy["cnt"] == 22
    assert sandy["pct_deviation"] == -99.7


def test_resume_numbers_match_code():
    """The numbers quoted in the README and resume come straight from this code."""
    df = detect_daily_anomalies(DB_PATH)
    assert int(df["is_anomaly"].sum()) == 65
    assert int(df["cnt"].sum()) == 3_292_679
    res = run_statistical_tests(DB_PATH)
    assert res["casual_weekend_vs_workday"]["lift_pct"] == 126.0
    assert res["weather_clear_vs_rain"]["drop_pct"] == 63.0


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
