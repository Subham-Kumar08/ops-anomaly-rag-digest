"""Operations Anomaly Detection & Statistical Hypothesis Testing Engine (UCI Bike Sharing + Custom Upload)."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict
import duckdb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest


ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
DB_PATH = ROOT_DIR / "data" / "ops.duckdb"
UCI_BIKE_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"

SEASON_MAP = {1: "Spring", 2: "Summer", 3: "Fall", 4: "Winter"}
WEATHER_MAP = {
    1: "Clear / Partly Cloudy",
    2: "Mist / Cloudy",
    3: "Light Snow / Rain",
    4: "Heavy Rain / Storm",
}


def download_bike_data(raw_dir: Path = RAW_DIR) -> None:
    if (raw_dir / "day.csv").exists() and (raw_dir / "hour.csv").exists():
        return
    raw_dir.parent.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(UCI_BIKE_URL, headers={"User-Agent": "Mozilla/5.0"})
    data = urllib.request.urlopen(req, timeout=60).read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        zf.extractall(raw_dir)


def parse_uploaded_ops_file(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Parse an uploaded CSV or Excel time-series file with encoding fallback."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        try:
            df = pd.read_csv(io.BytesIO(file_bytes))
        except UnicodeDecodeError:
            df = pd.read_csv(io.BytesIO(file_bytes), encoding="latin1")
    elif suffix in (".xlsx", ".xls"):
        df = pd.read_excel(io.BytesIO(file_bytes), engine="openpyxl")
    else:
        raise ValueError(f"Unsupported file type '{suffix}'. Please upload a .csv or .xlsx file.")

    df = df.dropna(how="all").copy()
    if df.empty:
        raise ValueError("Uploaded file contains 0 rows.")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def build_ops_warehouse(raw_dir: Path = RAW_DIR, db_path: Path = DB_PATH) -> Dict[str, int]:
    """Load real daily (731) and hourly (17,379) operations data into DuckDB."""
    download_bike_data(raw_dir)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    day_df = pd.read_csv(raw_dir / "day.csv")
    hour_df = pd.read_csv(raw_dir / "hour.csv")

    for frame in (day_df, hour_df):
        frame["dteday"] = pd.to_datetime(frame["dteday"])
        frame["season_name"] = frame["season"].map(SEASON_MAP)
        frame["weather_label"] = frame["weathersit"].map(WEATHER_MAP)
        frame["temp_c"] = (frame["temp"] * 41.0).round(1)
        frame["humidity_pct"] = (frame["hum"] * 100.0).round(1)

    con = duckdb.connect(str(db_path))
    con.execute("CREATE TABLE daily_rides AS SELECT * FROM day_df")
    con.execute("CREATE TABLE hourly_rides AS SELECT * FROM hour_df")
    counts = {
        "daily_rows": con.execute("SELECT COUNT(*) FROM daily_rides").fetchone()[0],
        "hourly_rows": con.execute("SELECT COUNT(*) FROM hourly_rides").fetchone()[0],
    }
    con.close()
    return counts


def build_custom_ops_warehouse(
    df: pd.DataFrame,
    date_col: str,
    metric_col: str,
    db_path: Path,
) -> Dict[str, int]:
    """Aggregate any user-uploaded (date, metric) file into daily DuckDB time series."""
    work = df[[date_col, metric_col]].copy()
    work["dteday"] = pd.to_datetime(work[date_col], errors="coerce")
    work["cnt"] = pd.to_numeric(work[metric_col], errors="coerce")
    work = work.dropna(subset=["dteday", "cnt"]).copy()
    if len(work) < 10:
        raise ValueError("Need at least 10 valid date + numeric metric rows for anomaly detection.")

    daily = (
        work.groupby(work["dteday"].dt.floor("D"), as_index=False)["cnt"]
        .sum()
        .sort_values("dteday")
    )
    daily["workingday"] = (daily["dteday"].dt.day_of_week < 5).astype(int)
    daily["holiday"] = 0
    daily["weather_label"] = "Custom Uploaded Metric"
    daily["season_name"] = daily["dteday"].dt.month.map(
        {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
         6: "Summer", 7: "Summer", 8: "Summer", 9: "Fall", 10: "Fall", 11: "Fall"}
    )
    daily["temp_c"] = 0.0
    daily["humidity_pct"] = 0.0
    daily["windspeed"] = 0.0
    daily["weathersit"] = 1

    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    con = duckdb.connect(str(db_path))
    con.execute("CREATE TABLE daily_rides AS SELECT * FROM daily")
    cnt = con.execute("SELECT COUNT(*) FROM daily_rides").fetchone()[0]
    con.close()
    return {"daily_rows": int(cnt)}


def detect_daily_anomalies(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Detect demand anomalies using day-type-aware rolling Z-score + Isolation Forest."""
    if not db_path.exists():
        build_ops_warehouse(db_path=db_path)

    con = duckdb.connect(str(db_path), read_only=True)
    df = con.execute("SELECT * FROM daily_rides ORDER BY dteday").fetchdf()
    con.close()

    df["expected_cnt"] = (
        df.groupby("workingday")["cnt"]
        .transform(lambda s: s.shift(1).rolling(window=14, min_periods=5).mean())
    )
    df["rolling_std"] = (
        df.groupby("workingday")["cnt"]
        .transform(lambda s: s.shift(1).rolling(window=14, min_periods=5).std())
    )
    df["expected_cnt"] = df["expected_cnt"].fillna(df["cnt"].median())
    df["rolling_std"] = df["rolling_std"].replace(0, np.nan).fillna(df["cnt"].std() or 1.0)

    df["z_score"] = ((df["cnt"] - df["expected_cnt"]) / df["rolling_std"]).round(2)
    df["pct_deviation"] = (((df["cnt"] - df["expected_cnt"]) / df["expected_cnt"].replace(0, np.nan)) * 100.0).fillna(0.0).round(1)

    iso = IsolationForest(contamination=0.035, random_state=42)
    feature_cols = [c for c in ["cnt", "z_score", "temp_c", "humidity_pct", "windspeed", "weathersit"] if c in df.columns]
    features = df[feature_cols].fillna(0)
    df["iso_flag"] = iso.fit_predict(features) == -1

    df["is_anomaly"] = (df["z_score"].abs() >= 2.2) | (df["iso_flag"] & (df["z_score"].abs() >= 1.5))
    df["anomaly_type"] = np.where(
        ~df["is_anomaly"],
        "Normal",
        np.where(df["z_score"] < 0, "Demand Drop", "Demand Spike"),
    )
    return df


def run_statistical_tests(db_path: Path = DB_PATH) -> Dict[str, dict]:
    """Run Welch's t-tests comparing weekday vs weekend (and weather regimes when available)."""
    if not db_path.exists():
        build_ops_warehouse(db_path=db_path)

    con = duckdb.connect(str(db_path), read_only=True)
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    df = con.execute("SELECT * FROM daily_rides").fetchdf()

    result: Dict[str, dict] = {}
    if "hourly_rides" in tables and {"casual", "registered", "weathersit"}.issubset(df.columns):
        hourly = con.execute(
            """
            SELECT
                hr,
                CASE WHEN workingday = 1 THEN 'Working Day' ELSE 'Weekend / Holiday' END AS day_type,
                ROUND(AVG(casual), 1) AS avg_casual,
                ROUND(AVG(registered), 1) AS avg_registered
            FROM hourly_rides
            GROUP BY 1, 2
            ORDER BY 1, 2
            """
        ).fetchdf()

        work_casual = df.loc[df["workingday"] == 1, "casual"]
        wknd_casual = df.loc[df["workingday"] == 0, "casual"]
        t_cas, p_cas = stats.ttest_ind(wknd_casual, work_casual, equal_var=False)

        work_reg = df.loc[df["workingday"] == 1, "registered"]
        wknd_reg = df.loc[df["workingday"] == 0, "registered"]
        t_reg, p_reg = stats.ttest_ind(work_reg, wknd_reg, equal_var=False)

        clear_cnt = df.loc[df["weathersit"] == 1, "cnt"]
        rain_cnt = df.loc[df["weathersit"] >= 3, "cnt"]
        t_wx, p_wx = stats.ttest_ind(clear_cnt, rain_cnt, equal_var=False)

        result.update(
            {
                "has_segments": True,
                "casual_weekend_vs_workday": {
                    "weekend_avg": round(float(wknd_casual.mean()), 1),
                    "workday_avg": round(float(work_casual.mean()), 1),
                    "lift_pct": round(float((wknd_casual.mean() - work_casual.mean()) / work_casual.mean() * 100), 1),
                    "t_stat": round(float(t_cas), 2),
                    "p_value": float(p_cas),
                },
                "registered_workday_vs_weekend": {
                    "workday_avg": round(float(work_reg.mean()), 1),
                    "weekend_avg": round(float(wknd_reg.mean()), 1),
                    "lift_pct": round(float((work_reg.mean() - wknd_reg.mean()) / wknd_reg.mean() * 100), 1),
                    "t_stat": round(float(t_reg), 2),
                    "p_value": float(p_reg),
                },
                "weather_clear_vs_rain": {
                    "clear_avg": round(float(clear_cnt.mean()), 1),
                    "rain_avg": round(float(rain_cnt.mean()), 1),
                    "drop_pct": round(float((clear_cnt.mean() - rain_cnt.mean()) / clear_cnt.mean() * 100), 1),
                    "t_stat": round(float(t_wx), 2),
                    "p_value": float(p_wx),
                },
                "hourly_profile": hourly,
            }
        )
    else:
        work_cnt = df.loc[df["workingday"] == 1, "cnt"]
        wknd_cnt = df.loc[df["workingday"] == 0, "cnt"]
        t_val, p_val = stats.ttest_ind(work_cnt, wknd_cnt, equal_var=False)
        result["has_segments"] = False
        result["weekday_vs_weekend"] = {
            "workday_avg": round(float(work_cnt.mean()), 1),
            "weekend_avg": round(float(wknd_cnt.mean()), 1),
            "diff_pct": round(float((work_cnt.mean() - wknd_cnt.mean()) / max(wknd_cnt.mean(), 1e-6) * 100), 1),
            "t_stat": round(float(t_val), 2),
            "p_value": float(p_val),
        }

    con.close()
    return result


if __name__ == "__main__":
    counts = build_ops_warehouse()
    anom = detect_daily_anomalies()
    flagged = anom[anom["is_anomaly"]].sort_values("pct_deviation")
    print(f"DuckDB counts: {counts}")
    print(f"Total anomalies detected: {len(flagged)}")
    print(flagged[["dteday", "cnt", "expected_cnt", "pct_deviation", "z_score", "weather_label", "anomaly_type"]].head(5).to_string(index=False))
