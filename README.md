# Demand Anomaly Detector for Daily Operations

[![tests](https://github.com/Subham-Kumar08/ops-anomaly-rag-digest/actions/workflows/tests.yml/badge.svg)](https://github.com/Subham-Kumar08/ops-anomaly-rag-digest/actions/workflows/tests.yml)

**[Open the live app](https://ops-anomaly-rag-digest-zcdaj4xatczrhkk8rrcyup.streamlit.app/)** · Data: UCI Capital Bikeshare, 3.29M rides over 731 days (17,379 hourly records)

## The business problem

An operations team (bike sharing, delivery, retail) sees demand go up and down every day. Most changes are normal: weekends, seasons, weather. The team needs to know quickly when a day is truly unusual, why it might have happened, and what to do about it, without staring at charts every morning.

## Key findings

- **65 unusual days found** out of 731 (44 sudden drops, 21 sudden spikes).
- The biggest shock is **Hurricane Sandy on 29 October 2012**: only 22 rides against about 7,100 expected, a **99.7% drop**.
- **Weekend casual riders are 126% higher** than on working days (1,371 vs 607 a day). Registered riders do the opposite and ride 34% more on working days, which shows they are commuters.
- **Rain or snow cuts demand by 63%** compared with clear days.

All three differences are statistically significant (Welch's t-test, p < 0.001).

## How it works

1. **Expected demand:** for each day, the average of the previous 14 days of the same type (working day or weekend/holiday), so a normal Saturday is not flagged just for being a Saturday.
2. **Rolling z-score:** how far the day is from expected, measured in standard deviations.
3. **Isolation Forest:** a second check that also looks at temperature, humidity, wind and weather.
4. **Flag rule:** a day is unusual when its z-score is beyond ±2.2, or when the Isolation Forest flags it and its z-score is beyond ±1.5.
5. **Incident brief:** each flagged day is matched to the closest operations playbook (for example "severe weather or outage" or "holiday demand spike"), with an optional Gemini-written summary.

You can also upload your own daily data (any date column plus a number column) as CSV or Excel. Uploads stay private to your own browser session.

## Run it locally

```bash
git clone https://github.com/Subham-Kumar08/ops-anomaly-rag-digest.git
cd ops-anomaly-rag-digest
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py          # open the app
pytest -v                     # run the 5 tests
python -m src.anomaly_engine  # print the top anomalies
```

The database (`data/ops.duckdb`) is included. If it is missing, it is rebuilt from the UCI download.

## Project structure

```text
app.py                  Streamlit app
src/anomaly_engine.py   Data loading, anomaly detection and t-tests
src/incident_rag.py     Playbook matching and incident brief
tests/                  Tests, including checks that the numbers above match the code
```

## Limitations and next steps

- Daily demand depends on the days before it, which the t-tests don't account for. The differences are very large, so the conclusions hold, but the exact p-values are smaller than they should be.
- The thresholds (2.2 and 1.5) were picked by hand. With labelled incidents they could be tuned for precision and recall.

## Tech stack

Python, Pandas, DuckDB, SQL, SciPy, scikit-learn (Isolation Forest), Google Gemini API, Streamlit, Plotly, Pytest
