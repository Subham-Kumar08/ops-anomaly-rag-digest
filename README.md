# Operations Demand Anomaly Detector & RAG Incident Brief

An automated **Time-Series Anomaly Detection + Statistical Hypothesis Testing + RAG Incident Digest** app built on the real **UCI Capital Bikeshare dataset (`17,379` hourly / `731` daily records)**.

## Problem It Solves
Operations teams miss sudden demand shocks in static daily dashboards and lack statistical rigor when separating commuter vs. leisure behavior or weather effects. This tool combines day-type-aware anomaly detection, SciPy hypothesis testing, and a RAG ops playbook generator.

## Verified Findings (Real UCI Data)
- **Anomaly Detection (`65` flagged days):** Ranked **`2012-10-29` (Hurricane Sandy)** as the #1 demand drop (`22` rides vs. `7,125.6` rolling baseline, **`-99.7%`**, `z = -10.00`).
- **Statistical Hypothesis Testing (Welch's t-test):**
  - **Casual Riders:** **`+126.0%`** higher on weekends/holidays (`1,371.1` vs `606.6`, `p = 1.79e-29`).
  - **Registered Commuters:** **`+34.4%`** higher on working days (`3,978.2` vs `2,959.0`, `p = 5.82e-19`).
  - **Weather Impact:** Rain/snow cuts ridership by **`63.0%`** vs clear weather (`1,803.3` vs `4,876.8`, `p = 8.83e-11`).

## Tech Stack
- **Data & Stats:** Python, DuckDB, Pandas, SciPy (`ttest_ind`)
- **Anomaly Detection & RAG:** Scikit-learn (`IsolationForest`, TF-IDF + Cosine Similarity), Gemini 2.5 Flash + offline fallback
- **Dashboard & Testing:** Streamlit, Plotly, Pytest (3/3 passing)

## Quick Start
```powershell
cd ops-anomaly-rag-digest
.\.venv\Scripts\python.exe -m src.anomaly_engine
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\streamlit.exe run app.py
```
