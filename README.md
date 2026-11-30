# Operations Demand Anomaly Detector & RAG Incident Brief

An automated **Time-Series Anomaly Detection + Statistical Hypothesis Testing + RAG Incident Digest** app built on the real **UCI Capital Bikeshare dataset (`17,379` hourly / `731` daily records)**—with support for **uploading any custom daily time-series `.csv` or `.xlsx` file** and **Upload History**.

## Features
- **Real UCI Demo Dataset:** Analyzes 3.29M+ real rides across 731 days, flagging **Hurricane Sandy (`2012-10-29`)** as a `-99.7%` demand shock (`z = -10.0`).
- **Bring Your Own Data + History:** Upload any `(date, metric)` CSV/XLSX, detect anomalies automatically, download flagged anomalies CSV, and reopen past uploads from **Upload History**.
- **Statistical Rigor:** Welch's t-tests comparing commuter vs. leisure behavior (`+126.0%` weekend casual lift, `p = 1.79e-29`) and weather impact (`-63.0%` rain drop).
- **AI + RAG Incident Brief:** Matches anomalies to operations playbooks using TF-IDF + Cosine Similarity and Gemini 2.5 Flash.

## Quick Start
```powershell
cd ops-anomaly-rag-digest
.\.venv\Scripts\python.exe -m src.anomaly_engine
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\streamlit.exe run app.py
```
