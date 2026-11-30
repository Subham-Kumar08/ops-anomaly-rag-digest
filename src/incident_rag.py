"""RAG Incident Playbook & Executive Brief Generator for Operations Anomalies."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class OpsNote:
    note_id: str
    title: str
    context: str
    action: str


OPS_KNOWLEDGE_BASE: List[OpsNote] = [
    OpsNote(
        note_id="ops_severe_storm",
        title="Severe Weather / Storm Shutdown Protocol (e.g., Hurricane Sandy Oct 2012)",
        context="Heavy rain, snow, high windspeed, or severe weather warning causes 70-99% demand drop.",
        action="Pause automated bike-rebalancing trucks, secure docking stations, and exclude storm days from forecasting baselines.",
    ),
    OpsNote(
        note_id="ops_rain_commute",
        title="Light Rain / Mist Commuter Substitution Dip",
        context="Light rain or mist (weathersit 2 or 3) lowers casual rides sharply while registered commuters shift partially to transit.",
        action="Reduce midday leisure station refills and shift fleet maintenance windows to rainy days.",
    ),
    OpsNote(
        note_id="ops_holiday_surge",
        title="Holiday & Weekend Leisure Demand Spike",
        context="Holiday or clear weekend weather triggers a sudden positive demand spike driven by casual riders.",
        action="Pre-stage bikes near parks, waterfronts, and tourist hubs before 10:00 AM and alert field rebalancing crews.",
    ),
    OpsNote(
        note_id="ops_winter_chill",
        title="Cold Snap / Extreme Weather Commuter Contraction",
        context="Sharp temperature drop or cold winter snap reduces overall ridership below rolling baseline.",
        action="Scale down active fleet size temporarily and run winter commuter pass retention reminders.",
    ),
]


class IncidentRAG:
    """Retrieves relevant operations playbooks and generates executive incident briefs."""

    def __init__(self, notes: List[OpsNote] | None = None, api_key: Optional[str] = None) -> None:
        self.notes = notes or OPS_KNOWLEDGE_BASE
        self.corpus = [f"{n.title} {n.context} {n.action}" for n in self.notes]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.doc_matrix = self.vectorizer.fit_transform(self.corpus)

        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "").strip()
        self.client = None
        if self.api_key:
            from google import genai

            self.client = genai.Client(api_key=self.api_key)

    def retrieve(self, query: str, top_k: int = 2) -> List[tuple[OpsNote, float]]:
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.doc_matrix).flatten()
        ranked = np.argsort(scores)[::-1][:top_k]
        return [(self.notes[i], float(round(scores[i], 4))) for i in ranked]

    def generate_brief(self, row: pd.Series) -> dict:
        query = (
            f"{row['anomaly_type']} {row['weather_label']} {row['season_name']} "
            f"holiday={int(row['holiday'])} temp={row['temp_c']} wind={row['windspeed']}"
        )
        hits = self.retrieve(query, top_k=2)
        retrieved = [
            {"id": n.note_id, "title": n.title, "score": s, "action": n.action}
            for n, s in hits
        ]

        date_str = pd.to_datetime(row["dteday"]).strftime("%Y-%m-%d")
        if self.client is not None:
            ctx = "\n".join(f"- {r['title']}: {r['action']}" for r in retrieved)
            prompt = (
                "You are an Operations Analytics Lead.\n"
                f"Date: {date_str} | Type: {row['anomaly_type']} | Actual Rides: {int(row['cnt']):,} "
                f"(Expected: {int(row['expected_cnt']):,}, Deviation: {row['pct_deviation']:+.1f}%, Z={row['z_score']})\n"
                f"Conditions: {row['weather_label']}, Temp={row['temp_c']}C, Humidity={row['humidity_pct']}%, Holiday={bool(row['holiday'])}\n\n"
                f"Retrieved Playbooks:\n{ctx}\n\n"
                "Write a 3-bullet executive incident brief (Root Cause, Impact, Recommended Ops Action)."
            )
            try:
                resp = self.client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
                if resp.text:
                    return {"mode": "gemini", "playbooks": retrieved, "brief": resp.text.strip()}
            except Exception:
                pass

        brief = (
            f"**Incident Brief — {date_str} ({row['anomaly_type']})**\n"
            f"- **Impact:** Recorded **{int(row['cnt']):,}** rides vs. **{int(row['expected_cnt']):,}** expected "
            f"(**{row['pct_deviation']:+.1f}%**, Z-score `{row['z_score']}`).\n"
            f"- **Conditions:** {row['weather_label']}, {row['temp_c']}°C, {row['humidity_pct']}% humidity "
            f"({'Holiday' if row['holiday'] else 'Non-holiday'}).\n"
            f"- **Recommended Action ({retrieved[0]['title']}):** {retrieved[0]['action']}"
        )
        return {"mode": "offline_fallback", "playbooks": retrieved, "brief": brief}
