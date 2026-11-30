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
        title="Severe Weather / Sudden Outage Shutdown Protocol",
        context="Heavy rain, snow, high windspeed, or severe drop causes 70-99% demand drop.",
        action="Pause automated rebalancing/fulfillment, audit upstream outages, and exclude extreme shock days from forecasting baselines.",
    ),
    OpsNote(
        note_id="ops_rain_commute",
        title="Moderate Demand Dip / Substitution Shift",
        context="Light rain, mist, or mid-week dip lowers discretionary demand while core traffic shifts.",
        action="Reduce excess capacity/staffing temporarily and shift routine maintenance windows to low-demand days.",
    ),
    OpsNote(
        note_id="ops_holiday_surge",
        title="Holiday & Peak Demand Spike Readiness",
        context="Holiday, promotion, or clear weekend triggers a sudden positive demand spike.",
        action="Pre-stage inventory/capacity near high-traffic hubs before peak hours and alert field operations crews.",
    ),
    OpsNote(
        note_id="ops_winter_chill",
        title="Seasonal / Cold Snap Contraction Plan",
        context="Sharp temperature drop or seasonal slowdown reduces overall volume below rolling baseline.",
        action="Scale down active fleet/capacity temporarily and trigger targeted customer reactivation campaigns.",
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
            f"{row.get('anomaly_type', '')} {row.get('weather_label', '')} {row.get('season_name', '')} "
            f"holiday={int(row.get('holiday', 0))} temp={row.get('temp_c', 0)} wind={row.get('windspeed', 0)}"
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
                f"Date: {date_str} | Type: {row['anomaly_type']} | Actual: {row['cnt']:,.1f} "
                f"(Expected: {row['expected_cnt']:,.1f}, Deviation: {row['pct_deviation']:+.1f}%, Z={row['z_score']})\n"
                f"Conditions: {row.get('weather_label', 'N/A')}, Season={row.get('season_name', 'N/A')}\n\n"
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
            f"- **Impact:** Recorded **{row['cnt']:,.1f}** vs. **{row['expected_cnt']:,.1f}** expected "
            f"(**{row['pct_deviation']:+.1f}%**, Z-score `{row['z_score']}`).\n"
            f"- **Context:** {row.get('weather_label', 'Custom Metric')} | Season: {row.get('season_name', 'N/A')}.\n"
            f"- **Recommended Action ({retrieved[0]['title']}):** {retrieved[0]['action']}"
        )
        return {"mode": "offline_fallback", "playbooks": retrieved, "brief": brief}
