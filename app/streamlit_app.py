"""Interactive Streamlit dashboard for CS-Misconception-Auditor."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="CS-Misconception-Auditor", layout="wide")
st.title("CS-Misconception-Auditor: Pedagogy-Informed LLM Auditing")

root = Path(__file__).resolve().parents[1]
metrics_path = root / "outputs" / "model_metrics.csv"
results_path = root / "outputs" / "audit_results.csv"

if not metrics_path.exists() or not results_path.exists():
    st.warning("Run `PYTHONPATH=src python3 -m cs_auditor.pipeline` first to generate outputs.")
    st.stop()

metrics_df = pd.read_csv(metrics_path)
results_df = pd.read_csv(results_path)

st.subheader("Model-Level Audit Metrics")
st.dataframe(metrics_df, width="stretch")

selected_model = st.selectbox("Filter by model", ["All"] + sorted(results_df["model_name"].unique().tolist()))
filtered = results_df if selected_model == "All" else results_df[results_df["model_name"] == selected_model]

st.subheader("Per-Question Audit Records")
st.dataframe(filtered.head(100), width="stretch")

for fig_name in ("fig1_misconception_rates.png", "fig2_auditor_metrics.png", "fig3_calibration_vs_risk.png"):
    fig_path = root / "outputs" / "figures" / fig_name
    if fig_path.exists():
        st.image(str(fig_path), width="stretch")
