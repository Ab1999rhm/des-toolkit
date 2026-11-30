"""Confidence Intervals page (Chapter 8)."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from des_toolkit.dashboard.ui import load_series_widget
from des_toolkit.output_analysis import BatchMeansCI, ReplicationCI

st.title("Confidence intervals")
st.caption("Compute t-based confidence intervals for 30 independent replications or steady-state batch means.")

with st.container(border=True):
    ci_mode = st.segmented_control(
        "Analysis mode",
        options=["Independent Replications (e.g. 30 runs)", "Steady-State Batch Means"],
        default="Independent Replications (e.g. 30 runs)",
    )
    data = load_series_widget(
        "ci_data",
        "KPI observations",
        "12.1, 11.8, 12.5, 11.9, 12.3, 12.0, 11.7, 12.4, 12.2, 11.6, 12.1, 12.3, 11.9, 12.0, 12.4",
    )

    if ci_mode == "Steady-State Batch Means":
        c1, c2 = st.columns(2)
        n_batches = c1.slider("Number of batches", 5, 50, 25)
        confidence = c2.select_slider("Confidence level", [0.90, 0.95, 0.99], value=0.95)
    else:
        n_batches = None
        confidence = st.select_slider("Confidence level", [0.90, 0.95, 0.99], value=0.95)

    run_btn = st.button("Compute confidence interval", type="primary", icon=":material/play_arrow:")

if run_btn:
    if ci_mode == "Steady-State Batch Means":
        if len(data) < n_batches * 2:
            st.error(f"Need at least {n_batches * 2} observations for {n_batches} batches. Got {len(data)}.", icon=":material/error:")
            st.stop()
        bm = BatchMeansCI(data, n_batches=n_batches, confidence=confidence)
        result = bm.compute()
        df_batches = bm.batch_means_series()
        x_label = "Batch"
    else:
        if len(data) < 2:
            st.error(f"Need at least 2 replication values. Got {len(data)}.", icon=":material/error:")
            st.stop()
        result = ReplicationCI(data, confidence=confidence).compute()
        df_batches = pd.DataFrame({"batch": np.arange(1, len(data) + 1), "batch_mean": data})
        x_label = "Replication"

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Mean", f"{result.mean:.4f}", border=True)
    m2.metric(f"{confidence*100:.0f}% CI Lower", f"{result.ci_lower:.4f}", border=True)
    m3.metric(f"{confidence*100:.0f}% CI Upper", f"{result.ci_upper:.4f}", border=True)
    m4.metric("Half-width (±)", f"{result.half_width:.4f}", border=True)

    fig = go.Figure()
    fig.add_trace(go.Bar(x=df_batches["batch"], y=df_batches["batch_mean"], name=f"{x_label} value", marker_color="#06b6d4"))
    fig.add_hline(y=result.mean, line_color="#f59e0b", line_dash="dash", annotation_text="Mean")
    fig.add_hline(y=result.ci_lower, line_color="#10b981", line_dash="dot", annotation_text="CI lower")
    fig.add_hline(y=result.ci_upper, line_color="#10b981", line_dash="dot", annotation_text="CI upper")
    fig.update_layout(
        title=f"{x_label} values with {confidence*100:.0f}% confidence interval",
        xaxis_title=x_label, yaxis_title="KPI value",
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,28,51,0.55)",
        height=400,
    )
    st.plotly_chart(fig, width="stretch")
    st.code(result.summary())
