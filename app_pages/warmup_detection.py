"""Warm-up Detection page (Chapter 8)."""

import plotly.graph_objects as go
import streamlit as st

from des_toolkit.dashboard.ui import load_series_widget
from des_toolkit.output_analysis import WarmupDetector

st.title("Warm-up detection")
st.caption("Welch's moving-average method — identify where transient behavior ends and steady state begins.")

with st.container(border=True):
    data = load_series_widget(
        "warmup",
        "Time-series observations (e.g., queue lengths over time)",
        "0, 2, 8, 15, 22, 18, 14, 12, 10, 9, 10, 8, 9, 11, 10, 9, 10, 10, 9, 11, 10, 9, 10, 10",
    )
    window = st.slider("Moving-average window", 3, 50, 10)
    run_btn = st.button("Detect warm-up", type="primary", icon=":material/play_arrow:")

if run_btn:
    if len(data) < 10:
        st.error("Need at least 10 observations for warm-up detection.", icon=":material/error:")
        st.stop()

    wd = WarmupDetector(data, window=window)
    warmup_idx = wd.detect()
    df_summary = wd.summary_df()
    ss = wd.steady_state_data()

    st.success(
        f"Warm-up ends at observation **{warmup_idx}** ({wd.warmup_fraction()*100:.1f}% discarded).",
        title="Warm-up period detected",
        icon=":material/check_circle:",
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Warm-up observations", f"{warmup_idx}", border=True)
    m2.metric("Steady-state observations", f"{len(ss)}", border=True)
    m3.metric("Steady-state mean", f"{ss.mean():.4f}", border=True)

    fig = go.Figure()
    warmup_part = df_summary[df_summary["is_warmup"]]
    steady_part = df_summary[~df_summary["is_warmup"]]

    fig.add_trace(go.Scatter(
        x=warmup_part["index"], y=warmup_part["observation"],
        mode="lines", name="Warm-up", line=dict(color="#f43f5e"),
    ))
    fig.add_trace(go.Scatter(
        x=steady_part["index"], y=steady_part["observation"],
        mode="lines", name="Steady state", line=dict(color="#06b6d4"),
    ))
    fig.add_trace(go.Scatter(
        x=df_summary["index"], y=df_summary["moving_avg"],
        mode="lines", name="Moving avg", line=dict(color="#f59e0b", dash="dash", width=2),
    ))
    fig.add_vline(
        x=warmup_idx, line_dash="dot", line_color="#e2e8f0",
        annotation_text=f"Warm-up end: {warmup_idx}",
    )
    fig.update_layout(
        title="Time-series with warm-up cutoff",
        xaxis_title="Observation index", yaxis_title="Value",
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,28,51,0.55)",
        height=420,
    )
    st.plotly_chart(fig, width="stretch")

    st.download_button(
        "Download annotated series (CSV)",
        df_summary.to_csv(index=False),
        file_name="warmup_detection.csv",
        mime="text/csv",
        icon=":material/download:",
    )
