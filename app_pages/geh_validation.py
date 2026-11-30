"""GEH & Correlation Validation page."""

import plotly.graph_objects as go
import streamlit as st

from des_toolkit.dashboard.ui import load_series_widget
from des_toolkit.output_analysis import GEHValidator

st.title("GEH & correlation validation")
st.caption("Compare simulated counts against observed real-world counts (target: >85% of intervals with GEH < 5).")

with st.container(border=True):
    col_a, col_b = st.columns(2)
    with col_a:
        sim = load_series_widget("geh_sim", "Simulated counts", "105,98,112,87,95,120,103,88,110,99")
    with col_b:
        obs = load_series_widget("geh_obs", "Observed (real) counts", "100,95,108,90,98,115,100,92,105,97")
    run_btn = st.button("Run validation", type="primary", icon=":material/play_arrow:")

if run_btn:
    if len(sim) != len(obs) or len(sim) == 0:
        st.error(f"Simulated and observed arrays must have equal non-zero length. Got {len(sim)} vs {len(obs)}.", icon=":material/error:")
        st.stop()

    val = GEHValidator(sim, obs)
    result = val.compute()
    df_detail = val.detail_df()

    if result.passed:
        st.success(f"{result.pct_below_5*100:.1f}% of counts have GEH < 5 (target ≥ 85%).", title="Model passes GEH validation", icon=":material/check_circle:")
    else:
        st.error(f"Only {result.pct_below_5*100:.1f}% of counts have GEH < 5 (target ≥ 85%).", title="Model fails GEH validation", icon=":material/error:")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Mean GEH", f"{result.mean_geh:.3f}", border=True)
    m2.metric("% GEH < 5", f"{result.pct_below_5*100:.1f}%", border=True)
    m3.metric("Pearson r", f"{result.pearson_r:.4f}", border=True)
    m4.metric("RMSE", f"{result.rmse:.4f}", border=True)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=obs, y=sim, mode="markers", name="Counts",
        marker=dict(
            color=df_detail["geh"].values,
            colorscale=[[0.0, "#06b6d4"], [0.5, "#f59e0b"], [1.0, "#f43f5e"]],
            size=10, showscale=True, colorbar=dict(title="GEH"),
        ),
    ))
    mn, mx = min(obs.min(), sim.min()), max(obs.max(), sim.max())
    fig.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines", name="Perfect match", line=dict(color="#f59e0b", dash="dash")))
    fig.update_layout(
        title="Simulated vs. observed counts", xaxis_title="Observed", yaxis_title="Simulated",
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,28,51,0.55)",
        height=400,
    )
    st.plotly_chart(fig, width="stretch")

    st.dataframe(df_detail.round(4), width="stretch")
    st.download_button(
        "Download validation report (CSV)",
        df_detail.to_csv(index=False),
        file_name="geh_validation.csv",
        mime="text/csv",
        icon=":material/download:",
    )
