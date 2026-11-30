"""Model Validation page: GEH & Correlation (counts) + Benchmark KPI Validation."""

import plotly.graph_objects as go
import streamlit as st

from des_toolkit.dashboard.ui import load_series_widget
from des_toolkit.output_analysis import GEHValidator, KPIValidator

st.title("Model validation")
st.caption("Validate simulated counts against real counts (GEH + Pearson r), or compare simulated replications against a published benchmark KPI.")

val_mode = st.segmented_control(
    "Validation mode",
    options=["GEH & Correlation (Counts)", "Benchmark KPI Validation (Mean & Tolerance)"],
    default="GEH & Correlation (Counts)",
    label_visibility="collapsed",
)

if val_mode == "GEH & Correlation (Counts)":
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

else:
    with st.container(border=True):
        sim_reps = load_series_widget(
            "kpi_sim",
            "Simulated KPI values (e.g., 30 replications)",
            "14.2, 13.8, 14.9, 14.1, 13.6, 14.5, 14.0, 14.7, 13.9, 14.4",
        )
        c1, c2 = st.columns(2)
        benchmark = c1.number_input("Real-world benchmark KPI", value=14.0, format="%.4f")
        tolerance_pct = c2.slider("Allowed relative error (%)", 1.0, 30.0, 10.0, step=0.5)
        run_kpi = st.button("Validate against benchmark", type="primary", icon=":material/play_arrow:")

    if run_kpi:
        if len(sim_reps) < 2:
            st.error("Need at least 2 simulated replications.", icon=":material/error:")
            st.stop()
        res = KPIValidator(sim_reps, benchmark=benchmark, tolerance_pct=tolerance_pct).compute()
        if res.within_tolerance:
            st.success(f"Relative error is {res.rel_error_pct:.2f}% (≤ {tolerance_pct:.1f}%).", title="Model passes benchmark validation", icon=":material/check_circle:")
        else:
            st.error(f"Relative error is {res.rel_error_pct:.2f}% (> {tolerance_pct:.1f}%).", title="Model exceeds error tolerance", icon=":material/error:")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Simulated mean", f"{res.sim_mean:.4f}", border=True)
        m2.metric("Real benchmark", f"{res.benchmark:.4f}", border=True)
        m3.metric("Relative error", f"{res.rel_error_pct:.2f}%", border=True)
        m4.metric("One-sample t p", f"{res.p_value:.4f}", border=True)
        st.code(res.summary())
