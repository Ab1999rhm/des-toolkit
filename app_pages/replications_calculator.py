"""Replications Calculator page (Chapter 8)."""

import numpy as np
import plotly.graph_objects as go
from scipy.stats import t as t_dist
import streamlit as st

from des_toolkit.dashboard.ui import load_series_widget
from des_toolkit.output_analysis import ReplicationsCalculator

st.title("Replications calculator")
st.caption("Determine how many simulation replications are needed to achieve a target confidence-interval half-width.")

with st.container(border=True):
    pilot = load_series_widget(
        "reps_pilot",
        "Pilot-run KPI values (at least 5 replications)",
        "12.3,11.8,13.1,12.5,11.9,12.7,12.0,13.3,11.5,12.8",
    )
    c1, c2, c3 = st.columns(3, vertical_alignment="bottom")
    target_hw = c1.number_input("Target half-width", min_value=0.001, value=0.5, format="%.3f")
    confidence = c2.select_slider("Confidence level", [0.90, 0.95, 0.99], value=0.95)
    relative = c3.checkbox("Relative (% of mean)")
    run_btn = st.button("Calculate replications", type="primary", icon=":material/play_arrow:")

if run_btn:
    if len(pilot) < 5:
        st.error("Need at least 5 pilot replications.", icon=":material/error:")
        st.stop()

    calc = ReplicationsCalculator(pilot, target_half_width=target_hw, confidence=confidence, relative=relative)
    n_needed = calc.compute()
    additional = max(0, n_needed - len(pilot))

    m1, m2, m3 = st.columns(3)
    m1.metric("Pilot runs", f"{len(pilot)}", border=True)
    m2.metric("Replications needed", f"{n_needed}", border=True)
    m3.metric("Additional runs", f"{additional}", border=True)

    if additional == 0:
        st.success(f"Your {len(pilot)} pilot runs already meet the target precision.", title="Sufficient replications", icon=":material/check_circle:")
    else:
        st.info(f"Run **{additional} more** replications to reach the target half-width.", title="More runs recommended", icon=":material/info:")

    ns = np.arange(len(pilot), n_needed + 20)
    s = np.std(pilot, ddof=1)
    t_crit = t_dist.ppf((1 + confidence) / 2, df=len(pilot) - 1)
    hws = t_crit * s / np.sqrt(ns)
    eff_target = target_hw * abs(np.mean(pilot)) if relative else target_hw

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ns, y=hws, mode="lines", name="Expected half-width", line=dict(color="#06b6d4", width=2.5)))
    fig.add_hline(y=eff_target, line_dash="dash", line_color="#f43f5e", annotation_text=f"Target = {eff_target:.3f}")
    fig.add_vline(x=n_needed, line_dash="dot", line_color="#f59e0b", annotation_text=f"n = {n_needed}")
    fig.update_layout(
        title="CI half-width vs. number of replications",
        xaxis_title="Replications (n)", yaxis_title="CI half-width",
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,28,51,0.55)",
        height=380,
    )
    st.plotly_chart(fig, width="stretch")
    st.code(calc.report())
