"""Scenario Comparison (Paired t-test) page (Chapter 8)."""

import plotly.graph_objects as go
import streamlit as st

from des_toolkit.dashboard.ui import load_series_widget
from des_toolkit.output_analysis import PairedTTest

st.title("Scenario comparison")
st.caption("Paired t-test across matched simulation replications (e.g., Baseline vs. New Policy).")

with st.container(border=True):
    col_a, col_b = st.columns(2)
    with col_a:
        label_a = st.text_input("Scenario A label", "Baseline")
        a = load_series_widget(
            "pair_a",
            f"KPI values for {label_a}",
            "12.3,11.8,13.1,12.5,11.9,12.7,12.0,13.3,11.5,12.8",
        )
    with col_b:
        label_b = st.text_input("Scenario B label", "New Policy")
        b = load_series_widget(
            "pair_b",
            f"KPI values for {label_b}",
            "9.1,8.5,9.8,8.9,9.3,8.7,9.0,10.1,8.4,9.2",
        )
    confidence = st.select_slider("Confidence level", [0.90, 0.95, 0.99], value=0.95)
    run_btn = st.button("Run paired t-test", type="primary", icon=":material/play_arrow:")

if run_btn:
    if len(a) != len(b) or len(a) == 0:
        st.error(f"Both scenarios must have equal, non-zero replication counts. Got {len(a)} vs {len(b)}.", icon=":material/error:")
        st.stop()

    test = PairedTTest(a, b, confidence=confidence, label_a=label_a, label_b=label_b)
    result = test.run()
    df_diff = test.differences_df()

    if result.significant:
        st.success(f"p = {result.p_value:.4f} (α = {1-confidence:.2f})", title="Statistically significant difference", icon=":material/check_circle:")
    else:
        st.warning(f"p = {result.p_value:.4f} (α = {1-confidence:.2f})", title="No statistically significant difference", icon=":material/warning:")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Mean difference (B − A)", f"{result.mean_diff:.4f}", border=True)
    m2.metric("CI Lower", f"{result.ci_lower:.4f}", border=True)
    m3.metric("CI Upper", f"{result.ci_upper:.4f}", border=True)
    m4.metric("p-value", f"{result.p_value:.4f}", border=True)

    fig = go.Figure()
    fig.add_trace(go.Box(y=a, name=label_a, marker_color="#06b6d4"))
    fig.add_trace(go.Box(y=b, name=label_b, marker_color="#f59e0b"))
    fig.update_layout(
        title="KPI distribution per scenario", yaxis_title="KPI value",
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,28,51,0.55)",
        height=380,
    )
    st.plotly_chart(fig, width="stretch")

    st.dataframe(df_diff.round(4), width="stretch")
    st.download_button(
        "Download comparison (CSV)",
        df_diff.to_csv(index=False),
        file_name="scenario_comparison.csv",
        mime="text/csv",
        icon=":material/download:",
    )
