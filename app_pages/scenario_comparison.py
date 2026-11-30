"""Scenario Comparison page (2-scenario Paired t-test & 3+ Multi-Scenario Table)."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from des_toolkit.dashboard.ui import load_series_widget
from des_toolkit.output_analysis import MultiScenarioComparison, PairedTTest

st.title("Scenario comparison")
st.caption("Compare two scenarios with a paired t-test, or compare 3+ what-if scenarios with 95% confidence intervals and Bonferroni-adjusted p-values.")

mode = st.segmented_control(
    "Comparison mode",
    options=["Two Scenarios (Paired t-test)", "Multi-Scenario Table (3+ Scenarios CSV)"],
    default="Two Scenarios (Paired t-test)",
    label_visibility="collapsed",
)

if mode == "Two Scenarios (Paired t-test)":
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

else:
    with st.container(border=True):
        st.caption("Upload a CSV where each column is a scenario (rows = replications), or edit the sample table below.")
        f = st.file_uploader("Upload multi-scenario CSV (optional)", type=["csv"], key="multi_csv")
        if f is not None:
            df_in = pd.read_csv(f)
        else:
            df_in = pd.DataFrame({
                "Baseline": [12.3, 11.8, 13.1, 12.5, 11.9, 12.7, 12.0, 13.3, 11.5, 12.8],
                "Scenario_1": [10.8, 10.2, 11.4, 10.9, 10.5, 11.1, 10.6, 11.8, 10.1, 11.2],
                "Scenario_2": [9.1, 8.5, 9.8, 8.9, 9.3, 8.7, 9.0, 10.1, 8.4, 9.2],
                "Scenario_3": [8.4, 8.0, 8.9, 8.3, 8.6, 8.1, 8.5, 9.2, 7.9, 8.7],
            })
        df_edited = st.data_editor(df_in, num_rows="dynamic", width="stretch", key="multi_editor")
        c1, c2 = st.columns(2)
        baseline_col = c1.selectbox("Baseline scenario", list(df_edited.columns))
        confidence_m = c2.select_slider("Confidence level", [0.90, 0.95, 0.99], value=0.95, key="multi_conf")
        run_multi = st.button("Compare all scenarios", type="primary", icon=":material/play_arrow:")

    if run_multi:
        scenarios = {col: df_edited[col].dropna().values.astype(float) for col in df_edited.columns}
        try:
            cmp = MultiScenarioComparison(scenarios, baseline_name=baseline_col, confidence=confidence_m)
            tbl = cmp.summary_table()
        except ValueError as e:
            st.error(str(e), icon=":material/error:")
            st.stop()

        st.dataframe(tbl, width="stretch")

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=tbl["Scenario"],
            y=tbl["Mean"],
            error_y=dict(type="data", array=tbl["Half-Width"], visible=True, color="#f59e0b"),
            marker_color="#06b6d4",
            name="Mean ± CI",
        ))
        fig.update_layout(
            title=f"Scenario means with {confidence_m*100:.0f}% confidence intervals",
            xaxis_title="Scenario", yaxis_title="KPI mean",
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,28,51,0.55)",
            height=400,
        )
        st.plotly_chart(fig, width="stretch")

        st.download_button(
            "Download scenario table (CSV)",
            tbl.to_csv(index=False),
            file_name="multi_scenario_comparison.csv",
            mime="text/csv",
            icon=":material/download:",
        )
