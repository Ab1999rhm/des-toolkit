"""Response Surface Optimizer page (Chapter 8)."""

import plotly.graph_objects as go
import streamlit as st

from des_toolkit.dashboard.ui import parse_data_input
from des_toolkit.output_analysis import ResponseSurface

st.title("Response surface optimizer")
st.caption("Fit a quadratic regression surface to what-if experiments and locate the optimal parameter setting.")

with st.container(border=True):
    c1, c2 = st.columns(2)
    factor_name = c1.text_input("Factor name", "n_servers")
    response_name = c2.text_input("Response (KPI) name", "mean_wait_time")
    raw_x = st.text_area("Factor values (x)", "3, 5, 7, 10, 12, 15", height=80)
    raw_y = st.text_area("KPI responses (y)", "48, 32, 20, 14, 13, 13.5", height=80)
    minimize_resp = st.toggle("Minimize KPI (turn off to maximize)", value=True)
    run_btn = st.button("Fit & optimize", type="primary", icon=":material/play_arrow:")

if run_btn:
    x = parse_data_input(raw_x)
    y = parse_data_input(raw_y)
    if len(x) != len(y) or len(x) < 3:
        st.error(f"Need equal-length x and y with at least 3 design points. Got {len(x)} vs {len(y)}.", icon=":material/error:")
        st.stop()

    rs = ResponseSurface({factor_name: x}, y, minimize_response=minimize_resp)
    result = rs.fit_and_optimize()
    df_pred = rs.prediction_df()

    direction = "minimizes" if minimize_resp else "maximizes"
    st.success(
        f"**{factor_name} = {result.optimal_inputs[factor_name]}** {direction} **{response_name} = {result.optimal_response}**",
        title="Optimal setting found",
        icon=":material/check_circle:",
    )

    m1, m2 = st.columns(2)
    m1.metric("Surface R²", f"{result.r_squared:.4f}", border=True)
    m2.metric("Optimal KPI", f"{result.optimal_response:.4f}", border=True)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name="Experiments", marker=dict(color="#06b6d4", size=10)))
    fig.add_trace(go.Scatter(x=df_pred[factor_name], y=df_pred["predicted_response"], mode="lines", name="Fitted surface", line=dict(color="#f59e0b", width=2.5)))
    fig.add_vline(x=result.optimal_inputs[factor_name], line_dash="dot", line_color="#10b981", annotation_text=f"Optimal: {result.optimal_inputs[factor_name]}")
    fig.update_layout(
        title="Quadratic response surface", xaxis_title=factor_name, yaxis_title=response_name,
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,28,51,0.55)",
        height=400,
    )
    st.plotly_chart(fig, width="stretch")
