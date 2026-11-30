"""Time-Varying Arrival Rate page (Chapter 3)."""

import plotly.graph_objects as go
import streamlit as st

from des_toolkit.dashboard.ui import load_series_widget
from des_toolkit.input_modeling import TimeVaryingArrivalRate

st.title("Time-varying arrival rate")
st.caption("Estimate non-stationary arrival rates λ(t) from raw arrival timestamps (e.g., ED rush hours, airport flight banks).")

with st.container(border=True):
    arrivals = load_series_widget(
        "tv_arr",
        "Arrival timestamps (e.g., hours of day)",
        "0.1,0.5,1.2,1.8,2.1,3.3,4.5,5.1,6.0,7.2,8.1,8.9,9.5,10.0,11.1,12.3,13.0,14.5,15.2,16.0,17.1,18.5,19.0,20.2,21.5,22.0,23.1",
    )
    c1, c2, c3 = st.columns([1, 1, 1], vertical_alignment="bottom")
    horizon = c1.number_input("Horizon (same unit as timestamps)", min_value=1.0, value=24.0)
    n_intervals = c2.slider("Number of intervals", 4, 48, 24)
    smooth = c3.toggle("Show KDE-smoothed rate", value=True)
    run_btn = st.button("Estimate arrival rates", type="primary", icon=":material/play_arrow:")

if run_btn:
    if len(arrivals) == 0:
        st.error("No valid arrival timestamps provided.", icon=":material/error:")
        st.stop()

    arr = TimeVaryingArrivalRate(arrivals, horizon=horizon, n_intervals=n_intervals)
    df_rates = arr.piecewise_rates()
    peak = arr.peak_hours(3)

    m1, m2, m3 = st.columns(3)
    m1.metric("Total arrivals", f"{len(arrivals)}", border=True)
    m2.metric("Mean rate", f"{len(arrivals) / horizon:.3f} / unit", border=True)
    m3.metric("Peak interval rate", f"{df_rates['rate'].max():.3f} / unit", border=True)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df_rates["interval_start"], y=df_rates["rate"],
        name="Piecewise rate", marker_color="#06b6d4", opacity=0.75,
        width=df_rates["interval_start"].diff().median() * 0.9,
    ))
    if smooth:
        try:
            df_smooth = arr.smoothed_rates()
            fig.add_trace(go.Scatter(
                x=df_smooth["t"], y=df_smooth["rate"],
                name="KDE-smoothed", line=dict(color="#f59e0b", width=2.5),
            ))
        except Exception as e:
            st.warning(f"KDE smoothing skipped: {e}")

    fig.update_layout(
        title="Arrival rate λ(t)", xaxis_title="Time", yaxis_title="Arrivals / unit time",
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,28,51,0.55)",
        height=400,
    )
    st.plotly_chart(fig, width="stretch")

    c_left, c_right = st.columns([2, 1])
    with c_left:
        st.subheader("Piecewise interval rates", anchor=False)
        st.dataframe(df_rates.round(4), width="stretch")
    with c_right:
        st.subheader("Top 3 peak intervals", anchor=False)
        st.dataframe(peak.round(4), width="stretch")

    st.download_button(
        "Download rates (CSV)",
        df_rates.to_csv(index=False),
        file_name="arrival_rates.csv",
        mime="text/csv",
        icon=":material/download:",
    )
