"""Distribution Fitting page."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from des_toolkit.dashboard.ui import csv_to_array, generate_sample_data, parse_data_input
from des_toolkit.input_modeling import DistributionFitter

st.title("Distribution fitting")
st.caption("Fit Exponential, Erlang, Weibull, Lognormal, and Triangular distributions with KS, Chi-Square, and Anderson-Darling tests.")

with st.container(border=True):
    st.subheader("1. Load input data", anchor=False)
    input_method = st.segmented_control(
        "Input method",
        options=["Paste numbers", "Upload CSV", "Use sample data"],
        default="Paste numbers",
        label_visibility="collapsed",
    )

    data = np.array([], dtype=float)
    if input_method == "Paste numbers":
        raw = st.text_area(
            "Observations (comma, space, or newline separated)",
            "2.3, 1.1, 5.4, 0.8, 3.2, 4.1, 0.5, 6.7, 2.9, 1.3, 3.8, 1.9, 4.4, 2.1, 0.9",
            height=100,
        )
        if raw.strip():
            data = parse_data_input(raw)
    elif input_method == "Upload CSV":
        f = st.file_uploader("Upload CSV file", type=["csv"])
        if f is not None:
            df_preview = pd.read_csv(f)
            f.seek(0)
            st.dataframe(df_preview.head(), width="stretch")
            col_name = st.selectbox("Select numeric column", df_preview.columns)
            data = csv_to_array(f, col_name)
    else:
        c1, c2 = st.columns([2, 1])
        kind = c1.selectbox(
            "Sample distribution",
            ["Exponential(rate=0.5)", "Weibull(shape=2, scale=10)", "Lognormal(μ=2, σ=0.5)", "Triangular(5,10,20)"],
        )
        n = c2.slider("Sample size", 50, 2000, 300)
        data = generate_sample_data(kind, n)

if len(data) < 5:
    st.info("Load at least 5 numeric observations above to run distribution fitting.", icon=":material/info:")
    st.stop()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Observations", f"{len(data)}", border=True)
m2.metric("Mean", f"{data.mean():.3f}", border=True)
m3.metric("Std dev", f"{data.std(ddof=1):.3f}", border=True)
m4.metric("Range", f"[{data.min():.2f}, {data.max():.2f}]", border=True)

with st.container(border=True):
    st.subheader("2. Fitting settings", anchor=False)
    col_a, col_b = st.columns([2, 1])
    dists_to_fit = col_a.pills(
        "Distributions to fit",
        options=["exponential", "erlang", "weibull", "lognormal", "triangular"],
        default=["exponential", "erlang", "weibull", "lognormal", "triangular"],
        selection_mode="multi",
    )
    bins = col_b.slider("Histogram bins (Chi-Square)", 5, 50, max(10, int(np.sqrt(len(data)))))
    run_btn = st.button("Run fitting", type="primary", icon=":material/play_arrow:", width="content")

if run_btn:
    if not dists_to_fit:
        st.warning("Select at least one distribution to fit.", icon=":material/warning:")
        st.stop()

    try:
        fitter = DistributionFitter(data, bins=bins)
    except ValueError as e:
        st.error(str(e), icon=":material/error:")
        st.stop()

    results = {}
    with st.spinner("Fitting distributions..."):
        for d in dists_to_fit:
            try:
                results[d] = fitter.fit(d)
            except Exception as e:
                st.warning(f"Could not fit {d}: {e}")

    if not results:
        st.error("No distributions could be fitted to this dataset.", icon=":material/error:")
        st.stop()

    rows = []
    for name, r in results.items():
        rows.append({
            "Distribution": name.capitalize(),
            "Parameters": str(r.params),
            "KS p-value": round(r.ks_pvalue, 4),
            "KS": "PASS" if r.ks_passed else "FAIL",
            "Chi2 p-value": round(r.chi2_pvalue, 4),
            "Chi2": "PASS" if r.chi2_passed else "FAIL",
            "AD": "PASS" if r.ad_passed else "FAIL",
            "AIC": round(r.aic, 2),
            "BIC": round(r.bic, 2),
            "All Pass": r.all_tests_passed,
        })
    tbl = pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)

    best = min(results.values(), key=lambda x: x.aic)
    st.success(
        f"**{best.distribution.capitalize()}** — Parameters: `{best.params}` (AIC: {best.aic:.2f})",
        title="Best fit by AIC",
        icon=":material/check_circle:",
    )

    st.dataframe(tbl, width="stretch")

    col_chart1, col_chart2 = st.columns(2)
    with col_chart1:
        fig = go.Figure()
        counts, edges = np.histogram(data, bins=bins, density=True)
        bin_centers = 0.5 * (edges[:-1] + edges[1:])
        fig.add_trace(go.Bar(
            x=bin_centers, y=counts, name="Observed", opacity=0.45,
            marker_color="#06b6d4", width=(edges[1] - edges[0]) * 0.9,
        ))
        x_range = np.linspace(max(0.0, data.min()), data.max(), 300)
        colors = ["#f59e0b", "#10b981", "#8b5cf6", "#f43f5e", "#38bdf8"]
        for idx, (name, _) in enumerate(results.items()):
            try:
                frozen = fitter.get_frozen_distribution(name)
                fig.add_trace(go.Scatter(
                    x=x_range, y=frozen.pdf(x_range), name=name.capitalize(),
                    line=dict(width=2, color=colors[idx % len(colors)]),
                ))
            except Exception:
                pass
        fig.update_layout(
            title="Empirical histogram vs. fitted PDFs",
            xaxis_title="Value", yaxis_title="Density",
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,28,51,0.55)",
            legend=dict(orientation="h"), height=420,
        )
        st.plotly_chart(fig, width="stretch")

    with col_chart2:
        frozen_best = fitter.get_frozen_distribution(best.distribution)
        sorted_data = np.sort(data)
        n_pts = len(sorted_data)
        probs = (np.arange(1, n_pts + 1) - 0.5) / n_pts
        theoretical = frozen_best.ppf(probs)
        qq_fig = go.Figure()
        qq_fig.add_trace(go.Scatter(
            x=theoretical, y=sorted_data, mode="markers",
            name="Data", marker=dict(color="#06b6d4", size=5),
        ))
        mn, mx = min(theoretical.min(), sorted_data.min()), max(theoretical.max(), sorted_data.max())
        qq_fig.add_trace(go.Scatter(
            x=[mn, mx], y=[mn, mx], mode="lines",
            name="45° reference", line=dict(color="#f59e0b", dash="dash"),
        ))
        qq_fig.update_layout(
            title=f"Q-Q plot ({best.distribution.capitalize()})",
            xaxis_title="Theoretical quantiles", yaxis_title="Sample quantiles",
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,28,51,0.55)",
            height=420,
        )
        st.plotly_chart(qq_fig, width="stretch")

    st.download_button(
        "Download fit results (CSV)",
        tbl.to_csv(index=False),
        file_name="fit_results.csv",
        mime="text/csv",
        icon=":material/download:",
    )

    with st.container(border=True):
        st.subheader("Use in your Python simulator", anchor=False)
        st.code(DistributionFitter.to_python_code(best, size=1000, seed=42), language="python")
