"""
DES Toolkit — Streamlit Dashboard
===================================
Full interactive dashboard for input modeling and output analysis.
Run with:  streamlit run app.py

Pages:
  1. Home
  2. Distribution Fitting
  3. Time-Varying Arrivals
  4. Warm-up Detection
  5. Confidence Intervals (Batch Means)
  6. Scenario Comparison (Paired t-test)
  7. Replications Calculator
  8. GEH Validation
  9. Response Surface Optimizer
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats

from des_toolkit.input_modeling import DistributionFitter, TimeVaryingArrivalRate, VariateGenerator
from des_toolkit.output_analysis import (
    WarmupDetector, BatchMeansCI, ReplicationCI, PairedTTest,
    ReplicationsCalculator, GEHValidator, ResponseSurface,
)

# ─────────────────────────────────────────
# Page config
# ─────────────────────────────────────────
st.set_page_config(
    page_title="DES Analysis Toolkit — Group 6",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────
# Sidebar navigation
# ─────────────────────────────────────────
PAGES = [
    "🏠 Home",
    "📈 Distribution Fitting",
    "⏱️ Time-Varying Arrivals",
    "🔥 Warm-up Detection",
    "📊 Confidence Intervals",
    "⚖️ Scenario Comparison",
    "🔁 Replications Calculator",
    "✅ GEH Validation",
    "🎯 Response Surface Optimizer",
]

st.sidebar.title("DES Toolkit — Group 6")
st.sidebar.caption("Software Engineering · Sisay Negash · Oct 2026")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate", PAGES)
st.sidebar.markdown("---")
st.sidebar.info(
    "**How to use:** Upload your CSV data or paste values, "
    "then adjust parameters on the right panel. "
    "Results update instantly."
)

# ─────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────

def parse_data_input(text: str) -> np.ndarray:
    """Parse comma/newline/space separated numbers from a text box."""
    text = text.replace(",", " ").replace(";", " ")
    nums = []
    for tok in text.split():
        try:
            nums.append(float(tok))
        except ValueError:
            pass
    return np.array(nums)


def csv_to_array(uploaded_file, col: str) -> np.ndarray:
    df = pd.read_csv(uploaded_file)
    if col not in df.columns:
        st.error(f"Column '{col}' not found. Available: {list(df.columns)}")
        return np.array([])
    return pd.to_numeric(df[col], errors="coerce").dropna().values.astype(float)


def load_series_widget(key_prefix: str, label: str, default_text: str) -> np.ndarray:
    """Reusable widget allowing either pasted numbers or CSV column upload."""
    mode = st.radio(f"{label} — Input method", ["Paste numbers", "Upload CSV"],
                    horizontal=True, key=f"{key_prefix}_mode")
    if mode == "Paste numbers":
        raw = st.text_area(label, default_text, key=f"{key_prefix}_text")
        return parse_data_input(raw) if raw.strip() else np.array([])
    f = st.file_uploader(f"Upload CSV for {label}", type=["csv"], key=f"{key_prefix}_csv")
    if f:
        df_prev = pd.read_csv(f)
        f.seek(0)
        col = st.selectbox("Select numeric column", df_prev.columns, key=f"{key_prefix}_col")
        return csv_to_array(f, col)
    return np.array([])


def sample_data_expander(label="📋 Use sample data instead"):
    with st.expander(label):
        kind = st.selectbox("Sample distribution", ["Exponential(rate=0.5)", "Weibull(shape=2, scale=10)",
                                                      "Lognormal(μ=2, σ=0.5)", "Triangular(5,10,20)"])
        n = st.slider("Sample size", 50, 2000, 300)
        rng = np.random.default_rng(42)
        if "Exponential" in kind:
            d = rng.exponential(scale=2.0, size=n)
        elif "Weibull" in kind:
            d = 10 * rng.weibull(2.0, size=n)
        elif "Lognormal" in kind:
            d = rng.lognormal(mean=2, sigma=0.5, size=n)
        else:
            d = rng.triangular(5, 10, 20, size=n)
        st.write(f"Generated {n} samples. Preview: {d[:5].round(3)}")
        return d
    return None


# ══════════════════════════════════════════════════════════════════
# PAGE: HOME
# ══════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.title("📊 DES Analysis Toolkit")
    st.subheader("Group 6 · Calibration & Analysis Tool · Software Engineering")

    st.markdown("""
    This toolkit is used by **all simulation groups** (G1–G5, G7, G8) in the
    *Modeling and Simulation of Discrete-Event Systems* course project.

    ---
    ### What you can do here

    | Page | Purpose |
    |------|---------|
    | 📈 Distribution Fitting | Fit Exponential/Erlang/Weibull/Lognormal/Triangular + KS/χ²/AD tests |
    | ⏱️ Time-Varying Arrivals | Estimate λ(t) from arrival timestamps |
    | 🔥 Warm-up Detection | Find where your simulation reaches steady-state (Welch's method) |
    | 📊 Confidence Intervals | Batch-means CI for simulation KPIs |
    | ⚖️ Scenario Comparison | Paired t-test to compare two scenarios |
    | 🔁 Replications Calculator | How many runs do you need? |
    | ✅ GEH Validation | Compare simulated vs. real counts (GEH + Pearson r) |
    | 🎯 Response Surface | Find the optimal parameter setting for your KPI |

    ---
    ### Quick Start
    1. Upload a CSV or paste numbers in any page.
    2. Adjust parameters using the sliders.
    3. Download results as CSV or copy the fitted parameters into your simulator.

    ---
    **Tech stack:** Python 3.10 · SciPy · statsmodels · pandas · Streamlit · Plotly

    **Report issues →** [GitHub Issue Tracker](https://github.com/your-org/des-toolkit/issues)
    """)

    col1, col2, col3 = st.columns(3)
    col1.metric("Distributions supported", "5")
    col2.metric("GOF tests", "3 (KS, χ², AD)")
    col3.metric("Output analysis tools", "6")


# ══════════════════════════════════════════════════════════════════
# PAGE: DISTRIBUTION FITTING
# ══════════════════════════════════════════════════════════════════
elif page == "📈 Distribution Fitting":
    st.title("📈 Distribution Fitting")
    st.caption("Fit Exponential, Erlang, Weibull, Lognormal, Triangular — with KS, χ², and Anderson-Darling tests.")

    # ── Data input ──
    st.subheader("1. Load Data")
    input_method = st.radio("Input method", ["Paste numbers", "Upload CSV", "Use sample data"], horizontal=True)
    data = None

    if input_method == "Paste numbers":
        raw = st.text_area("Paste your data (comma, space, or newline separated):",
                           "2.3, 1.1, 5.4, 0.8, 3.2, 4.1, 0.5, 6.7, 2.9, 1.3")
        if raw.strip():
            data = parse_data_input(raw)

    elif input_method == "Upload CSV":
        f = st.file_uploader("Upload CSV", type=["csv"])
        if f:
            df_preview = pd.read_csv(f)
            f.seek(0)
            st.dataframe(df_preview.head(), use_container_width=True)
            col_name = st.selectbox("Select column", df_preview.columns)
            data = csv_to_array(f, col_name)

    else:
        data = sample_data_expander("📋 Sample Data Settings")

    if data is None or len(data) == 0:
        st.info("👆 Load data above to begin.")
        st.stop()

    st.success(f"Loaded {len(data)} observations.  Mean={data.mean():.3f}  Std={data.std():.3f}")

    # ── Settings ──
    st.subheader("2. Settings")
    col_a, col_b = st.columns(2)
    dists_to_fit = col_a.multiselect(
        "Distributions to fit",
        ["exponential", "erlang", "weibull", "lognormal", "triangular"],
        default=["exponential", "erlang", "weibull", "lognormal", "triangular"],
    )
    bins = col_b.slider("Histogram bins (for χ² test)", 5, 50, max(10, int(np.sqrt(len(data)))))

    # ── Fit ──
    if st.button("▶ Run Fitting", type="primary"):
        fitter = DistributionFitter(data, bins=bins)
        results = {}
        with st.spinner("Fitting distributions..."):
            for d in dists_to_fit:
                try:
                    results[d] = fitter.fit(d)
                except Exception as e:
                    st.warning(f"Could not fit {d}: {e}")

        if not results:
            st.error("No distributions fitted.")
            st.stop()

        st.subheader("3. Results")

        # Summary table
        rows = []
        for name, r in results.items():
            rows.append({
                "Distribution": name.capitalize(),
                "Parameters": str(r.params),
                "KS p-value": round(r.ks_pvalue, 4),
                "KS ✓": "✓" if r.ks_passed else "✗",
                "χ² p-value": round(r.chi2_pvalue, 4),
                "χ² ✓": "✓" if r.chi2_passed else "✗",
                "AD ✓": "✓" if r.ad_passed else "✗",
                "AIC": round(r.aic, 2),
                "BIC": round(r.bic, 2),
                "All Pass": "✅" if r.all_tests_passed else "❌",
            })
        tbl = pd.DataFrame(rows)
        st.dataframe(tbl, use_container_width=True)

        # Best fit
        best = min(results.values(), key=lambda x: x.aic)
        st.success(f"★ Best fit by AIC: **{best.distribution.capitalize()}** — Parameters: `{best.params}`")

        # Histogram + PDFs
        st.subheader("4. Histogram vs. Fitted PDFs")
        fig = go.Figure()
        counts, edges = np.histogram(data, bins=bins, density=True)
        bin_centers = 0.5 * (edges[:-1] + edges[1:])
        fig.add_trace(go.Bar(x=bin_centers, y=counts, name="Data", opacity=0.5,
                             marker_color="steelblue", width=(edges[1]-edges[0])*0.9))

        x_range = np.linspace(max(0, data.min()), data.max(), 300)
        colors = px.colors.qualitative.Set1
        for idx, (name, r) in enumerate(results.items()):
            try:
                frozen = fitter.get_frozen_distribution(name)
                y_pdf = frozen.pdf(x_range)
                fig.add_trace(go.Scatter(x=x_range, y=y_pdf, name=name.capitalize(),
                                         line=dict(width=2, color=colors[idx % len(colors)])))
            except Exception:
                pass

        fig.update_layout(title="Empirical Histogram vs Fitted PDFs",
                          xaxis_title="Value", yaxis_title="Density",
                          legend=dict(orientation="h"), height=420)
        st.plotly_chart(fig, use_container_width=True)

        # QQ plot for best
        st.subheader(f"5. Q-Q Plot — {best.distribution.capitalize()}")
        frozen_best = fitter.get_frozen_distribution(best.distribution)
        sorted_data = np.sort(data)
        n = len(sorted_data)
        probs = (np.arange(1, n + 1) - 0.5) / n
        theoretical = frozen_best.ppf(probs)
        qq_fig = go.Figure()
        qq_fig.add_trace(go.Scatter(x=theoretical, y=sorted_data, mode="markers",
                                     name="Data", marker=dict(color="steelblue", size=4)))
        mn, mx = min(theoretical.min(), sorted_data.min()), max(theoretical.max(), sorted_data.max())
        qq_fig.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines",
                                     name="Perfect fit", line=dict(color="red", dash="dash")))
        qq_fig.update_layout(title=f"Q-Q Plot: {best.distribution.capitalize()}",
                              xaxis_title="Theoretical Quantiles",
                              yaxis_title="Sample Quantiles", height=380)
        st.plotly_chart(qq_fig, use_container_width=True)

        # Download
        csv_out = tbl.to_csv(index=False)
        st.download_button("⬇ Download results as CSV", csv_out,
                           file_name="fit_results.csv", mime="text/csv")


# ══════════════════════════════════════════════════════════════════
# PAGE: TIME-VARYING ARRIVALS
# ══════════════════════════════════════════════════════════════════
elif page == "⏱️ Time-Varying Arrivals":
    st.title("⏱️ Time-Varying Arrival Rate")
    st.caption("Estimate λ(t) from raw arrival timestamps (e.g., patient arrivals, ship dockings).")

    arrivals = load_series_widget(
        "tv_arr",
        "Arrival timestamps (e.g. hours of day)",
        "0.1,0.5,1.2,1.8,2.1,3.3,4.5,5.1,6.0,7.2,8.1,8.9,9.5,10.0,11.1,12.3,13.0,14.5,15.2,16.0,17.1,18.5,19.0,20.2,21.5,22.0,23.1",
    )
    horizon = st.number_input("Horizon (same unit as arrival times, e.g. 24 for hours):", min_value=1.0, value=24.0)
    n_intervals = st.slider("Number of intervals", 4, 48, 24)
    smooth = st.checkbox("Show smoothed (KDE) rate", value=True)

    if st.button("▶ Estimate Arrival Rates", type="primary"):
        if len(arrivals) == 0:
            st.error("No valid arrivals parsed.")
            st.stop()

        arr = TimeVaryingArrivalRate(arrivals, horizon=horizon, n_intervals=n_intervals)
        df_rates = arr.piecewise_rates()
        st.subheader("Piecewise Constant Rates")
        st.dataframe(df_rates.round(4), use_container_width=True)

        fig = go.Figure()
        fig.add_trace(go.Bar(x=df_rates["interval_start"], y=df_rates["rate"],
                             name="Piecewise rate", marker_color="steelblue",
                             width=df_rates["interval_start"].diff().median() * 0.9))
        if smooth:
            try:
                df_smooth = arr.smoothed_rates()
                fig.add_trace(go.Scatter(x=df_smooth["t"], y=df_smooth["rate"],
                                         name="KDE-smoothed", line=dict(color="red", width=2)))
            except Exception as e:
                st.warning(f"Smoothing failed: {e}")

        fig.update_layout(title="Arrival Rate λ(t)", xaxis_title="Time",
                          yaxis_title="Arrivals / unit time", height=400)
        st.plotly_chart(fig, use_container_width=True)

        st.info(arr.summary())
        peak = arr.peak_hours(3)
        st.subheader("Top 3 Peak Intervals")
        st.dataframe(peak.round(4), use_container_width=True)
        st.download_button("⬇ Download rates CSV", df_rates.to_csv(index=False),
                           file_name="arrival_rates.csv", mime="text/csv")


# ══════════════════════════════════════════════════════════════════
# PAGE: WARM-UP DETECTION
# ══════════════════════════════════════════════════════════════════
elif page == "🔥 Warm-up Detection":
    st.title("🔥 Warm-up Detection")
    st.caption("Welch's moving-average method — identifies where your simulation reaches steady state.")

    data = load_series_widget(
        "warmup",
        "Time-series observations (e.g. queue lengths over time)",
        "0, 2, 8, 15, 22, 18, 14, 12, 10, 9, 10, 8, 9, 11, 10, 9, 10, 10, 9, 11, 10, 9, 10, 10",
    )
    window = st.slider("Moving average window", 3, 50, 10)

    if st.button("▶ Detect Warm-up", type="primary"):
        if len(data) < 10:
            st.error("Need at least 10 observations.")
            st.stop()

        wd = WarmupDetector(data, window=window)
        warmup_idx = wd.detect()
        df_summary = wd.summary_df()

        st.success(f"Warm-up ends at observation **{warmup_idx}** "
                   f"({wd.warmup_fraction()*100:.1f}% of data discarded).")

        fig = go.Figure()
        warmup_part = df_summary[df_summary["is_warmup"]]
        steady_part = df_summary[~df_summary["is_warmup"]]

        fig.add_trace(go.Scatter(x=warmup_part["index"], y=warmup_part["observation"],
                                  mode="lines", name="Warm-up", line=dict(color="tomato")))
        fig.add_trace(go.Scatter(x=steady_part["index"], y=steady_part["observation"],
                                  mode="lines", name="Steady state", line=dict(color="steelblue")))
        fig.add_trace(go.Scatter(x=df_summary["index"], y=df_summary["moving_avg"],
                                  mode="lines", name="Moving avg",
                                  line=dict(color="orange", dash="dash", width=2)))
        fig.add_vline(x=warmup_idx, line_dash="dot", line_color="black",
                      annotation_text=f"Warm-up end: {warmup_idx}")
        fig.update_layout(title="Time-Series with Warm-up Detection",
                          xaxis_title="Observation index",
                          yaxis_title="Value", height=420)
        st.plotly_chart(fig, use_container_width=True)

        ss = wd.steady_state_data()
        col1, col2, col3 = st.columns(3)
        col1.metric("Warm-up observations", warmup_idx)
        col2.metric("Steady-state observations", len(ss))
        col3.metric("Steady-state mean", f"{ss.mean():.4f}")

        st.download_button("⬇ Download annotated data", df_summary.to_csv(index=False),
                           file_name="warmup_detection.csv", mime="text/csv")


# ══════════════════════════════════════════════════════════════════
# PAGE: CONFIDENCE INTERVALS
# ══════════════════════════════════════════════════════════════════
elif page == "📊 Confidence Intervals":
    st.title("📊 Confidence Intervals")
    st.caption("Compute confidence intervals for simulation KPIs — either from independent replications (e.g. 30 runs) or a long steady-state run (batch means).")

    ci_mode = st.radio(
        "Analysis mode",
        ["Independent Replications (e.g. 30 runs)", "Steady-State Batch Means (long time-series)"],
        horizontal=True,
    )
    data = load_series_widget(
        "ci_data",
        "KPI observations",
        "12.1, 11.8, 12.5, 11.9, 12.3, 12.0, 11.7, 12.4, 12.2, 11.6, 12.1, 12.3, 11.9, 12.0, 12.4",
    )

    if ci_mode.startswith("Steady-State"):
        col_a, col_b = st.columns(2)
        n_batches = col_a.slider("Number of batches", 5, 50, 25)
        confidence = col_b.select_slider("Confidence level", [0.90, 0.95, 0.99], value=0.95)
    else:
        n_batches = None
        confidence = st.select_slider("Confidence level", [0.90, 0.95, 0.99], value=0.95)

    if st.button("▶ Compute CI", type="primary"):
        if ci_mode.startswith("Steady-State"):
            if len(data) < n_batches * 2:
                st.error(f"Need at least {n_batches * 2} observations for {n_batches} batches. Got {len(data)}.")
                st.stop()
            bm = BatchMeansCI(data, n_batches=n_batches, confidence=confidence)
            result = bm.compute()
            df_batches = bm.batch_means_series()
        else:
            if len(data) < 2:
                st.error(f"Need at least 2 replication values. Got {len(data)}.")
                st.stop()
            result = ReplicationCI(data, confidence=confidence).compute()
            df_batches = pd.DataFrame({"batch": np.arange(1, len(data) + 1), "batch_mean": data})

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Mean", f"{result.mean:.4f}")
        col2.metric(f"{confidence*100:.0f}% CI Lower", f"{result.ci_lower:.4f}")
        col3.metric(f"{confidence*100:.0f}% CI Upper", f"{result.ci_upper:.4f}")
        col4.metric("Half-width ±", f"{result.half_width:.4f}")

        fig = go.Figure()
        x_label = "Batch" if ci_mode.startswith("Steady-State") else "Replication"
        fig.add_trace(go.Bar(x=df_batches["batch"], y=df_batches["batch_mean"],
                             name=f"{x_label} mean", marker_color="steelblue"))
        fig.add_hline(y=result.mean, line_color="orange", line_dash="dash", annotation_text="Grand mean")
        fig.add_hline(y=result.ci_lower, line_color="green", line_dash="dot", annotation_text="CI lower")
        fig.add_hline(y=result.ci_upper, line_color="green", line_dash="dot", annotation_text="CI upper")
        fig.update_layout(title=f"{x_label} Values with Confidence Interval",
                          xaxis_title=x_label, yaxis_title="KPI Value", height=400)
        st.plotly_chart(fig, use_container_width=True)
        st.code(result.summary())


# ══════════════════════════════════════════════════════════════════
# PAGE: SCENARIO COMPARISON
# ══════════════════════════════════════════════════════════════════
elif page == "⚖️ Scenario Comparison":
    st.title("⚖️ Scenario Comparison — Paired t-test")
    st.caption("Compare two simulation scenarios across matched replications.")

    col_a, col_b = st.columns(2)
    with col_a:
        label_a = st.text_input("Scenario A label", "Baseline")
        a = load_series_widget("pair_a", f"KPI values for {label_a}",
                               "12.3,11.8,13.1,12.5,11.9,12.7,12.0,13.3,11.5,12.8")
    with col_b:
        label_b = st.text_input("Scenario B label", "New Policy")
        b = load_series_widget("pair_b", f"KPI values for {label_b}",
                               "9.1,8.5,9.8,8.9,9.3,8.7,9.0,10.1,8.4,9.2")
    confidence = st.select_slider("Confidence level", [0.90, 0.95, 0.99], value=0.95)

    if st.button("▶ Run Paired t-test", type="primary"):
        if len(a) != len(b) or len(a) == 0:
            st.error(f"Both scenarios must have equal number of replications. Got {len(a)} vs {len(b)}.")
            st.stop()

        test = PairedTTest(a, b, confidence=confidence, label_a=label_a, label_b=label_b)
        result = test.run()
        df_diff = test.differences_df()

        if result.significant:
            st.success(f"✅ Significant difference detected (p={result.p_value:.4f})")
        else:
            st.warning(f"⚠️ No significant difference (p={result.p_value:.4f})")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Mean difference (B−A)", f"{result.mean_diff:.4f}")
        col2.metric("CI Lower", f"{result.ci_lower:.4f}")
        col3.metric("CI Upper", f"{result.ci_upper:.4f}")
        col4.metric("p-value", f"{result.p_value:.4f}")

        fig = go.Figure()
        fig.add_trace(go.Box(y=a, name=label_a, marker_color="steelblue"))
        fig.add_trace(go.Box(y=b, name=label_b, marker_color="tomato"))
        fig.update_layout(title="KPI Distribution per Scenario", yaxis_title="KPI Value", height=380)
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(df_diff.round(4), use_container_width=True)
        st.download_button("⬇ Download comparison CSV", df_diff.to_csv(index=False),
                           file_name="scenario_comparison.csv", mime="text/csv")


# ══════════════════════════════════════════════════════════════════
# PAGE: REPLICATIONS CALCULATOR
# ══════════════════════════════════════════════════════════════════
elif page == "🔁 Replications Calculator":
    st.title("🔁 Replications Calculator")
    st.caption("How many simulation runs do you need for a desired confidence interval width?")

    pilot = load_series_widget(
        "reps_pilot",
        "Pilot-run KPI values (at least 5 replications)",
        "12.3,11.8,13.1,12.5,11.9,12.7,12.0,13.3,11.5,12.8",
    )
    col_a, col_b, col_c = st.columns(3)
    target_hw = col_a.number_input("Target half-width", min_value=0.001, value=0.5, format="%.3f")
    confidence = col_b.select_slider("Confidence level", [0.90, 0.95, 0.99], value=0.95)
    relative = col_c.checkbox("Relative (% of mean)")

    if st.button("▶ Calculate", type="primary"):
        if len(pilot) < 5:
            st.error("Need at least 5 pilot replications.")
            st.stop()

        calc = ReplicationsCalculator(pilot, target_half_width=target_hw,
                                       confidence=confidence, relative=relative)
        n_needed = calc.compute()
        already = n_needed <= len(pilot)

        col1, col2, col3 = st.columns(3)
        col1.metric("Pilot runs", len(pilot))
        col2.metric("Replications needed", n_needed)
        col3.metric("Additional runs", max(0, n_needed - len(pilot)))

        if already:
            st.success(f"✅ Your {len(pilot)} pilot runs are already sufficient!")
        else:
            st.info(f"→ Run **{n_needed - len(pilot)} more** replications.")

        st.code(calc.report())

        # Show how half-width shrinks with n
        ns = np.arange(len(pilot), n_needed + 20)
        s = np.std(pilot, ddof=1)
        from scipy.stats import t as t_dist
        t_crit = t_dist.ppf((1 + confidence) / 2, df=len(pilot) - 1)
        hws = t_crit * s / np.sqrt(ns)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ns, y=hws, mode="lines", name="Half-width", line=dict(color="steelblue")))
        fig.add_hline(y=target_hw, line_dash="dash", line_color="red",
                      annotation_text=f"Target = {target_hw}")
        fig.add_vline(x=n_needed, line_dash="dot", line_color="orange",
                      annotation_text=f"n = {n_needed}")
        fig.update_layout(title="Half-Width vs Number of Replications",
                          xaxis_title="Replications", yaxis_title="CI Half-Width", height=380)
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════
# PAGE: GEH VALIDATION
# ══════════════════════════════════════════════════════════════════
elif page == "✅ GEH Validation":
    st.title("✅ GEH & Correlation Validation")
    st.caption("Compare simulated counts against real observed counts to validate your model.")

    col_a, col_b = st.columns(2)
    with col_a:
        sim = load_series_widget("geh_sim", "Simulated counts", "105,98,112,87,95,120,103,88,110,99")
    with col_b:
        obs = load_series_widget("geh_obs", "Observed (real) counts", "100,95,108,90,98,115,100,92,105,97")

    if st.button("▶ Validate", type="primary"):
        if len(sim) != len(obs) or len(sim) == 0:
            st.error(f"Must have equal length. Got {len(sim)} vs {len(obs)}.")
            st.stop()

        val = GEHValidator(sim, obs)
        result = val.compute()
        df_detail = val.detail_df()

        if result.passed:
            st.success(f"✅ Model PASSES GEH validation ({result.pct_below_5*100:.1f}% of counts < GEH 5, target >85%)")
        else:
            st.error(f"❌ Model FAILS GEH validation ({result.pct_below_5*100:.1f}% of counts < GEH 5, target >85%)")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Mean GEH", f"{result.mean_geh:.3f}")
        col2.metric("% GEH < 5", f"{result.pct_below_5*100:.1f}%")
        col3.metric("Pearson r", f"{result.pearson_r:.4f}")
        col4.metric("RMSE", f"{result.rmse:.4f}")

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=obs, y=sim, mode="markers", name="Counts",
                                  marker=dict(color=df_detail["geh"].values, colorscale="RdYlGn_r",
                                              size=10, showscale=True, colorbar=dict(title="GEH"))))
        mn, mx = min(obs.min(), sim.min()), max(obs.max(), sim.max())
        fig.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines",
                                  name="Perfect match", line=dict(color="gray", dash="dash")))
        fig.update_layout(title="Simulated vs Observed Counts",
                          xaxis_title="Observed", yaxis_title="Simulated", height=400)
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(df_detail.round(4), use_container_width=True)
        st.download_button("⬇ Download validation CSV", df_detail.to_csv(index=False),
                           file_name="geh_validation.csv", mime="text/csv")


# ══════════════════════════════════════════════════════════════════
# PAGE: RESPONSE SURFACE OPTIMIZER
# ══════════════════════════════════════════════════════════════════
elif page == "🎯 Response Surface Optimizer":
    st.title("🎯 Response Surface Optimizer")
    st.caption("Find the optimal input parameter(s) that minimise or maximise your KPI.")

    st.info("Enter the results of your what-if experiments: each row is one scenario setting + its KPI result.")

    # Simple 1-factor example
    raw_x = st.text_area("Factor values (x) — e.g. number of servers:", "3, 5, 7, 10, 12, 15")
    raw_y = st.text_area("KPI responses (y) — e.g. mean waiting time:", "48, 32, 20, 14, 13, 13.5")
    factor_name = st.text_input("Factor name", "n_servers")
    response_name = st.text_input("Response (KPI) name", "mean_wait_time")
    minimize_resp = st.checkbox("Minimize the KPI (uncheck to maximize)", value=True)

    if st.button("▶ Fit & Optimize", type="primary"):
        x = parse_data_input(raw_x)
        y = parse_data_input(raw_y)
        if len(x) != len(y) or len(x) < 3:
            st.error(f"Need equal-length x and y with at least 3 points. Got {len(x)} vs {len(y)}.")
            st.stop()

        rs = ResponseSurface({factor_name: x}, y, minimize_response=minimize_resp)
        result = rs.fit_and_optimize()
        df_pred = rs.prediction_df()

        direction = "minimizes" if minimize_resp else "maximizes"
        st.success(
            f"★ Optimal **{factor_name} = {result.optimal_inputs[factor_name]}** "
            f"{direction} **{response_name} = {result.optimal_response}**"
        )

        col1, col2 = st.columns(2)
        col1.metric("R² of fitted surface", f"{result.r_squared:.4f}")
        col2.metric("Optimal KPI value", f"{result.optimal_response:.4f}")

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name="Experiments",
                                  marker=dict(color="steelblue", size=10)))
        fig.add_trace(go.Scatter(x=df_pred[factor_name], y=df_pred["predicted_response"],
                                  mode="lines", name="Fitted surface",
                                  line=dict(color="orange", width=2)))
        fig.add_vline(x=result.optimal_inputs[factor_name], line_dash="dot", line_color="red",
                      annotation_text=f"Optimal: {result.optimal_inputs[factor_name]}")
        fig.update_layout(title="Response Surface",
                          xaxis_title=factor_name, yaxis_title=response_name, height=400)
        st.plotly_chart(fig, use_container_width=True)
