"""Home & Overview page for the DES Analysis Toolkit."""

import streamlit as st

st.title("DES Analysis Toolkit")
st.caption("Group 6 · Calibration & Output Analysis Suite · Software Engineering")

st.markdown(
    ":blue-badge[v0.1.0] :green-badge[Python 3.10+] :violet-badge[Ch. 3 & Ch. 8] :orange-badge[Groups 1–8]"
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Distributions", "5", help="Exponential, Erlang, Weibull, Lognormal, Triangular", border=True)
c2.metric("Goodness-of-Fit", "3 Tests", help="Kolmogorov-Smirnov, Chi-Square, Anderson-Darling", border=True)
c3.metric("Output Tools", "6", help="Warm-up, Batch Means, Replication CI, Paired t-test, Reps, GEH, RSM", border=True)
c4.metric("Groups Supported", "G1 – G8", help="Shared calibration and validation toolkit", border=True)

col_left, col_right = st.columns([3, 2])

with col_left:
    with st.container(border=True):
        st.subheader("Available modules", anchor=False)
        st.markdown(
            """
| Module | Purpose |
|---|---|
| **Distribution fitting** | Fit Exponential, Erlang, Weibull, Lognormal, Triangular with KS, Chi-Square & AD tests |
| **Time-varying arrivals** | Estimate non-stationary arrival rates λ(t) from timestamps |
| **Warm-up detection** | Identify transient period via Welch's moving-average method |
| **Confidence intervals** | Compute CIs for 30 independent replications or steady-state batch means |
| **Scenario comparison** | Paired t-test across matched replications |
| **Replications calculator** | Determine required simulation runs for target precision |
| **GEH validation** | Validate simulated vs. real counts with GEH & Pearson r |
| **Response surface** | Fit quadratic surface and optimize KPI parameters |
"""
        )

with col_right:
    with st.container(border=True):
        st.subheader("Quick start", anchor=False)
        st.markdown(
            """
1. Pick a tool from the **sidebar navigation**.
2. **Paste numbers** or **upload a CSV** column.
3. Adjust parameters and click **Run**.
4. **Download** fitted tables or validation CSVs for your report.
"""
        )
        st.info(
            "Install as a Python package in your simulation repo with `pip install -e .` "
            "or see `docs/user_guide.md` for code snippets.",
            title="Python API available",
            icon=":material/terminal:",
        )
