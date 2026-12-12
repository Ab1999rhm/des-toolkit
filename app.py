"""
DES Analysis Toolkit — Streamlit Dashboard Entrypoint (Group 6)
==================================================================
Run with:
    python -m streamlit run app.py
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import streamlit as st

from des_toolkit.dashboard.ui import apply_des_background, workspace_sidebar_status

st.set_page_config(
    page_title="DES Analysis Toolkit",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_des_background()

pg = st.navigation(
    {
        "Overview": [
            st.Page("app_pages/home.py", title="Home", icon=":material/home:", default=True),
            st.Page("app_pages/data.py", title="Data", icon=":material/upload_file:"),
        ],
        "Input Modeling": [
            st.Page("app_pages/distribution_fitting.py", title="Distribution Fitting", icon=":material/analytics:"),
            st.Page("app_pages/time_varying_arrivals.py", title="Time-Varying Arrivals", icon=":material/schedule:"),
        ],
        "Output Analysis": [
            st.Page("app_pages/warmup_detection.py", title="Warm-up Detection", icon=":material/timeline:"),
            st.Page("app_pages/confidence_intervals.py", title="Confidence Intervals", icon=":material/bar_chart:"),
            st.Page("app_pages/scenario_comparison.py", title="Scenario Comparison", icon=":material/compare_arrows:"),
            st.Page("app_pages/replications_calculator.py", title="Replications Calculator", icon=":material/repeat:"),
            st.Page("app_pages/geh_validation.py", title="GEH Validation", icon=":material/verified:"),
            st.Page("app_pages/response_surface.py", title="Response Surface", icon=":material/tune:"),
        ],
    }
)

with st.sidebar:
    workspace_sidebar_status()
    st.caption("DES Analysis Toolkit · v0.1.0")

pg.run()
