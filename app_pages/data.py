"""Data page: upload CSV files once, validate them, and reuse them on every page."""

import pandas as pd
import streamlit as st

from des_toolkit.dashboard import data_store as ds

st.title("Data")
st.caption(
    "Upload your CSV files here once. Each file is checked right away and saved for this session, "
    "so every tool in the sidebar can use it without uploading again."
)

with st.container(border=True):
    st.subheader("1. Upload CSV files", anchor=False)
    files = st.file_uploader(
        "Upload one or more CSV files",
        type=["csv"],
        accept_multiple_files=True,
        key="data_page_uploader",
        help="For example: real inter-arrival times, simulation output per replication, observed counts.",
    )
    for f in files or []:
        try:
            name, added = ds.ingest_upload(f)
            if added:
                st.toast(f"Saved '{name}'", icon=":material/check_circle:")
        except ValueError as e:
            st.error(str(e), icon=":material/error:")

datasets = ds.list_datasets()
if not datasets:
    st.info(
        "No data uploaded yet. Upload a CSV above. You can also paste numbers directly on each tool page.",
        icon=":material/info:",
    )
    st.stop()

st.subheader("2. Check your data", anchor=False)
_STATUS_ICON = {"OK": "✅ OK", "Issues": "⚠️ Issues", "Not numeric": "➖ Not numeric"}

for tab, name in zip(st.tabs(datasets), datasets):
    with tab:
        entry = ds.get_dataset(name)
        df = entry["df"]

        top = st.columns([3, 2, 1], vertical_alignment="center")
        top[0].markdown(f"**{len(df)} rows · {len(df.columns)} columns**")
        allow_neg = top[1].toggle(
            "Negative values are allowed",
            value=entry["allow_negative"],
            key=f"allow_neg_{name}",
            help="Turn on for KPIs that can be negative (e.g. differences, profit). "
                 "Times and counts should never be negative.",
        )
        ds.set_allow_negative(name, allow_neg)
        if top[2].button("Remove", key=f"remove_{name}", icon=":material/delete:"):
            ds.remove_dataset(name)
            st.rerun()

        report = entry["report"]
        n_issues = int((report["Status"] == "Issues").sum())
        n_ok = int((report["Status"] == "OK").sum())
        if n_issues:
            st.warning(
                f"{n_issues} column(s) have problems. Tools will skip the invalid rows; "
                "fix the source file if those rows matter.",
                icon=":material/warning:",
            )
        elif n_ok:
            st.success(f"All {n_ok} numeric column(s) passed validation.", icon=":material/check_circle:")
        else:
            st.error("No numeric columns found in this file.", icon=":material/error:")

        shown = report.copy()
        shown["Status"] = shown["Status"].map(_STATUS_ICON)
        st.dataframe(shown, width="stretch", hide_index=True)

        with st.expander("Preview first 10 rows"):
            st.dataframe(df.head(10), width="stretch")

        bad_cols = report.loc[report["Status"] == "Issues", "Column"].tolist()
        if bad_cols:
            with st.expander("Show invalid rows"):
                col = st.selectbox("Column", bad_cols, key=f"bad_col_{name}")
                series = df[col]
                numeric = pd.to_numeric(series, errors="coerce")
                bad = series.isna() | numeric.isna() | ~numeric.abs().lt(float("inf"))
                if not allow_neg:
                    bad |= numeric < 0
                st.dataframe(df.loc[bad.fillna(True)], width="stretch")

st.info(
    "Next step: open any tool in the sidebar and pick **Uploaded data** as the source.",
    icon=":material/arrow_forward:",
)
