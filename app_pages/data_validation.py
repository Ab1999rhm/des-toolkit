
"""Data Validation page for the DES Analysis Toolkit."""

import pandas as pd
import streamlit as st

from des_toolkit.utils.data_validation import validate_numeric_data

st.title("Input Data Validation")

st.caption(
    "Check your simulation dataset before performing "
    "statistical analysis."
)

uploaded_file = st.file_uploader(
    "Upload your simulation CSV file",
    type=["csv"],
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        if df.empty:
            st.error("The uploaded CSV file is empty.")
            st.stop()

        st.subheader("Dataset Preview")
        st.dataframe(df.head(10), width="stretch")

        column = st.selectbox(
            "Select the column you want to validate",
            df.columns,
        )

        result = validate_numeric_data(
            df[column],
            min_observations=5,
            allow_negative=False,
        )

        st.subheader("Validation Results")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total rows", result["total_rows"])
        col2.metric("Valid values", result["valid_count"])
        col3.metric("Invalid values", result["invalid_count"])

        st.write("**Data quality checks**")

        for check, count in result["counts"].items():
            st.write(f"- {check.replace('_', ' ').title()}: {count}")

        if result["is_valid"]:
            st.success(
                "Your dataset passed all validation checks!"
            )
            st.write(
                "The data is ready for further analysis."
            )
        else:
            st.error(
                "Your dataset contains problems. "
                "Please correct them before analysis."
            )

            for error in result["errors"]:
                st.warning(error)

    except Exception as error:
        st.error(f"Could not process the CSV file: {error}")

else:
    st.info("Upload a CSV file to start validating your data.")
