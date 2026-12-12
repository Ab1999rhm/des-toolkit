"""
Shared data workspace for the Streamlit dashboard.

Users upload a CSV once; it is validated immediately and kept in
``st.session_state`` so every page can reuse it without re-uploading.

All functions accept an optional ``state`` mapping (defaults to
``st.session_state``) so the logic can be unit-tested without Streamlit.
"""

import numpy as np
import pandas as pd

from des_toolkit.utils.data_validation import (
    is_numeric_column,
    validate_dataframe,
    validate_numeric_data,
)

_DATASETS_KEY = "des_workspace_datasets"
_INGESTED_KEY = "des_workspace_ingested"


def _state(state=None):
    if state is None:
        import streamlit as st
        state = st.session_state
    if _DATASETS_KEY not in state:
        state[_DATASETS_KEY] = {}
    if _INGESTED_KEY not in state:
        state[_INGESTED_KEY] = {}
    return state


def _unique_name(name, existing):
    if name not in existing:
        return name
    i = 2
    while f"{name} ({i})" in existing:
        i += 1
    return f"{name} ({i})"


def add_dataset(name, df, allow_negative=False, state=None):
    """Validate and store a DataFrame. Returns the (possibly de-duplicated) name."""
    s = _state(state)
    datasets = s[_DATASETS_KEY]
    name = _unique_name(str(name), datasets)
    datasets[name] = {
        "df": df,
        "allow_negative": bool(allow_negative),
        "report": validate_dataframe(df, allow_negative=allow_negative),
    }
    return name


def ingest_upload(uploaded_file, state=None):
    """
    Read an uploaded CSV and add it to the workspace once.

    The same file (by name and size) uploaded again on any page returns the
    existing dataset name instead of creating a duplicate.
    Raises ValueError if the file cannot be read or is empty.
    """
    s = _state(state)
    file_key = f"{uploaded_file.name}:{uploaded_file.size}"
    existing = s[_INGESTED_KEY].get(file_key)
    if existing is not None and existing in s[_DATASETS_KEY]:
        return existing, False
    try:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file)
    except Exception as exc:
        raise ValueError(f"Could not read '{uploaded_file.name}': {exc}") from exc
    if df.empty:
        raise ValueError(f"'{uploaded_file.name}' is empty.")
    name = add_dataset(uploaded_file.name, df, state=s)
    s[_INGESTED_KEY][file_key] = name
    return name, True


def list_datasets(state=None):
    return list(_state(state)[_DATASETS_KEY].keys())


def get_dataset(name, state=None):
    return _state(state)[_DATASETS_KEY][name]


def remove_dataset(name, state=None):
    s = _state(state)
    s[_DATASETS_KEY].pop(name, None)
    # Forget the upload so the same file can be added again later.
    s[_INGESTED_KEY] = {k: v for k, v in s[_INGESTED_KEY].items() if v != name}


def set_allow_negative(name, allow_negative, state=None):
    entry = get_dataset(name, state)
    if entry["allow_negative"] != bool(allow_negative):
        entry["allow_negative"] = bool(allow_negative)
        entry["report"] = validate_dataframe(entry["df"], allow_negative=allow_negative)


def numeric_columns(name, state=None):
    df = get_dataset(name, state)["df"]
    return [c for c in df.columns if is_numeric_column(df[c])]


def column_values(name, column, state=None):
    """
    Return (clean_values, validation_result) for one column.

    Missing, non-numeric and infinite values are always removed; negative
    values are removed unless the dataset allows them.
    """
    entry = get_dataset(name, state)
    result = validate_numeric_data(
        entry["df"][column],
        min_observations=1,
        allow_negative=entry["allow_negative"],
    )
    return np.asarray(result["valid_values"], dtype=float), result
