"""
Shared UI helpers, accessible theme constants, background styling, and input widgets.
"""

import base64
import os
import numpy as np
import pandas as pd
import streamlit as st

from des_toolkit.dashboard import data_store as ds


# Unified accessible high-contrast palette on dark (#0b1120 / #111c33) surfaces
PALETTE = {
    "primary": "#38bdf8",     # Sky 400 (high contrast on dark)
    "accent": "#fbbf24",      # Amber 400
    "success": "#34d399",     # Emerald 400
    "danger": "#fb7185",      # Rose 400
    "purple": "#a78bfa",      # Violet 400
    "series": ["#38bdf8", "#fbbf24", "#34d399", "#a78bfa", "#fb7185"],
    "plot_bg": "rgba(17, 28, 51, 0.72)",
    "grid": "rgba(148, 163, 184, 0.16)",
    "text": "#f1f5f9",
}

_ASSETS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "assets")
)


@st.cache_data(show_spinner=False)
def _load_bg_base64(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def apply_des_background() -> None:
    """Apply the custom DES network background image with an accessible high-contrast overlay."""
    bg_path = os.path.join(_ASSETS_DIR, "bg_des.jpg")
    bg_rule = ""
    if os.path.exists(bg_path):
        b64 = _load_bg_base64(bg_path)
        bg_rule = f"""
        [data-testid="stAppViewContainer"] {{
            background-image:
                linear-gradient(180deg, rgba(11, 17, 32, 0.84) 0%, rgba(11, 17, 32, 0.92) 100%),
                url("data:image/jpeg;base64,{b64}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        """
    st.html(
        f"""
        <style>
        {bg_rule}
        [data-testid="stHeader"] {{
            background: rgba(11, 17, 32, 0.72);
            backdrop-filter: blur(8px);
        }}
        [data-testid="stSidebar"] {{
            background: rgba(8, 14, 28, 0.94);
            backdrop-filter: blur(12px);
        }}
        button:focus-visible, input:focus-visible, textarea:focus-visible, select:focus-visible {{
            outline: 2px solid #38bdf8 !important;
            outline-offset: 2px !important;
        }}
        </style>
        """
    )


def style_plotly_fig(fig, title: str, xaxis_title: str, yaxis_title: str, height: int = 400):
    """Apply consistent accessible dark styling across every Plotly chart."""
    fig.update_layout(
        title=dict(text=title, font=dict(color=PALETTE["text"], size=16)),
        xaxis=dict(title=xaxis_title, gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"]),
        yaxis=dict(title=yaxis_title, gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"]),
        font=dict(color=PALETTE["text"], size=13),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=PALETTE["plot_bg"],
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        height=height,
        margin=dict(l=48, r=24, t=64, b=48),
    )
    return fig


def parse_data_input(text: str) -> np.ndarray:
    """Parse comma, semicolon, space, or newline separated numbers."""
    text = text.replace(",", " ").replace(";", " ")
    nums = []
    for tok in text.split():
        try:
            nums.append(float(tok))
        except ValueError:
            pass
    return np.array(nums, dtype=float)


def csv_to_array(uploaded_file, col: str) -> np.ndarray:
    """Extract a numeric column from an uploaded CSV file."""
    df = pd.read_csv(uploaded_file)
    if col not in df.columns:
        st.error(f"Column '{col}' not found. Available: {list(df.columns)}", icon=":material/error:")
        return np.array([], dtype=float)
    return pd.to_numeric(df[col], errors="coerce").dropna().values.astype(float)


_WORKSPACE = "Uploaded data"
_PASTE = "Paste numbers"
_UPLOAD = "Upload CSV"


def _upload_to_workspace(key_prefix: str, label: str):
    """File uploader that adds the file to the shared workspace. Returns the dataset name or None."""
    f = st.file_uploader(
        f"Upload CSV for {label}",
        type=["csv"],
        key=f"{key_prefix}_csv",
        help="The file is validated and saved, so other pages can use it without uploading again.",
    )
    if f is None:
        return None
    try:
        name, added = ds.ingest_upload(f)
    except ValueError as e:
        st.error(str(e), icon=":material/error:")
        return None
    if added:
        st.toast(f"Saved '{name}' to your data. Other pages can use it now.", icon=":material/check_circle:")
    return name


def _column_picker(key_prefix: str, dataset: str) -> np.ndarray:
    """Pick a numeric column from a stored dataset and return its cleaned values."""
    cols = ds.numeric_columns(dataset)
    if not cols:
        st.warning(f"'{dataset}' has no numeric columns.", icon=":material/warning:")
        return np.array([], dtype=float)
    col = st.selectbox("Column", cols, key=f"{key_prefix}_col_{dataset}")
    values, result = ds.column_values(dataset, col)
    dropped = result["total_rows"] - len(values)
    if dropped:
        details = ", ".join(
            f"{n} {k.replace('_', '-')}" for k, n in result["counts"].items()
            if n and (k != "negative" or not ds.get_dataset(dataset)["allow_negative"])
        )
        st.warning(
            f"Using {len(values)} of {result['total_rows']} rows. Removed {dropped} invalid value(s): {details}. "
            "See the **Data** page for details.",
            icon=":material/warning:",
        )
    else:
        st.caption(f"{len(values)} valid values · passed validation")
    return values


def load_series_widget(key_prefix: str, label: str, default_text: str) -> np.ndarray:
    """
    Reusable input widget. Offers, in order: data already uploaded on the Data page
    (or any other page), pasted numbers, or a new CSV upload, which is saved for reuse.
    """
    datasets = ds.list_datasets()
    options = ([_WORKSPACE] if datasets else []) + [_PASTE, _UPLOAD]
    mode_key = f"{key_prefix}_mode"
    if st.session_state.get(mode_key) not in options:
        st.session_state.pop(mode_key, None)
    mode = st.segmented_control(
        f"{label} source",
        options=options,
        default=options[0],
        key=mode_key,
        label_visibility="collapsed",
    ) or options[0]

    if mode == _WORKSPACE:
        dataset = st.selectbox("Dataset", datasets, key=f"{key_prefix}_dataset")
        return _column_picker(key_prefix, dataset)

    if mode == _UPLOAD:
        dataset = _upload_to_workspace(key_prefix, label)
        if dataset is None:
            return np.array([], dtype=float)
        return _column_picker(key_prefix, dataset)

    raw = st.text_area(
        label,
        default_text,
        key=f"{key_prefix}_text",
        height=110,
        help="Enter numbers separated by commas, spaces, or new lines.",
    )
    return parse_data_input(raw) if raw.strip() else np.array([], dtype=float)


def load_table_widget(key_prefix: str, sample_df: pd.DataFrame, label: str = "table") -> pd.DataFrame:
    """Pick a whole table: an uploaded dataset, a new CSV upload, or the sample table."""
    datasets = ds.list_datasets()
    options = ([_WORKSPACE] if datasets else []) + [_UPLOAD, "Sample table"]
    mode_key = f"{key_prefix}_mode"
    if st.session_state.get(mode_key) not in options:
        st.session_state.pop(mode_key, None)
    mode = st.segmented_control(
        f"{label} source", options=options, default=options[0], key=mode_key, label_visibility="collapsed",
    ) or options[0]

    dataset = None
    if mode == _WORKSPACE:
        dataset = st.selectbox("Dataset", datasets, key=f"{key_prefix}_dataset")
    elif mode == _UPLOAD:
        dataset = _upload_to_workspace(key_prefix, label)
    if dataset is None:
        return sample_df
    cols = ds.numeric_columns(dataset)
    df = ds.get_dataset(dataset)["df"]
    return df[cols].apply(pd.to_numeric, errors="coerce")


def workspace_sidebar_status() -> None:
    """Show which datasets are loaded, in the sidebar."""
    datasets = ds.list_datasets()
    if not datasets:
        st.caption(":material/upload_file: No data uploaded yet. Start on the **Data** page.")
        return
    issues = sum(int((ds.get_dataset(n)["report"]["Status"] == "Issues").any()) for n in datasets)
    st.caption(f":material/check_circle: {len(datasets)} dataset(s) loaded" + (f" · {issues} with issues" if issues else ""))
    for n in datasets:
        st.caption(f"• {n}")


def generate_sample_data(kind: str, n: int) -> np.ndarray:
    """Generate deterministic sample data for testing the distribution fitter."""
    rng = np.random.default_rng(42)
    if "Exponential" in kind:
        return rng.exponential(scale=2.0, size=n)
    if "Weibull" in kind:
        return 10.0 * rng.weibull(2.0, size=n)
    if "Lognormal" in kind:
        return rng.lognormal(mean=2.0, sigma=0.5, size=n)
    return rng.triangular(5.0, 10.0, 20.0, size=n)
