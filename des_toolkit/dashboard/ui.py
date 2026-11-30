"""
Shared UI helpers, background styling, and input widgets for the DES Toolkit dashboard.
"""

import base64
import os
import numpy as np
import pandas as pd
import streamlit as st


_ASSETS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "assets")
)


@st.cache_data(show_spinner=False)
def _load_bg_base64(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def apply_des_background() -> None:
    """Apply the custom DES network background image with a dark readable overlay."""
    bg_path = os.path.join(_ASSETS_DIR, "bg_des.jpg")
    if not os.path.exists(bg_path):
        return
    b64 = _load_bg_base64(bg_path)
    st.html(
        f"""
        <style>
        [data-testid="stAppViewContainer"] {{
            background-image:
                linear-gradient(180deg, rgba(11, 17, 32, 0.80) 0%, rgba(11, 17, 32, 0.88) 100%),
                url("data:image/jpeg;base64,{b64}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        [data-testid="stHeader"] {{
            background: rgba(11, 17, 32, 0.55);
            backdrop-filter: blur(8px);
        }}
        [data-testid="stSidebar"] {{
            background: rgba(8, 14, 28, 0.90);
            backdrop-filter: blur(12px);
        }}
        </style>
        """
    )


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


def load_series_widget(key_prefix: str, label: str, default_text: str) -> np.ndarray:
    """Reusable input widget allowing pasted numbers or CSV column upload."""
    mode = st.segmented_control(
        f"{label} source",
        options=["Paste numbers", "Upload CSV"],
        default="Paste numbers",
        key=f"{key_prefix}_mode",
        label_visibility="collapsed",
    )
    if mode == "Upload CSV":
        f = st.file_uploader(
            f"Upload CSV for {label}",
            type=["csv"],
            key=f"{key_prefix}_csv",
        )
        if f is not None:
            df_prev = pd.read_csv(f)
            f.seek(0)
            col = st.selectbox("Select numeric column", df_prev.columns, key=f"{key_prefix}_col")
            return csv_to_array(f, col)
        return np.array([], dtype=float)

    raw = st.text_area(label, default_text, key=f"{key_prefix}_text", height=110)
    return parse_data_input(raw) if raw.strip() else np.array([], dtype=float)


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
