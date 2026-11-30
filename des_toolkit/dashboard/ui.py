"""
Shared UI helpers, accessible theme constants, background styling, and input widgets.
"""

import base64
import os
import numpy as np
import pandas as pd
import streamlit as st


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
            help="Upload a .csv file containing at least one numeric column.",
        )
        if f is not None:
            df_prev = pd.read_csv(f)
            f.seek(0)
            col = st.selectbox("Select numeric column", df_prev.columns, key=f"{key_prefix}_col")
            return csv_to_array(f, col)
        return np.array([], dtype=float)

    raw = st.text_area(
        label,
        default_text,
        key=f"{key_prefix}_text",
        height=110,
        help="Enter numbers separated by commas, spaces, or new lines.",
    )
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
