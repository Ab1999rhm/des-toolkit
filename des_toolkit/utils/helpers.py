"""
Utility helpers shared across the toolkit.
"""

import numpy as np
import pandas as pd


def load_csv_column(filepath: str, column: str) -> np.ndarray:
    """Load a single numeric column from a CSV file."""
    df = pd.read_csv(filepath)
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not in CSV. Found: {list(df.columns)}")
    return df[column].dropna().values.astype(float)


def summary_stats(data) -> dict:
    """Return basic descriptive statistics for an array."""
    data = np.asarray(data, dtype=float)
    return {
        "n": len(data),
        "mean": float(np.mean(data)),
        "std": float(np.std(data, ddof=1)),
        "min": float(np.min(data)),
        "p25": float(np.percentile(data, 25)),
        "median": float(np.median(data)),
        "p75": float(np.percentile(data, 75)),
        "max": float(np.max(data)),
    }


def print_summary(data, label: str = "Data"):
    s = summary_stats(data)
    print(f"\n{label} Summary (n={s['n']})")
    print(f"  Mean   : {s['mean']:.4f}")
    print(f"  Std    : {s['std']:.4f}")
    print(f"  Min    : {s['min']:.4f}")
    print(f"  Median : {s['median']:.4f}")
    print(f"  Max    : {s['max']:.4f}")
