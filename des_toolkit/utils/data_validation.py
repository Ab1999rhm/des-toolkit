
"""
Input data validation for the DES Analysis Toolkit.

Checks simulation datasets for missing, invalid,
non-finite, and negative observations.
"""

import numpy as np
import pandas as pd


def validate_numeric_data(
    values,
    min_observations=5,
    allow_negative=False,
):
    """Validate numeric simulation input data."""

    raw = pd.Series(values)
    total_rows = len(raw)

    missing_mask = raw.isna()
    numeric = pd.to_numeric(raw, errors="coerce")

    non_numeric_mask = numeric.isna() & ~missing_mask

    numbers = numeric.to_numpy(dtype=float, na_value=np.nan)

    non_finite_mask = numeric.notna() & ~np.isfinite(numbers)

    negative_mask = (
        numeric.notna()
        & np.isfinite(numbers)
        & (numbers < 0)
    )

    valid_mask = (
        numeric.notna()
        & np.isfinite(numbers)
    )

    if not allow_negative:
        valid_mask &= numbers >= 0

    valid_values = numbers[valid_mask.to_numpy()]

    counts = {
        "missing": int(missing_mask.sum()),
        "non_numeric": int(non_numeric_mask.sum()),
        "non_finite": int(non_finite_mask.sum()),
        "negative": int(negative_mask.sum()),
    }

    errors = []

    if counts["missing"]:
        errors.append(
            f"{counts['missing']} missing value(s) found."
        )

    if counts["non_numeric"]:
        errors.append(
            f"{counts['non_numeric']} non-numeric value(s) found."
        )

    if counts["non_finite"]:
        errors.append(
            f"{counts['non_finite']} infinite value(s) found."
        )

    if not allow_negative and counts["negative"]:
        errors.append(
            f"{counts['negative']} negative value(s) found."
        )

    if len(valid_values) < min_observations:
        errors.append(
            f"At least {min_observations} valid observations "
            f"are required. Found {len(valid_values)}."
        )

    return {
        "is_valid": len(errors) == 0,
        "total_rows": total_rows,
        "valid_count": len(valid_values),
        "invalid_count": total_rows - len(valid_values),
        "valid_values": valid_values,
        "counts": counts,
        "errors": errors,
    }
