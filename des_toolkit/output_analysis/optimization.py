"""
Response Surface & Regression-Based Optimization
==================================================
Fits a quadratic response surface to scenario experiment results
and finds the parameter setting that optimises a KPI.

Useful for all groups doing what-if experiments (Ch. 8).
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from dataclasses import dataclass
from typing import Optional


@dataclass
class RSMResult:
    coefficients: dict
    r_squared: float
    optimal_inputs: dict
    optimal_response: float
    minimized: bool  # True = minimized, False = maximized

    def summary(self) -> str:
        direction = "minimized" if self.minimized else "maximized"
        lines = [
            f"\nResponse Surface Optimization",
            f"  R²              : {self.r_squared:.4f}",
            f"  Optimal inputs  : {self.optimal_inputs}",
            f"  Optimal KPI     : {self.optimal_response:.4f} ({direction})",
        ]
        return "\n".join(lines)


class ResponseSurface:
    """
    Fits a quadratic response surface model and finds the optimal
    input parameter(s) for a given KPI.

    Parameters
    ----------
    factor_values : array-like or dict of arrays
        One array per factor. If dict, keys are factor names.
    responses : array-like
        KPI value at each design point.
    minimize_response : bool
        True to minimize the KPI (e.g., waiting time).
        False to maximize (e.g., throughput).

    Usage
    -----
    >>> # 1 factor: number of servers (5, 7, 10, 12, 15)
    >>> rs = ResponseSurface(factor_values=[5,7,10,12,15], responses=[45,32,18,15,14])
    >>> result = rs.fit_and_optimize()
    >>> print(result.summary())
    """

    def __init__(self, factor_values, responses, minimize_response: bool = True):
        # Support dict input for multi-factor
        if isinstance(factor_values, dict):
            self.factor_names = list(factor_values.keys())
            X_raw = np.column_stack([np.asarray(v, dtype=float) for v in factor_values.values()])
        else:
            arr = np.asarray(factor_values, dtype=float)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            X_raw = arr
            self.factor_names = [f"x{i+1}" for i in range(X_raw.shape[1])]

        self.X = X_raw
        self.y = np.asarray(responses, dtype=float)
        self.minimize = minimize_response
        self.n_factors = X_raw.shape[1]

        if len(self.y) != len(self.X):
            raise ValueError("factor_values and responses must have the same number of rows.")

    def _build_design_matrix(self, X: np.ndarray) -> np.ndarray:
        """Build [1, x1, x2, ..., x1^2, x2^2, x1*x2, ...] design matrix."""
        n, k = X.shape
        cols = [np.ones(n)]
        # Linear terms
        for i in range(k):
            cols.append(X[:, i])
        # Quadratic and interaction terms
        for i in range(k):
            cols.append(X[:, i] ** 2)
        for i in range(k):
            for j in range(i + 1, k):
                cols.append(X[:, i] * X[:, j])
        return np.column_stack(cols)

    def fit_and_optimize(self, bounds: Optional[list] = None) -> RSMResult:
        """Fit quadratic surface and find optimal point within bounds."""
        D = self._build_design_matrix(self.X)
        # Least-squares fit
        coeffs, _, _, _ = np.linalg.lstsq(D, self.y, rcond=None)

        # R² calculation
        y_pred = D @ coeffs
        ss_res = np.sum((self.y - y_pred) ** 2)
        ss_tot = np.sum((self.y - self.y.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

        def model(x):
            x = np.asarray(x, dtype=float).reshape(1, -1)
            d = self._build_design_matrix(x)
            val = float((d @ coeffs).ravel()[0])
            return val if self.minimize else -val

        # Set search bounds
        if bounds is None:
            bounds = [(self.X[:, i].min(), self.X[:, i].max()) for i in range(self.n_factors)]

        x0 = self.X.mean(axis=0)
        res = minimize(model, x0, method="L-BFGS-B", bounds=bounds)

        opt_x = res.x
        opt_y = float(D[0] @ coeffs)  # placeholder; recalculate
        opt_D = self._build_design_matrix(opt_x.reshape(1, -1))
        opt_y = float((opt_D @ coeffs).ravel()[0])

        return RSMResult(
            coefficients={"intercept": float(coeffs[0]),
                          **{self.factor_names[i]: float(coeffs[i + 1]) for i in range(self.n_factors)}},
            r_squared=float(r2),
            optimal_inputs={self.factor_names[i]: round(float(opt_x[i]), 4) for i in range(self.n_factors)},
            optimal_response=round(opt_y, 4),
            minimized=self.minimize,
        )

    def prediction_df(self, n_points: int = 100) -> pd.DataFrame:
        """Return predicted surface over a grid (1-factor only)."""
        if self.n_factors != 1:
            raise NotImplementedError("prediction_df only supports single-factor models.")
        x_grid = np.linspace(self.X[:, 0].min(), self.X[:, 0].max(), n_points).reshape(-1, 1)
        D = self._build_design_matrix(x_grid)
        coeffs, _, _, _ = np.linalg.lstsq(self._build_design_matrix(self.X), self.y, rcond=None)
        y_pred = D @ coeffs
        return pd.DataFrame({self.factor_names[0]: x_grid[:, 0], "predicted_response": y_pred})
