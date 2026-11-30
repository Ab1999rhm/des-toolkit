"""
Warm-up Detection (Welch's Method)
=====================================
Identifies the transient (warm-up) period in simulation output
so it can be excluded before steady-state analysis.

Method: Welch's moving-average procedure (textbook Ch. 8).
"""

import numpy as np
import pandas as pd
from typing import Optional


class WarmupDetector:
    """
    Detects the warm-up period using Welch's moving-average method.

    Parameters
    ----------
    observations : array-like
        Time-series of a single performance metric (e.g., queue length each minute).
    window : int, optional
        Width of the moving-average window. If None, auto-set to n // 10.

    Usage
    -----
    >>> wd = WarmupDetector(observations=queue_lengths)
    >>> warmup_index = wd.detect()
    >>> steady_data = wd.steady_state_data()
    >>> wd.print_report()
    """

    def __init__(self, observations, window: Optional[int] = None):
        self.obs = np.asarray(observations, dtype=float)
        self.n = len(self.obs)
        if self.n < 10:
            raise ValueError("Need at least 10 observations for warm-up detection.")
        self.window = window or max(3, self.n // 10)
        self._warmup_index: Optional[int] = None

    def _moving_average(self) -> np.ndarray:
        """Compute centered moving average with given window."""
        half = self.window // 2
        padded = np.pad(self.obs, (half, half), mode="edge")
        return np.convolve(padded, np.ones(self.window) / self.window, mode="valid")[: self.n]

    def detect(self) -> int:
        """
        Returns the index after which the series is considered in steady state.
        Uses the point where the moving average stabilizes within tolerance
        of its terminal mean.
        """
        ma = self._moving_average()
        tail = ma[self.n // 2 :]
        terminal_mean = float(np.mean(tail))
        terminal_std = float(np.std(tail, ddof=1)) if len(tail) > 1 else 0.0
        tolerance = max(0.05 * abs(terminal_mean), 2.0 * terminal_std, 1e-6)

        scan_limit = int(self.n * 0.75)
        warmup = 0
        for i in range(scan_limit):
            if abs(ma[i] - terminal_mean) > tolerance:
                warmup = i + 1

        self._warmup_index = min(warmup, self.n - 2)
        return self._warmup_index

    def steady_state_data(self) -> np.ndarray:
        """Return the data after the warm-up period."""
        if self._warmup_index is None:
            self.detect()
        return self.obs[self._warmup_index :]

    def warmup_fraction(self) -> float:
        """Fraction of observations discarded as warm-up."""
        if self._warmup_index is None:
            self.detect()
        return self._warmup_index / self.n

    def summary_df(self) -> pd.DataFrame:
        """Return a DataFrame of the time series with warm-up flag."""
        if self._warmup_index is None:
            self.detect()
        ma = self._moving_average()
        return pd.DataFrame({
            "index": np.arange(self.n),
            "observation": self.obs,
            "moving_avg": ma,
            "is_warmup": np.arange(self.n) < self._warmup_index,
        })

    def print_report(self):
        if self._warmup_index is None:
            self.detect()
        print(f"\nWarm-up Detection Report (Welch's Method)")
        print(f"  Total observations : {self.n}")
        print(f"  Window width       : {self.window}")
        print(f"  Warm-up ends at    : index {self._warmup_index} ({self.warmup_fraction()*100:.1f}% discarded)")
        print(f"  Steady-state obs   : {self.n - self._warmup_index}")
        ss = self.steady_state_data()
        print(f"  Steady-state mean  : {np.mean(ss):.4f}")
        print(f"  Steady-state std   : {np.std(ss, ddof=1):.4f}")
