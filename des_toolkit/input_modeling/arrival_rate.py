"""
Time-Varying Arrival Rate Estimator
=====================================
Estimates the arrival rate λ(t) from a list of arrival timestamps.
Supports piecewise-constant and kernel-smoothed estimators.
Used by groups that have time-of-day dependent arrivals
(e.g., G1 ED rush hours, G4 airport flight schedules).
"""

import numpy as np
import pandas as pd
from typing import Optional


class TimeVaryingArrivalRate:
    """
    Estimates λ(t) from raw arrival timestamps.

    Parameters
    ----------
    arrivals : array-like
        Arrival times in any consistent unit (seconds, minutes, hours).
    horizon : float
        Total simulation horizon in the same unit.
    n_intervals : int
        Number of equal-width intervals to divide the horizon into.

    Usage
    -----
    >>> arr = TimeVaryingArrivalRate(arrivals=timestamps, horizon=24, n_intervals=24)
    >>> df = arr.piecewise_rates()
    >>> arr.plot_rates()
    """

    def __init__(self, arrivals, horizon: float, n_intervals: int = 24):
        self.arrivals = np.asarray(arrivals, dtype=float)
        self.horizon = float(horizon)
        self.n_intervals = int(n_intervals)
        self.interval_width = self.horizon / self.n_intervals
        self._rates: Optional[pd.DataFrame] = None

    def piecewise_rates(self) -> pd.DataFrame:
        """
        Returns a DataFrame with one row per interval:
        - interval_start, interval_end, count, rate (arrivals per unit time)
        """
        edges = np.linspace(0, self.horizon, self.n_intervals + 1)
        counts, _ = np.histogram(self.arrivals, bins=edges)
        rates = counts / self.interval_width
        self._rates = pd.DataFrame({
            "interval_start": edges[:-1],
            "interval_end": edges[1:],
            "count": counts,
            "rate": rates,
        })
        return self._rates

    def smoothed_rates(self, bandwidth: Optional[float] = None) -> pd.DataFrame:
        """
        Kernel-smoothed (Gaussian KDE) arrival rate estimate.
        Returns a fine-grained DataFrame with columns: t, rate.
        """
        from scipy.stats import gaussian_kde
        if bandwidth is None:
            bandwidth = self.interval_width
        kde = gaussian_kde(self.arrivals, bw_method=bandwidth / self.arrivals.std(ddof=1))
        t = np.linspace(0, self.horizon, 500)
        density = kde(t)
        rate = density * len(self.arrivals)  # scale to arrivals/unit time
        return pd.DataFrame({"t": t, "rate": rate})

    def peak_hours(self, top_n: int = 3) -> pd.DataFrame:
        """Return the top-N intervals by arrival rate."""
        if self._rates is None:
            self.piecewise_rates()
        return self._rates.nlargest(top_n, "rate").reset_index(drop=True)

    def generate_arrivals(self, seed: Optional[int] = None) -> np.ndarray:
        """
        Generate synthetic arrival timestamps over [0, horizon] using a
        Non-Homogeneous Poisson Process (NHPP) via Lewis-Shedler thinning
        against the estimated piecewise arrival rates.
        """
        if self._rates is None:
            self.piecewise_rates()
        rng = np.random.default_rng(seed)
        lambda_max = float(self._rates["rate"].max())
        if lambda_max <= 0:
            return np.array([], dtype=float)

        edges = np.linspace(0.0, self.horizon, self.n_intervals + 1)
        rates = self._rates["rate"].values

        generated = []
        t = 0.0
        while True:
            t += rng.exponential(1.0 / lambda_max)
            if t >= self.horizon:
                break
            idx = min(int(np.searchsorted(edges, t, side="right") - 1), self.n_intervals - 1)
            if rng.uniform() <= rates[idx] / lambda_max:
                generated.append(t)
        return np.array(generated, dtype=float)

    def to_dict(self) -> dict:
        """Return rates as a dict keyed by interval index (for JSON export)."""
        if self._rates is None:
            self.piecewise_rates()
        return self._rates.to_dict(orient="records")

    def summary(self) -> str:
        if self._rates is None:
            self.piecewise_rates()
        total = len(self.arrivals)
        mean_rate = total / self.horizon
        peak = self._rates["rate"].max()
        return (
            f"Time-Varying Arrival Rate Summary\n"
            f"  Total arrivals : {total}\n"
            f"  Horizon        : {self.horizon}\n"
            f"  Intervals      : {self.n_intervals}\n"
            f"  Mean rate      : {mean_rate:.4f} / unit time\n"
            f"  Peak rate      : {peak:.4f} / unit time\n"
        )
