"""
Confidence Intervals via Batch Means
======================================
Implements the batch-means method for steady-state output analysis.
Produces confidence intervals for simulation KPIs.

Reference: Choi & Kang, Ch. 8.
"""

import numpy as np
import pandas as pd
from scipy import stats
from dataclasses import dataclass
from typing import Optional


@dataclass
class CIResult:
    mean: float
    ci_lower: float
    ci_upper: float
    half_width: float
    std_err: float
    n_batches: int
    batch_size: int
    confidence: float

    def summary(self) -> str:
        return (
            f"\nConfidence Interval ({self.confidence*100:.0f}%)\n"
            f"  Mean        : {self.mean:.4f}\n"
            f"  CI          : [{self.ci_lower:.4f}, {self.ci_upper:.4f}]\n"
            f"  Half-width  : ±{self.half_width:.4f}\n"
            f"  Std Error   : {self.std_err:.4f}\n"
            f"  Batches     : {self.n_batches}  (size {self.batch_size} each)\n"
        )


class BatchMeansCI:
    """
    Builds a confidence interval for the mean of a steady-state output series
    using the batch-means method.

    Parameters
    ----------
    data : array-like
        Steady-state observations (warm-up already removed).
    n_batches : int
        Number of batches. Rule of thumb: 20–30.
    confidence : float
        Confidence level, e.g. 0.95.

    Usage
    -----
    >>> bm = BatchMeansCI(data=steady_data, n_batches=25)
    >>> result = bm.compute()
    >>> print(result.summary())
    """

    def __init__(self, data, n_batches: int = 25, confidence: float = 0.95):
        self.data = np.asarray(data, dtype=float)
        self.n_batches = n_batches
        self.confidence = confidence

        if len(self.data) < n_batches * 2:
            raise ValueError(
                f"Need at least {n_batches * 2} observations for {n_batches} batches. "
                f"Got {len(self.data)}."
            )

    def compute(self) -> CIResult:
        """Compute the batch-means CI."""
        n = len(self.data)
        batch_size = n // self.n_batches
        # Trim to exact multiple
        trimmed = self.data[: batch_size * self.n_batches]
        batches = trimmed.reshape(self.n_batches, batch_size)
        batch_means = batches.mean(axis=1)

        grand_mean = batch_means.mean()
        se = stats.sem(batch_means)
        df = self.n_batches - 1
        t_crit = stats.t.ppf((1 + self.confidence) / 2, df=df)
        half = t_crit * se

        return CIResult(
            mean=float(grand_mean),
            ci_lower=float(grand_mean - half),
            ci_upper=float(grand_mean + half),
            half_width=float(half),
            std_err=float(se),
            n_batches=self.n_batches,
            batch_size=batch_size,
            confidence=self.confidence,
        )

    def batch_means_series(self) -> pd.DataFrame:
        """Return the individual batch means as a DataFrame."""
        n = len(self.data)
        batch_size = n // self.n_batches
        trimmed = self.data[: batch_size * self.n_batches]
        batches = trimmed.reshape(self.n_batches, batch_size)
        return pd.DataFrame({
            "batch": np.arange(1, self.n_batches + 1),
            "batch_mean": batches.mean(axis=1),
        })


class ReplicationCI:
    """
    Computes a t-based confidence interval from independent simulation replications
    (e.g., 30 replications of a terminating or steady-state simulation).

    Usage
    -----
    >>> ci = ReplicationCI(rep_kpis, confidence=0.95).compute()
    >>> print(ci.summary())
    """

    def __init__(self, replication_values, confidence: float = 0.95):
        self.data = np.asarray(replication_values, dtype=float)
        self.confidence = confidence
        if len(self.data) < 2:
            raise ValueError(f"Need at least 2 replications to compute CI. Got {len(self.data)}.")

    def compute(self) -> CIResult:
        n = len(self.data)
        mean = float(np.mean(self.data))
        se = float(stats.sem(self.data))
        df = n - 1
        t_crit = float(stats.t.ppf((1 + self.confidence) / 2, df=df))
        half = t_crit * se

        return CIResult(
            mean=mean,
            ci_lower=float(mean - half),
            ci_upper=float(mean + half),
            half_width=float(half),
            std_err=se,
            n_batches=n,
            batch_size=1,
            confidence=self.confidence,
        )
