"""
Validation Metrics: GEH Statistic & Correlation
=================================================
Used to compare simulation counts against real observed counts.
GEH is standard in traffic simulation (G5) but useful for all groups.

Reference: UK Highways Agency Design Manual for Roads and Bridges.
"""

import numpy as np
import pandas as pd
from scipy import stats
from dataclasses import dataclass


@dataclass
class GEHResult:
    geh_values: np.ndarray
    mean_geh: float
    pct_below_5: float          # target: >85% of counts < GEH 5
    pct_below_10: float
    pearson_r: float
    pearson_p: float
    rmse: float
    passed: bool

    def summary(self) -> str:
        status = "✓ PASS" if self.passed else "✗ FAIL"
        return (
            f"\nGEH & Correlation Validation Report\n"
            f"  Mean GEH          : {self.mean_geh:.3f}\n"
            f"  % GEH < 5         : {self.pct_below_5*100:.1f}%  (target >85%)  {status}\n"
            f"  % GEH < 10        : {self.pct_below_10*100:.1f}%\n"
            f"  Pearson r         : {self.pearson_r:.4f}  (p={self.pearson_p:.4f})\n"
            f"  RMSE              : {self.rmse:.4f}\n"
        )


class GEHValidator:
    """
    Computes GEH statistic and Pearson correlation between
    simulated and observed counts.

    GEH = sqrt( 2*(sim - obs)^2 / (sim + obs) )

    A GEH < 5 is considered a good match; >85% of counts should pass.

    Parameters
    ----------
    simulated : array-like
        Simulated count values (one per time interval or location).
    observed : array-like
        Corresponding real observed counts.

    Usage
    -----
    >>> val = GEHValidator(simulated=sim_counts, observed=real_counts)
    >>> result = val.compute()
    >>> print(result.summary())
    """

    def __init__(self, simulated, observed):
        self.sim = np.asarray(simulated, dtype=float)
        self.obs = np.asarray(observed, dtype=float)
        if len(self.sim) != len(self.obs):
            raise ValueError("simulated and observed must have the same length.")

    def compute(self) -> GEHResult:
        sim, obs = self.sim, self.obs
        geh = np.sqrt(2 * (sim - obs) ** 2 / np.maximum(sim + obs, 1e-9))
        mean_geh = float(geh.mean())
        pct5 = float(np.mean(geh < 5))
        pct10 = float(np.mean(geh < 10))
        r, p = stats.pearsonr(sim, obs)
        rmse = float(np.sqrt(np.mean((sim - obs) ** 2)))
        passed = pct5 >= 0.85

        return GEHResult(
            geh_values=geh,
            mean_geh=mean_geh,
            pct_below_5=pct5,
            pct_below_10=pct10,
            pearson_r=float(r),
            pearson_p=float(p),
            rmse=rmse,
            passed=passed,
        )

    def detail_df(self) -> pd.DataFrame:
        """Return per-interval comparison as a DataFrame."""
        result = self.compute()
        return pd.DataFrame({
            "simulated": self.sim,
            "observed": self.obs,
            "difference": self.sim - self.obs,
            "geh": result.geh_values,
            "geh_pass": result.geh_values < 5,
        })


@dataclass
class KPIValidationResult:
    sim_mean: float
    benchmark: float
    ci_lower: float
    ci_upper: float
    abs_error: float
    rel_error_pct: float
    t_statistic: float
    p_value: float
    ci_contains_benchmark: bool
    within_tolerance: bool
    tolerance_pct: float

    def summary(self) -> str:
        status = "PASS" if self.within_tolerance else "FAIL"
        return (
            f"\nKPI Benchmark Validation ({status})\n"
            f"  Simulated mean   : {self.sim_mean:.4f}\n"
            f"  Real benchmark   : {self.benchmark:.4f}\n"
            f"  95% CI           : [{self.ci_lower:.4f}, {self.ci_upper:.4f}]\n"
            f"  Relative error   : {self.rel_error_pct:.2f}% (tolerance <= {self.tolerance_pct:.1f}%)\n"
            f"  One-sample t p   : {self.p_value:.4f}\n"
            f"  CI covers target : {self.ci_contains_benchmark}\n"
        )


class KPIValidator:
    """
    Validates simulated replication KPIs against a real-world benchmark value.
    Computes relative error %, tolerance check, 95% CI coverage, and one-sample t-test.
    """

    def __init__(self, simulated_replications, benchmark: float,
                 tolerance_pct: float = 10.0, confidence: float = 0.95):
        self.sim = np.asarray(simulated_replications, dtype=float)
        if len(self.sim) < 2:
            raise ValueError("Need at least 2 simulated replications.")
        self.benchmark = float(benchmark)
        self.tolerance_pct = float(tolerance_pct)
        self.confidence = float(confidence)

    def compute(self) -> KPIValidationResult:
        n = len(self.sim)
        mean = float(np.mean(self.sim))
        se = float(stats.sem(self.sim))
        t_crit = float(stats.t.ppf((1.0 + self.confidence) / 2.0, df=n - 1))
        half = t_crit * se
        ci_low, ci_high = mean - half, mean + half

        abs_err = abs(mean - self.benchmark)
        rel_err_pct = (abs_err / abs(self.benchmark) * 100.0) if self.benchmark != 0 else 0.0
        t_stat, p_val = stats.ttest_1samp(self.sim, popmean=self.benchmark)

        return KPIValidationResult(
            sim_mean=mean,
            benchmark=self.benchmark,
            ci_lower=float(ci_low),
            ci_upper=float(ci_high),
            abs_error=float(abs_err),
            rel_error_pct=float(rel_err_pct),
            t_statistic=float(t_stat),
            p_value=float(p_val),
            ci_contains_benchmark=bool(ci_low <= self.benchmark <= ci_high),
            within_tolerance=bool(rel_err_pct <= self.tolerance_pct),
            tolerance_pct=self.tolerance_pct,
        )
