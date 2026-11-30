"""
Hypothesis Testing
===================
- Paired t-test: compare two simulation scenarios
- Replications calculator: how many runs are needed?

Reference: Choi & Kang, Ch. 8.
"""

import numpy as np
import pandas as pd
from scipy import stats
from dataclasses import dataclass
from typing import Optional


@dataclass
class PairedTResult:
    scenario_a: str
    scenario_b: str
    mean_diff: float
    ci_lower: float
    ci_upper: float
    t_statistic: float
    p_value: float
    df: int
    confidence: float
    significant: bool

    def summary(self) -> str:
        verdict = "SIGNIFICANT DIFFERENCE" if self.significant else "No significant difference"
        return (
            f"\nPaired t-Test: '{self.scenario_a}' vs '{self.scenario_b}'\n"
            f"  Mean difference : {self.mean_diff:.4f}\n"
            f"  {self.confidence*100:.0f}% CI         : [{self.ci_lower:.4f}, {self.ci_upper:.4f}]\n"
            f"  t-statistic     : {self.t_statistic:.4f}\n"
            f"  p-value         : {self.p_value:.4f}\n"
            f"  Degrees of free : {self.df}\n"
            f"  Verdict         : {verdict} (α=0.05)\n"
        )


class PairedTTest:
    """
    Paired t-test to compare two simulation scenarios over matched replications.

    Parameters
    ----------
    obs_a, obs_b : array-like
        KPI values from each replication for scenario A and B.
        Must have equal length (same number of replications, same seed).
    confidence : float
        Confidence level (default 0.95).
    label_a, label_b : str
        Human-readable names for each scenario.

    Usage
    -----
    >>> test = PairedTTest(obs_a=kpi_baseline, obs_b=kpi_new, label_a="Baseline", label_b="FastTrack")
    >>> result = test.run()
    >>> print(result.summary())
    """

    def __init__(self, obs_a, obs_b, confidence: float = 0.95,
                 label_a: str = "Scenario A", label_b: str = "Scenario B"):
        self.a = np.asarray(obs_a, dtype=float)
        self.b = np.asarray(obs_b, dtype=float)
        if len(self.a) != len(self.b):
            raise ValueError(
                f"obs_a and obs_b must have equal length. Got {len(self.a)} vs {len(self.b)}."
            )
        self.confidence = confidence
        self.label_a = label_a
        self.label_b = label_b

    def run(self) -> PairedTResult:
        diff = self.b - self.a
        n = len(diff)
        mean_diff = diff.mean()
        se = stats.sem(diff)
        df = n - 1
        t_stat, p_val = stats.ttest_rel(self.b, self.a)
        t_crit = stats.t.ppf((1 + self.confidence) / 2, df=df)
        half = t_crit * se

        return PairedTResult(
            scenario_a=self.label_a,
            scenario_b=self.label_b,
            mean_diff=float(mean_diff),
            ci_lower=float(mean_diff - half),
            ci_upper=float(mean_diff + half),
            t_statistic=float(t_stat),
            p_value=float(p_val),
            df=int(df),
            confidence=self.confidence,
            significant=bool(p_val < (1 - self.confidence)),
        )

    def differences_df(self) -> pd.DataFrame:
        diff = self.b - self.a
        return pd.DataFrame({
            "replication": np.arange(1, len(diff) + 1),
            self.label_a: self.a,
            self.label_b: self.b,
            "difference (B-A)": diff,
        })


class ReplicationsCalculator:
    """
    Determine how many simulation replications are needed to achieve a
    target half-width (absolute or relative) for a CI.

    Uses the sequential procedure: run a pilot, then estimate n.

    Parameters
    ----------
    pilot_data : array-like
        KPI values from a pilot run (at least 5 replications).
    target_half_width : float
        Desired half-width of the final confidence interval.
    confidence : float
        Confidence level (default 0.95).
    relative : bool
        If True, target_half_width is a fraction of the mean (e.g., 0.05 = 5%).

    Usage
    -----
    >>> calc = ReplicationsCalculator(pilot_data=pilot, target_half_width=0.5)
    >>> n_needed = calc.compute()
    >>> print(calc.report())
    """

    def __init__(self, pilot_data, target_half_width: float,
                 confidence: float = 0.95, relative: bool = False):
        self.pilot = np.asarray(pilot_data, dtype=float)
        self.n0 = len(self.pilot)
        if self.n0 < 5:
            raise ValueError("Need at least 5 pilot replications.")
        self.target_hw = target_half_width
        self.confidence = confidence
        self.relative = relative

    def compute(self) -> int:
        """Return the estimated number of replications needed."""
        s = np.std(self.pilot, ddof=1)
        mean = np.mean(self.pilot)
        alpha = 1 - self.confidence
        df = self.n0 - 1
        t_crit = stats.t.ppf(1 - alpha / 2, df=df)

        hw = self.target_hw
        if self.relative:
            hw = self.target_hw * abs(mean) if mean != 0 else self.target_hw

        n_needed = int(np.ceil((t_crit * s / hw) ** 2))
        return max(n_needed, self.n0)

    def report(self) -> str:
        n = self.compute()
        s = np.std(self.pilot, ddof=1)
        mean = np.mean(self.pilot)
        already_enough = n <= self.n0
        lines = [
            f"\nReplications Calculator",
            f"  Pilot runs      : {self.n0}",
            f"  Pilot mean      : {mean:.4f}",
            f"  Pilot std dev   : {s:.4f}",
            f"  Target half-width: {self.target_hw} {'(relative)' if self.relative else '(absolute)'}",
            f"  Confidence      : {self.confidence*100:.0f}%",
            f"  Replications needed: {n}",
        ]
        if already_enough:
            lines.append(f"  ✓ Your pilot of {self.n0} is already sufficient!")
        else:
            lines.append(f"  → Run {n - self.n0} more replications.")
        return "\n".join(lines)


class MultiScenarioComparison:
    """
    Compare Baseline + 2 or more what-if scenarios simultaneously.
    Computes 95% CIs for each scenario and paired t-tests vs. Baseline
    with Bonferroni correction for multiple comparisons.

    Usage
    -----
    >>> cmp = MultiScenarioComparison({
    ...     "Baseline": base_reps,
    ...     "FastTrack": ft_reps,
    ...     "ExtraNurse": nurse_reps,
    ... })
    >>> df = cmp.summary_table()
    """

    def __init__(self, scenarios: dict, baseline_name: Optional[str] = None, confidence: float = 0.95):
        if len(scenarios) < 2:
            raise ValueError("Need at least 2 scenarios to compare.")
        self.scenarios = {k: np.asarray(v, dtype=float) for k, v in scenarios.items()}
        self.baseline_name = baseline_name or next(iter(self.scenarios))
        if self.baseline_name not in self.scenarios:
            raise ValueError(f"Baseline '{self.baseline_name}' not found in scenarios.")
        self.confidence = confidence

        lengths = {len(v) for v in self.scenarios.values()}
        if len(lengths) != 1 or next(iter(lengths)) < 2:
            raise ValueError("All scenarios must have the same number of replications (>= 2).")

    def summary_table(self) -> pd.DataFrame:
        """Return a comparison DataFrame with CIs and Bonferroni-adjusted paired t-tests vs. Baseline."""
        base = self.scenarios[self.baseline_name]
        n = len(base)
        k_comparisons = len(self.scenarios) - 1
        alpha_adj = (1.0 - self.confidence) / max(1, k_comparisons)
        t_crit = float(stats.t.ppf((1.0 + self.confidence) / 2.0, df=n - 1))

        rows = []
        for name, vals in self.scenarios.items():
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1))
            hw = t_crit * float(stats.sem(vals))
            if name == self.baseline_name:
                diff, p_val, sig = 0.0, 1.0, False
            else:
                res = PairedTTest(base, vals, confidence=self.confidence, label_a=self.baseline_name, label_b=name).run()
                diff = res.mean_diff
                p_val = res.p_value
                sig = bool(p_val < alpha_adj)

            rows.append({
                "Scenario": name,
                "Replications": n,
                "Mean": round(mean, 4),
                "Std Dev": round(std, 4),
                "CI Lower": round(mean - hw, 4),
                "CI Upper": round(mean + hw, 4),
                "Half-Width": round(hw, 4),
                "Diff vs Baseline": round(diff, 4),
                "p-value": round(p_val, 4),
                "Significant (Bonferroni)": sig,
            })
        return pd.DataFrame(rows)
