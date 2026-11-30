"""
Distribution Fitter
====================
Fits Exponential, Erlang, Weibull, Lognormal, and Triangular distributions
to empirical data and runs KS, Chi-Square, and Anderson-Darling goodness-of-fit tests.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
from dataclasses import dataclass, field
from typing import Optional
import warnings


SUPPORTED_DISTRIBUTIONS = ["exponential", "erlang", "weibull", "lognormal", "triangular"]


@dataclass
class FitResult:
    """Holds the result of fitting one distribution to data."""
    distribution: str
    params: dict
    ks_statistic: float
    ks_pvalue: float
    chi2_statistic: float
    chi2_pvalue: float
    ad_statistic: float
    ad_critical_values: list
    ad_significance_levels: list
    aic: float
    bic: float
    n_samples: int

    @property
    def ks_passed(self) -> bool:
        return self.ks_pvalue > 0.05

    @property
    def chi2_passed(self) -> bool:
        return self.chi2_pvalue > 0.05

    @property
    def ad_passed(self) -> bool:
        # Pass if statistic < critical value at 5% significance
        try:
            idx = list(self.ad_significance_levels).index(5.0)
            return self.ad_statistic < self.ad_critical_values[idx]
        except (ValueError, IndexError):
            return self.ad_statistic < self.ad_critical_values[-1]

    @property
    def all_tests_passed(self) -> bool:
        return self.ks_passed and self.chi2_passed and self.ad_passed

    def summary(self) -> str:
        lines = [
            f"\n{'='*50}",
            f"Distribution : {self.distribution.capitalize()}",
            f"Parameters   : {self.params}",
            f"N samples    : {self.n_samples}",
            f"AIC          : {self.aic:.4f}",
            f"BIC          : {self.bic:.4f}",
            f"--- Goodness-of-Fit Tests ---",
            f"KS  test     : stat={self.ks_statistic:.4f}, p={self.ks_pvalue:.4f}  {'✓ PASS' if self.ks_passed else '✗ FAIL'}",
            f"χ²  test     : stat={self.chi2_statistic:.4f}, p={self.chi2_pvalue:.4f}  {'✓ PASS' if self.chi2_passed else '✗ FAIL'}",
            f"AD  test     : stat={self.ad_statistic:.4f}  {'✓ PASS' if self.ad_passed else '✗ FAIL'}",
            f"Overall      : {'✓ ALL PASSED' if self.all_tests_passed else '✗ SOME FAILED'}",
        ]
        return "\n".join(lines)


class DistributionFitter:
    """
    Fits multiple distributions to data and reports goodness-of-fit tests.

    Usage
    -----
    >>> fitter = DistributionFitter(data)
    >>> results = fitter.fit_all()
    >>> best = fitter.best_fit()
    >>> fitter.print_report()
    """

    def __init__(self, data: np.ndarray | list, bins: int = None):
        arr = np.asarray(data, dtype=float)
        if arr.ndim != 1:
            raise ValueError("data must be a 1-D array.")
        nan_count = int(np.isnan(arr).sum())
        if nan_count > 0:
            warnings.warn(f"Dropped {nan_count} NaN value(s) from input data.")
            arr = arr[~np.isnan(arr)]
        if len(arr) < 5:
            raise ValueError(f"Need at least 5 valid observations to fit distributions. Got {len(arr)}.")
        if np.ptp(arr) == 0:
            raise ValueError(
                f"Input data has zero variance (all values equal {arr[0]}). "
                "Use a deterministic constant instead of fitting a probability distribution."
            )
        self.data = arr
        if np.any(self.data < 0):
            warnings.warn("Data contains negative values. Exponential/Erlang/Weibull/Lognormal expect non-negative data.")
        self._has_zeros = bool(np.any(self.data == 0))
        if self._has_zeros:
            warnings.warn(
                "Data contains exact 0.0 values; replacing zeros with 1e-9 for strictly positive distributions (Erlang, Weibull, Lognormal)."
            )
        self.n = len(self.data)
        self.bins = bins or max(10, int(np.sqrt(self.n)))
        self._results: dict[str, FitResult] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_all(self) -> dict[str, FitResult]:
        """Fit all supported distributions and return dict of FitResult."""
        for dist in SUPPORTED_DISTRIBUTIONS:
            try:
                result = self._fit_one(dist)
                self._results[dist] = result
            except Exception as e:
                warnings.warn(f"Could not fit {dist}: {e}")
        return self._results

    def fit(self, distribution: str) -> FitResult:
        """Fit a single named distribution."""
        distribution = distribution.lower()
        if distribution not in SUPPORTED_DISTRIBUTIONS:
            raise ValueError(f"Unsupported distribution '{distribution}'. Choose from {SUPPORTED_DISTRIBUTIONS}")
        result = self._fit_one(distribution)
        self._results[distribution] = result
        return result

    def best_fit(self, criterion: str = "aic") -> Optional[FitResult]:
        """Return the best-fitting distribution by AIC or BIC."""
        if not self._results:
            self.fit_all()
        criterion = criterion.lower()
        if criterion not in ("aic", "bic"):
            raise ValueError("criterion must be 'aic' or 'bic'")
        return min(self._results.values(), key=lambda r: getattr(r, criterion))

    def summary_table(self) -> pd.DataFrame:
        """Return a DataFrame summarising all fit results."""
        if not self._results:
            self.fit_all()
        rows = []
        for name, r in self._results.items():
            rows.append({
                "Distribution": name.capitalize(),
                "Parameters": str(r.params),
                "KS p-value": round(r.ks_pvalue, 4),
                "KS Pass": r.ks_passed,
                "Chi2 p-value": round(r.chi2_pvalue, 4),
                "Chi2 Pass": r.chi2_passed,
                "AD Pass": r.ad_passed,
                "AIC": round(r.aic, 2),
                "BIC": round(r.bic, 2),
                "All Pass": r.all_tests_passed,
            })
        return pd.DataFrame(rows)

    def get_frozen_distribution(self, name: str):
        """Return the frozen scipy.stats distribution for a given distribution name."""
        _, _, frozen, _ = self._estimate_params(name.lower())
        return frozen

    @staticmethod
    def to_python_code(fit_result: FitResult, size: int = 1000, seed: int = 42) -> str:
        """Return ready-to-paste Python code for generating variates from a FitResult."""
        name = fit_result.distribution
        p = fit_result.params
        if name == "exponential":
            call = f"gen.exponential(rate={p['rate']}, size={size})"
        elif name == "erlang":
            call = f"gen.erlang(k={p['k']}, scale={p['scale']}, size={size})"
        elif name == "weibull":
            call = f"gen.weibull(shape={p['shape']}, scale={p['scale']}, size={size})"
        elif name == "lognormal":
            call = f"gen.lognormal(mu={p['mu']}, sigma={p['sigma']}, size={size})"
        elif name == "triangular":
            call = f"gen.triangular(low={p['min']}, mode={p['mode']}, high={p['max']}, size={size})"
        else:
            call = f"# Unsupported distribution: {name}"
        return (
            "from des_toolkit.input_modeling import VariateGenerator\n\n"
            f"gen = VariateGenerator(seed={seed})\n"
            f"samples = {call}\n"
        )

    def print_report(self):
        """Print a human-readable report for all fitted distributions."""
        if not self._results:
            self.fit_all()
        print(f"\nDistribution Fitting Report  (n={self.n})")
        print("=" * 50)
        for r in self._results.values():
            print(r.summary())
        best = self.best_fit()
        print(f"\n★  Best fit by AIC: {best.distribution.capitalize()}")

    # ------------------------------------------------------------------
    # Private fitting logic
    # ------------------------------------------------------------------

    def _fit_one(self, name: str) -> FitResult:
        """Fit one distribution and compute all three GOF tests."""
        params, scipy_dist, frozen, k_free = self._estimate_params(name)

        # Log-likelihood for AIC/BIC
        d_eval = np.where(self.data <= 0, 1e-9, self.data) if name in ("erlang", "weibull", "lognormal") else self.data
        try:
            log_lik = float(np.sum(frozen.logpdf(d_eval)))
        except Exception:
            log_lik = -np.inf
        aic = float(2 * k_free - 2 * log_lik)
        bic = float(k_free * np.log(self.n) - 2 * log_lik)

        # KS test
        ks_stat, ks_p = stats.kstest(self.data, frozen.cdf)

        # Chi-square test (adjusting df for estimated parameters)
        chi2_stat, chi2_p = self._chi2_test(frozen, k_free=k_free)

        # Anderson-Darling test
        ad_stat, ad_crit, ad_sig = self._ad_test(name, frozen)

        return FitResult(
            distribution=name,
            params=params,
            ks_statistic=float(ks_stat),
            ks_pvalue=float(ks_p),
            chi2_statistic=float(chi2_stat),
            chi2_pvalue=float(chi2_p),
            ad_statistic=float(ad_stat),
            ad_critical_values=list(ad_crit),
            ad_significance_levels=list(ad_sig),
            aic=aic,
            bic=bic,
            n_samples=self.n,
        )

    def _estimate_params(self, name: str):
        """Return (params_dict, scipy_dist_class, frozen_dist, n_free_params)."""
        d = self.data
        d_pos = np.where(d <= 0, 1e-9, d)
        if name == "exponential":
            loc, scale = stats.expon.fit(d, floc=0)
            rate = 1.0 / scale
            frozen = stats.expon(loc=loc, scale=scale)
            return {"rate": round(float(rate), 6), "mean": round(float(scale), 6)}, stats.expon, frozen, 1

        elif name == "erlang":
            # Erlang is Gamma with integer k (requires strictly positive data)
            fit_alpha, fit_loc, fit_scale = stats.gamma.fit(d_pos, floc=0)
            k = max(1, int(round(fit_alpha)))
            scale = float(np.mean(d_pos) / k)
            frozen = stats.erlang(a=k, loc=0, scale=scale)
            return {"k": int(k), "scale": round(scale, 6)}, stats.erlang, frozen, 2

        elif name == "weibull":
            c, loc, scale = stats.weibull_min.fit(d_pos, floc=0)
            frozen = stats.weibull_min(c=c, loc=loc, scale=scale)
            return {"shape": round(float(c), 6), "scale": round(float(scale), 6)}, stats.weibull_min, frozen, 2

        elif name == "lognormal":
            s, loc, scale = stats.lognorm.fit(d_pos, floc=0)
            mu = float(np.log(scale))
            frozen = stats.lognorm(s=s, loc=loc, scale=scale)
            return {"mu": round(mu, 6), "sigma": round(float(s), 6)}, stats.lognorm, frozen, 2

        elif name == "triangular":
            # scipy triangular: c is mode as fraction of [loc, loc+scale]
            c, loc, scale = stats.triang.fit(d)
            mode = float(loc + c * scale)
            frozen = stats.triang(c=c, loc=loc, scale=scale)
            return {
                "min": round(float(loc), 6),
                "mode": round(mode, 6),
                "max": round(float(loc + scale), 6),
            }, stats.triang, frozen, 3

        else:
            raise ValueError(f"Unknown distribution: {name}")

    def _chi2_test(self, frozen, k_free: int = 0) -> tuple[float, float]:
        """Perform chi-square GOF test with merged bins (expected >= 5)."""
        observed, bin_edges = np.histogram(self.data, bins=self.bins)
        # Use (-inf, ..., +inf) outer edges so total expected probability = 1.0
        edges_full = bin_edges.copy()
        edges_full[0] = -np.inf
        edges_full[-1] = np.inf
        expected = np.diff(frozen.cdf(edges_full)) * self.n
        # Merge bins with expected < 5
        obs_merged, exp_merged = [], []
        obs_acc, exp_acc = 0.0, 0.0
        for o, e in zip(observed, expected):
            obs_acc += o
            exp_acc += e
            if exp_acc >= 5:
                obs_merged.append(obs_acc)
                exp_merged.append(exp_acc)
                obs_acc, exp_acc = 0.0, 0.0
        if exp_acc > 0:
            if obs_merged:
                obs_merged[-1] += obs_acc
                exp_merged[-1] += exp_acc
            else:
                obs_merged.append(obs_acc)
                exp_merged.append(exp_acc)
        obs_arr = np.array(obs_merged)
        exp_arr = np.array(exp_merged)
        if len(obs_arr) < 2:
            return 0.0, 1.0
        chi2 = np.sum((obs_arr - exp_arr) ** 2 / np.maximum(exp_arr, 1e-12))
        df = max(1, len(obs_arr) - 1 - k_free)
        p = 1 - stats.chi2.cdf(chi2, df)
        return float(chi2), float(p)

    def _ad_test(self, name: str, frozen) -> tuple[float, list, list]:
        """Anderson-Darling test. Uses scipy built-ins where available without deprecation warnings."""
        scipy_ad_map = {
            "exponential": "expon",
            "weibull": "weibull_min",
        }
        if name in scipy_ad_map:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", FutureWarning)
                    result = stats.anderson(self.data, dist=scipy_ad_map[name])
                if hasattr(result, "critical_values") and result.critical_values is not None:
                    return float(result.statistic), list(result.critical_values), list(result.significance_level)
            except Exception:
                pass
        # Generic AD calculation
        n = self.n
        x_sorted = np.sort(self.data)
        cdf_vals = np.clip(frozen.cdf(x_sorted), 1e-10, 1 - 1e-10)
        i = np.arange(1, n + 1)
        A2 = -n - np.sum((2 * i - 1) / n * (np.log(cdf_vals) + np.log(1 - cdf_vals[::-1])))
        crit = np.array([3.857, 3.070, 2.492, 1.952, 1.591])
        sig = np.array([1.0, 2.5, 5.0, 10.0, 15.0])
        return float(A2), crit.tolist(), sig.tolist()
