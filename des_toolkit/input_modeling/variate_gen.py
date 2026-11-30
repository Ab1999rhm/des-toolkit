"""
Random Variate Generator
=========================
Generates random samples from fitted distributions.
Supports Common Random Numbers (CRN) for variance reduction.
"""

import numpy as np
from typing import Optional


class VariateGenerator:
    """
    Generate random variates from named distributions.
    Supports a fixed seed / CRN stream for reproducibility.

    Usage
    -----
    >>> gen = VariateGenerator(seed=42)
    >>> gen.exponential(rate=2.0, size=100)
    >>> gen.weibull(shape=1.5, scale=10.0, size=100)
    """

    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.default_rng(seed)
        self._seed = seed

    def reset(self):
        """Reset the RNG to the original seed (Common Random Numbers)."""
        self.rng = np.random.default_rng(self._seed)

    # --- Distributions ---

    def exponential(self, rate: float, size: int = 1) -> np.ndarray:
        """Exponential(rate). Mean = 1/rate."""
        return self.rng.exponential(scale=1.0 / rate, size=size)

    def erlang(self, k: int, scale: float, size: int = 1) -> np.ndarray:
        """Erlang(k, scale). Sum of k Exponential(1/scale) samples."""
        return self.rng.gamma(shape=k, scale=scale, size=size)

    def weibull(self, shape: float, scale: float, size: int = 1) -> np.ndarray:
        """Weibull(shape, scale)."""
        return scale * self.rng.weibull(shape, size=size)

    def lognormal(self, mu: float, sigma: float, size: int = 1) -> np.ndarray:
        """Lognormal(mu, sigma) where mu and sigma are the log-space parameters."""
        return self.rng.lognormal(mean=mu, sigma=sigma, size=size)

    def triangular(self, low: float, mode: float, high: float, size: int = 1) -> np.ndarray:
        """Triangular(low, mode, high)."""
        return self.rng.triangular(left=low, mode=mode, right=high, size=size)

    def uniform(self, low: float = 0.0, high: float = 1.0, size: int = 1) -> np.ndarray:
        return self.rng.uniform(low=low, high=high, size=size)

    def from_fit_result(self, fit_result, size: int = 1) -> np.ndarray:
        """
        Generate variates directly from a FitResult object returned by DistributionFitter.
        """
        name = fit_result.distribution
        p = fit_result.params
        if name == "exponential":
            return self.exponential(rate=p["rate"], size=size)
        elif name == "erlang":
            return self.erlang(k=p["k"], scale=p["scale"], size=size)
        elif name == "weibull":
            return self.weibull(shape=p["shape"], scale=p["scale"], size=size)
        elif name == "lognormal":
            return self.lognormal(mu=p["mu"], sigma=p["sigma"], size=size)
        elif name == "triangular":
            return self.triangular(low=p["min"], mode=p["mode"], high=p["max"], size=size)
        else:
            raise ValueError(f"Unknown distribution: {name}")


class CRNStreams:
    """
    Manages independent, synchronized Common Random Number (CRN) streams.

    In DES, each stochastic source (e.g., 'arrivals', 'triage_time', 'service_time')
    should have its own independent RNG stream so that scenario changes in one
    process do not desynchronize random numbers in another.

    Usage
    -----
    >>> crn = CRNStreams(base_seed=42)
    >>> arrivals_gen = crn.stream("arrivals")
    >>> service_gen = crn.stream("service")
    >>> # Reset all streams before running Scenario B:
    >>> crn.reset_all()
    """

    def __init__(self, base_seed: int = 42):
        self.base_seed = base_seed
        self._streams: dict[str, VariateGenerator] = {}
        self._stream_names: list[str] = []

    def stream(self, name: str) -> VariateGenerator:
        """Get or create a named independent VariateGenerator stream."""
        if name not in self._streams:
            # Deterministic child seed derived from base_seed and stream index
            idx = len(self._stream_names)
            self._stream_names.append(name)
            ss = np.random.SeedSequence(self.base_seed)
            child_seed = int(ss.spawn(idx + 1)[-1].generate_state(1)[0])
            self._streams[name] = VariateGenerator(seed=child_seed)
        return self._streams[name]

    def reset_all(self):
        """Reset all streams back to their initial seeds for the next scenario."""
        for gen in self._streams.values():
            gen.reset()

