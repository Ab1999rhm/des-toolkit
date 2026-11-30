"""
Input Modeling Module (Chapter 3)
==================================
- Distribution fitting: Exponential, Erlang, Weibull, Lognormal, Triangular
- Goodness-of-fit tests: KS, Chi-Square, Anderson-Darling
- Time-varying arrival rate estimation
- Random variate generation
- Common random numbers support
"""

from .fitter import DistributionFitter
from .arrival_rate import TimeVaryingArrivalRate
from .variate_gen import VariateGenerator, CRNStreams

__all__ = ["DistributionFitter", "TimeVaryingArrivalRate", "VariateGenerator", "CRNStreams"]
