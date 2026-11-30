"""
Output Analysis Module (Chapter 8)
=====================================
- Warm-up detection (Welch's method)
- Batch means & confidence intervals
- Paired t-tests for scenario comparison
- Number-of-replications calculator
- GEH statistic & correlation checks
- Regression / response-surface search
"""

from .warmup import WarmupDetector
from .confidence import BatchMeansCI, ReplicationCI
from .hypothesis import PairedTTest, ReplicationsCalculator, MultiScenarioComparison
from .validation import GEHValidator, KPIValidator
from .optimization import ResponseSurface

__all__ = [
    "WarmupDetector",
    "BatchMeansCI",
    "ReplicationCI",
    "PairedTTest",
    "ReplicationsCalculator",
    "MultiScenarioComparison",
    "GEHValidator",
    "KPIValidator",
    "ResponseSurface",
]
