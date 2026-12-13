# Changelog

All notable changes to the **DES Analysis Toolkit (Group 6)** are documented in this file.

## [Unreleased]
- Added group integration Jupyter notebooks for Group 1 (Emergency Department), Group 5 (Signalized Urban Intersection), and Group 7 (Bridge Construction Monte Carlo).
- Expanded unit test coverage for `VariateGenerator`, utility helpers, multi-factor `ResponseSurface`, and Streamlit `AppTest` dashboard smoke checks.
- Added `tests/conftest.py` so `pytest` resolves `des_toolkit` from the repository root automatically.
- Added GitHub Actions CI workflow to run `pytest` across Python 3.10–3.12.

## [0.1.0] - Initial Toolkit Release
- Implemented input modeling modules: `DistributionFitter` (Exponential, Erlang, Weibull, Lognormal, Triangular + KS, Chi-Square, Anderson-Darling), `TimeVaryingArrivalRate` (piecewise, KDE, NHPP thinning), `VariateGenerator`, and `CRNStreams`.
- Implemented output analysis modules: `WarmupDetector`, `BatchMeansCI`, `ReplicationCI`, `PairedTTest`, `ReplicationsCalculator`, `MultiScenarioComparison`, `GEHValidator`, `KPIValidator`, and `ResponseSurface`.
- Built multi-page Streamlit dashboard (`app.py` and `app_pages/`) with interactive Plotly charts and CSV exports.
