# DES Analysis Toolkit — Group 6

> **Calibration & Analysis toolkit for all simulation groups**
> Software Engineering · Sisay Negash · October 2026

---

## What This Is

A reusable Python package + Streamlit dashboard built by **Group 6** and used by **all 8 simulation groups** (G1–G8) in the *Modeling and Simulation of Discrete-Event Systems* course project.

---

## Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/your-org/des-toolkit.git
cd des-toolkit

# 2. Install package and dependencies (editable install lets other repos import des_toolkit)
pip install -e .

# 3. Launch the dashboard
python -m streamlit run app.py

# 4. Or use the Python API directly
python -c "
from des_toolkit.input_modeling import DistributionFitter
import numpy as np
data = np.random.exponential(scale=5, size=200)
fitter = DistributionFitter(data)
fitter.fit_all()
fitter.print_report()
"
```

---

## Package Structure

```
des-toolkit/
├── app.py                        ← Streamlit dashboard (run this)
├── requirements.txt
├── des_toolkit/
│   ├── input_modeling/
│   │   ├── fitter.py             ← Distribution fitting + GOF tests
│   │   ├── arrival_rate.py       ← Time-varying λ(t) estimation
│   │   └── variate_gen.py        ← Random variate generation + CRN
│   ├── output_analysis/
│   │   ├── warmup.py             ← Welch's warm-up detection
│   │   ├── confidence.py         ← Batch means confidence intervals
│   │   ├── hypothesis.py         ← Paired t-test + replications calculator
│   │   ├── validation.py         ← GEH statistic + Pearson correlation
│   │   └── optimization.py       ← Response surface / regression optimizer
│   └── utils/
├── tests/                        ← Pytest unit tests
├── examples/                     ← Jupyter notebook examples
└── docs/                         ← User guide
```

---

## Features

### 📈 Input Modeling (Ch. 3)
| Feature | Details |
|---------|---------|
| Distribution fitting | Exponential, Erlang, Weibull, Lognormal, Triangular |
| GOF tests | Kolmogorov-Smirnov, Chi-Square, Anderson-Darling |
| Time-varying arrivals | Piecewise-constant + KDE-smoothed λ(t) |
| Random variates | From fitted distributions, with CRN seed support |

### 📊 Output Analysis (Ch. 8)
| Feature | Details |
|---------|---------|
| Warm-up detection | Welch's moving-average method |
| Confidence intervals | Batch means with configurable n_batches |
| Scenario comparison | Paired t-test over replications |
| Replications calculator | Sequential procedure for target half-width |
| GEH validation | GEH statistic + Pearson r vs real counts |
| Optimization | Quadratic response surface search |

---

## Python API Examples

```python
from des_toolkit.input_modeling import DistributionFitter
import numpy as np

# Fit all distributions to your inter-arrival times
data = np.array([1.2, 3.4, 0.8, 2.1, 5.3, ...])
fitter = DistributionFitter(data)
results = fitter.fit_all()
best = fitter.best_fit()          # lowest AIC
print(best.summary())
table = fitter.summary_table()    # pandas DataFrame

# Generate variates from the best fit
from des_toolkit.input_modeling import VariateGenerator
gen = VariateGenerator(seed=42)
samples = gen.from_fit_result(best, size=1000)
```

```python
from des_toolkit.output_analysis import WarmupDetector, BatchMeansCI

# Detect warm-up
wd = WarmupDetector(queue_lengths)
warmup_end = wd.detect()
steady = wd.steady_state_data()

# Confidence interval
bm = BatchMeansCI(steady, n_batches=25, confidence=0.95)
ci = bm.compute()
print(ci.summary())
```

```python
from des_toolkit.output_analysis import PairedTTest

# Compare two scenarios
test = PairedTTest(baseline_kpis, new_policy_kpis,
                   label_a="Baseline", label_b="FastTrack")
result = test.run()
print(result.summary())
```

---

## Releases

| Version | Date | Notes |
|---------|------|-------|
| v0.1.0 | Week 1 | Initial release — distribution fitting |
| v0.2.0 | Week 3 | Output analysis complete |
| v0.3.0 | Week 5 | Dashboard full release |

---

## Reporting Issues

👉 **[Open an issue](https://github.com/your-org/des-toolkit/issues/new/choose)**

Please use the correct template:
- 🐛 **Bug Report** — something is broken
- ✨ **Feature Request** — you need a new distribution or test
- ❓ **Question** — usage help

We respond within **24 hours** (weekdays).

---

## Team Roles

| Role | Responsibility |
|------|---------------|
| Project Manager | Coordination, releases, timeline |
| Data Engineer | Gather test datasets, CI/CD |
| Modeler | Statistical design of fitting methods |
| Programmer | Core Python package (lead coder) |
| Statistics Analyst | Implement and verify all statistical tests |
| Validator / Presenter | Test toolkit against other groups, write docs |

---

## License & Ethics
- All test data used is public, non-personal, and properly cited.
- Code is original — any reused snippets are cited inline.
- Tools: Python 3.10+, Git, Jupyter.
