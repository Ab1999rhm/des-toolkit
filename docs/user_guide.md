# DES Analysis Toolkit — User Guide (For Groups 1–8)

Welcome! This guide shows every simulation group how to install and use **Group 6's Calibration & Analysis Toolkit** in your own Python simulation or via the interactive Streamlit dashboard.

---

## 1. Installation

From your own project's virtual environment, install the toolkit directly:

```bash
# Option A: Install from a local clone (editable)
git clone <REPO_URL>
cd "DES Analysis Toolkit"
pip install -e .

# Option B: Install directly from GitHub
pip install git+<REPO_URL>
```

To launch the interactive web dashboard:

```bash
python -m streamlit run app.py
```

---

## 2. Which Tool Should My Group Use?

| Group | Project | Primary Toolkit Modules |
|---|---|---|
| **G1** | Hospital Emergency Department | `DistributionFitter`, `TimeVaryingArrivalRate`, `CRNStreams`, `ReplicationCI`, `PairedTTest` |
| **G2** | Container Terminal | `DistributionFitter` (ship arrivals), `VariateGenerator`, `BatchMeansCI` / `ReplicationCI`, `PairedTTest` |
| **G3** | Semiconductor Wafer Fab | `DistributionFitter`, `WarmupDetector`, `BatchMeansCI`, `PairedTTest` |
| **G4** | Airport Check-in & Security | `TimeVaryingArrivalRate` (flight schedule), `DistributionFitter` (service times), `ReplicationCI`, `PairedTTest` |
| **G5** | Signalized Urban Intersection | `GEHValidator` (counts vs. Toronto TMC), `TimeVaryingArrivalRate`, `PairedTTest` |
| **G7** | Bridge Construction Risk | `DistributionFitter` (triangular/lognormal), `VariateGenerator`, `ReplicationsCalculator` |
| **G8** | Hospital Outpatient Clinic | `DistributionFitter`, `TimeVaryingArrivalRate`, `WarmupDetector`, `ReplicationCI`, `PairedTTest` |

---

## 3. Input Modeling (Chapter 3)

### 3.1 Fit Distributions & Check Goodness-of-Fit
Fits **Exponential, Erlang, Weibull, Lognormal, and Triangular** distributions and runs **KS, Chi-Square, and Anderson-Darling** tests.

```python
import pandas as pd
from des_toolkit.input_modeling import DistributionFitter

data = pd.read_csv("examples/sample_interarrivals.csv")["interarrival_min"].values

fitter = DistributionFitter(data)
fitter.fit_all()
fitter.print_report()

best = fitter.best_fit(criterion="aic")
print("Best distribution:", best.distribution, best.params)
```

### 3.2 Time-Varying Arrival Rates $\lambda(t)$
For non-stationary arrivals (rush hours, flight banks):

```python
from des_toolkit.input_modeling import TimeVaryingArrivalRate

arr = TimeVaryingArrivalRate(arrival_timestamps, horizon=24.0, n_intervals=24)
rates_df = arr.piecewise_rates()
print(arr.peak_hours(top_n=3))
```

### 3.3 Random Variate Generation & Common Random Numbers (CRN)
Use `CRNStreams` so every stochastic component (arrivals, triage, service) has its own synchronized RNG stream across scenarios:

```python
from des_toolkit.input_modeling import CRNStreams

crn = CRNStreams(base_seed=42)
arrivals_rng = crn.stream("arrivals")
service_rng = crn.stream("service")

# Run Baseline
t_arr = arrivals_rng.from_fit_result(best, size=1000)

# Reset all streams before running Scenario B (Common Random Numbers!)
crn.reset_all()
t_arr_b = arrivals_rng.from_fit_result(best, size=1000)
assert (t_arr == t_arr_b).all()
```

---

## 4. Output Analysis (Chapter 8)

### 4.1 Warm-up Detection (Steady-State Simulations)
```python
from des_toolkit.output_analysis import WarmupDetector

wd = WarmupDetector(queue_length_series)
warmup_end = wd.detect()
steady_data = wd.steady_state_data()
wd.print_report()
```

### 4.2 Confidence Intervals (30 Replications or Batch Means)
For **30 independent replications** (G1, G2, G4, G5, G8):
```python
from des_toolkit.output_analysis import ReplicationCI

ci = ReplicationCI(rep_waiting_times, confidence=0.95).compute()
print(ci.summary())
```

For a **long steady-state run** (G3):
```python
from des_toolkit.output_analysis import BatchMeansCI

ci = BatchMeansCI(steady_data, n_batches=25, confidence=0.95).compute()
print(ci.summary())
```

### 4.3 Scenario Comparison (Paired t-Test) & Replications Calculator
```python
from des_toolkit.output_analysis import PairedTTest, ReplicationsCalculator

# Compare Baseline vs. New Policy across matched replications
test = PairedTTest(baseline_kpis, new_policy_kpis, label_a="Baseline", label_b="FastTrack")
print(test.run().summary())

# Check if 30 replications are enough for ±0.5 half-width
calc = ReplicationsCalculator(pilot_kpis, target_half_width=0.5, confidence=0.95)
print(calc.report())
```

### 4.4 GEH Validation (G5 Traffic & Count Validation)
```python
from des_toolkit.output_analysis import GEHValidator

val = GEHValidator(simulated=sim_counts, observed=real_counts)
print(val.compute().summary())
```

### 4.5 Response Surface Optimization
```python
from des_toolkit.output_analysis import ResponseSurface

rs = ResponseSurface(
    factor_values={"n_servers": [3, 5, 7, 10, 12, 15]},
    responses=[48, 32, 20, 14, 13, 13.5],
    minimize_response=True,
)
print(rs.fit_and_optimize().summary())
```

---

## 5. Getting Help & Reporting Bugs
Open an issue on the repository using the **Bug Report** or **Feature Request** template, and include your group number (e.g., `G2`) and a minimal snippet to reproduce.
