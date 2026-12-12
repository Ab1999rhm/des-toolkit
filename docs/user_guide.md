# DES Analysis Toolkit — Complete User Guide

This guide explains **every step** required to install, run, and use the **DES Analysis Toolkit** — both via the **Streamlit Web Dashboard** and the **Python API** — including exact **inputs** and **expected outputs** for every tool.

---

## 1. Installation & Launch

### Step 1 — Clone the repository
```bash
git clone https://github.com/Ab1999rhm/des-toolkit.git
cd des-toolkit
```

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```
*(Optional: to import `des_toolkit` from another folder, run `pip install -e .` if `wheel` is installed, or add the cloned folder to `PYTHONPATH`.)*

### Step 3 — Launch the dashboard
```bash
python -m streamlit run app.py
```
Open the URL printed in your terminal (usually `http://localhost:8501`).

---

## 2. Dashboard & Python API Reference (Inputs → Steps → Expected Outputs)

### Start here: the Data page (upload once)
- Open **Data** in the sidebar and upload one or more CSV files (real data, simulation output, observed counts).
- Every column is validated as soon as you upload: missing values, non-numeric text, infinite values, negative values, and too few observations. Each column gets a status of **OK**, **Issues** or **Not numeric**, and you can view the invalid rows.
- Turn on **Negative values are allowed** for KPIs that can legitimately be negative (e.g. differences, profit).
- Files stay loaded for your browser session. On every tool page, pick **Uploaded data**, then choose the dataset and column. Invalid rows are skipped automatically and the page tells you how many.
- You can still **Paste numbers**, or **Upload CSV** directly on a tool page; files uploaded there are saved too and show up on the other pages.

### Tool 1: Distribution Fitting
**Purpose:** Fit probability distributions to observed inter-arrival or service-time data and test goodness of fit.

- **Input:**
  - **Minimum 5 numeric observations** with non-zero variance (e.g., inter-arrival times in minutes: `2.3, 1.1, 5.4, ...`).
  - Accepted via: **Uploaded data** (from the Data page), **Paste numbers** (comma/space/newline separated), **Upload CSV** (select the numeric column), or the **Use generated sample data** toggle.
  - **Settings:** Select any subset of `exponential`, `erlang`, `weibull`, `lognormal`, `triangular`, and choose histogram bin count (default $\sqrt{n}$).
- **Steps (UI):**
  1. Open **Distribution Fitting** in the sidebar.
  2. Load your data using one of the 3 input tabs.
  3. Select the distributions to test and click **Run fitting**.
- **Expected Output:**
  - **Summary banner:** Best-fitting distribution by lowest AIC and its exact fitted parameters.
  - **Comparison table:** Fitted parameters, KS p-value & PASS/FAIL, Chi-Square p-value & PASS/FAIL, Anderson-Darling PASS/FAIL, AIC, BIC, and `All Pass`.
  - **Charts:** Empirical histogram overlaid with fitted PDF curves + Q-Q plot for the best distribution.
  - **Downloads / Code:** `fit_results.csv` download button + ready-to-paste Python `VariateGenerator` code block.
- **Python API:**
  ```python
  from des_toolkit.input_modeling import DistributionFitter
  fitter = DistributionFitter(data)
  fitter.fit_all()
  best = fitter.best_fit(criterion="aic")
  print(fitter.summary_table())
  print(DistributionFitter.to_python_code(best, size=1000, seed=42))
  ```

---

### Tool 2: Time-Varying Arrival Rate & NHPP Generator
**Purpose:** Estimate time-dependent arrival rates $\lambda(t)$ (e.g., rush hours, flight schedules) and generate synthetic arrival timestamps.

- **Input:**
  - **Arrival timestamps** (non-empty numeric list or CSV column, e.g., hours of the day `0.1, 0.5, 1.2, ...`).
  - **Horizon:** Total duration in the same time unit (e.g., `24.0` for 24 hours).
  - **Number of intervals:** Integer between 4 and 48 (e.g., `24` for hourly bins).
- **Steps (UI):**
  1. Open **Time-Varying Arrivals** in the sidebar.
  2. Paste timestamps or upload a CSV column.
  3. Set **Horizon**, **Number of intervals**, and toggle **Show KDE-smoothed rate**.
  4. Click **Estimate arrival rates**.
- **Expected Output:**
  - **Metrics:** Total arrivals, Mean rate, Peak interval rate.
  - **Chart:** Bar chart of piecewise-constant $\lambda(t)$ overlaid with the KDE-smoothed curve.
  - **Tables & Download:** Full interval rates table, Top 3 peak intervals table, and `arrival_rates.csv`.
- **Python API (including NHPP timestamp generation):**
  ```python
  from des_toolkit.input_modeling import TimeVaryingArrivalRate
  arr = TimeVaryingArrivalRate(timestamps, horizon=24.0, n_intervals=24)
  rates_df = arr.piecewise_rates()
  simulated_arrivals = arr.generate_arrivals(seed=42)
  ```

---

### Tool 3: Common Random Numbers (CRN) & Variate Generation
**Purpose:** Generate reproducible random samples from fitted distributions with independent, synchronized RNG streams per stochastic component.

- **Input:** A `FitResult` object (or distribution parameters) + `base_seed`.
- **Expected Output:** Synchronized `np.ndarray` samples that remain identical for unchanged processes across scenarios.
- **Python API:**
  ```python
  from des_toolkit.input_modeling import CRNStreams
  crn = CRNStreams(base_seed=42)
  arr_rng = crn.stream("arrivals")
  srv_rng = crn.stream("service")

  # Scenario A
  a1 = arr_rng.from_fit_result(best, size=500)

  # Reset before Scenario B
  crn.reset_all()
  a2 = arr_rng.from_fit_result(best, size=500)  # identical to a1
  ```

---

### Tool 4: Warm-up Detection
**Purpose:** Identify where the initial transient phase ends in a long simulation run (Welch's moving-average method).

- **Input:**
  - **Minimum 10 time-series observations** (e.g., queue lengths recorded at regular intervals).
  - **Moving-average window:** Integer between 3 and 50 (default `10`).
- **Steps (UI):**
  1. Open **Warm-up Detection** in the sidebar.
  2. Paste time-series values or upload a CSV column.
  3. Set the moving-average window and click **Detect warm-up**.
- **Expected Output:**
  - **Metrics:** Warm-up cutoff index, Steady-state observation count, Steady-state mean.
  - **Chart:** Time-series colored by Warm-up (rose) vs. Steady-state (sky blue), moving-average line, and vertical cutoff marker.
  - **Download:** `warmup_detection.csv` with `is_warmup` flag for each observation.

---

### Tool 5: Confidence Intervals
**Purpose:** Compute t-based confidence intervals for KPIs from either **30 independent replications** or **steady-state batch means**.

- **Input:**
  - **Independent Replications mode:** At least **2** KPI values (one per replication, e.g., 30 runs).
  - **Steady-State Batch Means mode:** At least `2 * n_batches` observations (warm-up already removed).
  - **Confidence level:** `0.90`, `0.95`, or `0.99`.
- **Steps (UI):**
  1. Open **Confidence Intervals** in the sidebar.
  2. Choose **Independent Replications** or **Steady-State Batch Means**.
  3. Paste values or upload a CSV column, choose confidence level, and click **Compute confidence interval**.
- **Expected Output:**
  - **Metrics:** Mean, CI Lower, CI Upper, Half-width ($\pm$).
  - **Chart & Summary:** Bar chart of replication/batch values with Mean and CI lines + formatted text summary.

---

### Tool 6: Scenario Comparison (2-Scenario & 3+ Multi-Scenario)
**Purpose:** Statistically compare Baseline vs. one or more what-if scenarios.

- **Input:**
  - **Two Scenarios (Paired t-test):** Equal-length numeric lists (or CSV columns) for Scenario A and Scenario B, plus confidence level.
  - **Multi-Scenario Table (3+ Scenarios CSV):** A CSV (or editable table) where each column is a scenario and each row is a matched replication (at least 2 scenarios, equal replication counts $\ge 2$).
- **Steps (UI):**
  1. Open **Scenario Comparison** in the sidebar.
  2. Select **Two Scenarios (Paired t-test)** or **Multi-Scenario Table (3+ Scenarios CSV)**.
  3. Load/edit your data, select the Baseline column (multi-scenario mode), and click **Run paired t-test** / **Compare all scenarios**.
- **Expected Output:**
  - **2-Scenario:** Significance alert, Mean difference ($B - A$), 95% CI, p-value, Box plot, per-replication differences table, and `scenario_comparison.csv`.
  - **3+ Scenarios:** Full comparison table with Mean, Std Dev, 95% CI Lower/Upper, Half-Width, Diff vs. Baseline, p-value, and Bonferroni-adjusted significance + error-bar chart + `multi_scenario_comparison.csv`.

---

### Tool 7: Replications Calculator
**Purpose:** Calculate how many simulation replications ($n$) are required to achieve a desired CI half-width.

- **Input:**
  - **Pilot KPI values:** At least **5** pilot replications.
  - **Target half-width:** Positive number (absolute, or relative fraction e.g. `0.05` for 5% of mean when **Relative** is checked).
  - **Confidence level:** `0.90`, `0.95`, or `0.99`.
- **Expected Output:**
  - **Metrics:** Pilot runs, Replications needed ($n$), Additional runs required.
  - **Chart:** Curve showing how CI half-width shrinks as $n$ increases, with Target and $n$ markers.

---

### Tool 8: Model Validation (GEH & Benchmark KPI)
**Purpose:** Validate simulation outputs against real-world data.

- **Input:**
  - **GEH & Correlation mode:** Equal-length arrays of **Simulated counts** and **Observed real counts**.
  - **Benchmark KPI mode:** Simulated replication KPIs ($\ge 2$ values), **Real-world benchmark KPI** (float), and **Allowed relative error (%)**.
- **Expected Output:**
  - **GEH mode:** Pass/Fail banner (passes if $\ge 85\%$ of counts have $\text{GEH} < 5$), Mean GEH, `% GEH < 5`, Pearson $r$, RMSE, scatter plot, per-interval table, and `geh_validation.csv`.
  - **Benchmark KPI mode:** Pass/Fail banner, Simulated mean, Benchmark, Relative error %, one-sample t-test p-value, and 95% CI coverage check.

---

### Tool 9: Response Surface Optimizer
**Purpose:** Fit a quadratic regression surface to what-if experiment results and find the optimal parameter value.

- **Input:**
  - **Factor values ($x$)** and **KPI responses ($y$)** of equal length ($\ge 3$ design points).
  - **Minimize KPI** toggle (on = minimize e.g. wait time; off = maximize e.g. throughput).
- **Expected Output:**
  - **Metrics:** Optimal factor value, Optimal predicted KPI, Surface $R^2$.
  - **Chart:** Scatter plot of experiments, fitted quadratic curve, and vertical marker at the optimal setting.
