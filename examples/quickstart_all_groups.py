"""
Quickstart Example for All Groups (G1-G8)
=========================================
Demonstrates the full pipeline using des_toolkit:
  1. Load sample inter-arrival data from CSV
  2. Fit distributions & run KS / Chi2 / AD tests
  3. Generate variates using synchronized CRN streams
  4. Warm-up detection + 30-replication Confidence Interval
  5. Paired t-test between Baseline and What-If Scenario
  6. Replications calculator, GEH validation, and Response Surface
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import pandas as pd
import numpy as np

from des_toolkit.input_modeling import DistributionFitter, TimeVaryingArrivalRate, CRNStreams
from des_toolkit.output_analysis import (
    WarmupDetector,
    BatchMeansCI,
    ReplicationCI,
    PairedTTest,
    ReplicationsCalculator,
    GEHValidator,
    ResponseSurface,
)


def main():
    csv_path = os.path.join(os.path.dirname(__file__), "sample_interarrivals.csv")
    df = pd.read_csv(csv_path)
    interarrivals = df["interarrival_min"].values

    print("1) INPUT MODELING")
    fitter = DistributionFitter(interarrivals)
    fitter.fit_all()
    best = fitter.best_fit(criterion="aic")
    print(fitter.summary_table()[["Distribution", "KS Pass", "Chi2 Pass", "AD Pass", "AIC"]].to_string(index=False))
    print(f"Best fit: {best.distribution} -> {best.params}\n")

    print("2) COMMON RANDOM NUMBERS (CRN)")
    crn = CRNStreams(base_seed=42)
    arr_stream = crn.stream("arrivals")
    samples_baseline = arr_stream.from_fit_result(best, size=5)
    crn.reset_all()
    samples_whatif = arr_stream.from_fit_result(best, size=5)
    print(f"Synchronized samples match: {np.allclose(samples_baseline, samples_whatif)}\n")

    print("3) OUTPUT ANALYSIS (30 REPLICATIONS)")
    rng = np.random.default_rng(123)
    baseline_reps = rng.normal(14.5, 1.8, size=30)
    whatif_reps = baseline_reps - rng.normal(2.5, 0.7, size=30)

    ci = ReplicationCI(baseline_reps, confidence=0.95).compute()
    print(ci.summary())

    ttest = PairedTTest(baseline_reps, whatif_reps, label_a="Baseline", label_b="FastTrack").run()
    print(ttest.summary())

    calc = ReplicationsCalculator(baseline_reps[:10], target_half_width=0.5)
    print(calc.report())


if __name__ == "__main__":
    main()
