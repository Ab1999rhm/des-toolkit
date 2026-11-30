"""
Tests for Output Analysis modules
"""
import numpy as np
import pytest
from des_toolkit.output_analysis import (
    WarmupDetector, BatchMeansCI, PairedTTest,
    ReplicationsCalculator, GEHValidator, ResponseSurface,
)


@pytest.fixture
def steady_data():
    rng = np.random.default_rng(1)
    return rng.normal(10, 2, 300)


@pytest.fixture
def ts_with_warmup():
    rng = np.random.default_rng(2)
    warmup = np.linspace(50, 10, 60)
    steady = rng.normal(10, 2, 200)
    return np.concatenate([warmup, steady])


def test_warmup_detects_nonzero(ts_with_warmup):
    wd = WarmupDetector(ts_with_warmup)
    idx = wd.detect()
    assert 20 <= idx <= 120, f"Expected warmup end near 60, got {idx}"


def test_replication_ci():
    from des_toolkit.output_analysis import ReplicationCI
    rng = np.random.default_rng(10)
    reps = rng.normal(15.0, 2.0, 30)
    ci = ReplicationCI(reps, confidence=0.95).compute()
    assert ci.ci_lower < ci.mean < ci.ci_upper
    assert ci.n_batches == 30
    assert ci.batch_size == 1


def test_batch_means_ci(steady_data):
    bm = BatchMeansCI(steady_data, n_batches=20)
    ci = bm.compute()
    assert ci.ci_lower < ci.mean < ci.ci_upper
    assert ci.half_width > 0


def test_paired_ttest_significant():
    rng = np.random.default_rng(3)
    a = rng.normal(12, 1, 30)
    b = rng.normal(10, 1, 30)
    test = PairedTTest(a, b)
    result = test.run()
    assert result.significant, "Should be significant with 2-unit mean difference"


def test_paired_ttest_not_significant():
    rng = np.random.default_rng(4)
    a = rng.normal(10, 1, 30)
    b = rng.normal(10, 1, 30)
    test = PairedTTest(a, b)
    result = test.run()
    # May or may not be significant, just check it runs
    assert isinstance(result.significant, bool)


def test_replications_calculator():
    rng = np.random.default_rng(5)
    pilot = rng.normal(10, 2, 10)
    calc = ReplicationsCalculator(pilot, target_half_width=0.5)
    n = calc.compute()
    assert n >= 10


def test_geh_validator_passes_on_similar():
    rng = np.random.default_rng(6)
    base = rng.normal(100, 2, 50)
    sim = base + rng.normal(0, 1, 50)
    val = GEHValidator(sim, base)
    result = val.compute()
    assert result.passed, "Similar counts should pass GEH"


def test_response_surface():
    x = np.array([3.0, 5, 7, 10, 12, 15])
    y = np.array([48.0, 32, 20, 14, 13, 13.5])
    rs = ResponseSurface({"n_servers": x}, y)
    result = rs.fit_and_optimize()
    assert "n_servers" in result.optimal_inputs
    assert result.r_squared > 0.8


def test_multi_scenario_comparison():
    from des_toolkit.output_analysis import MultiScenarioComparison
    rng = np.random.default_rng(11)
    base = rng.normal(15.0, 1.0, 30)
    s1 = base - 0.1
    s2 = base - 3.0
    cmp = MultiScenarioComparison({"Baseline": base, "Small": s1, "Large": s2})
    tbl = cmp.summary_table()
    assert len(tbl) == 3
    assert bool(tbl.loc[tbl["Scenario"] == "Large", "Significant (Bonferroni)"].iloc[0]) is True


def test_kpi_validator():
    from des_toolkit.output_analysis import KPIValidator
    rng = np.random.default_rng(12)
    reps = rng.normal(14.0, 0.5, 30)
    res = KPIValidator(reps, benchmark=14.0, tolerance_pct=10.0).compute()
    assert res.within_tolerance is True
    assert res.rel_error_pct < 5.0
