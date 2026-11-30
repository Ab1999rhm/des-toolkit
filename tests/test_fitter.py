"""
Tests for DistributionFitter
"""
import numpy as np
import pytest
from des_toolkit.input_modeling import DistributionFitter


@pytest.fixture
def exp_data():
    rng = np.random.default_rng(0)
    return rng.exponential(scale=5.0, size=300)


def test_fit_exponential(exp_data):
    f = DistributionFitter(exp_data)
    r = f.fit("exponential")
    assert r.distribution == "exponential"
    assert "rate" in r.params
    assert r.ks_statistic >= 0
    assert 0 <= r.ks_pvalue <= 1


def test_fit_all_returns_five(exp_data):
    f = DistributionFitter(exp_data)
    results = f.fit_all()
    assert len(results) == 5


def test_best_fit_returns_result(exp_data):
    f = DistributionFitter(exp_data)
    f.fit_all()
    best = f.best_fit()
    assert best is not None
    assert best.aic < 0 or best.aic > 0  # just not nan


def test_summary_table_shape(exp_data):
    f = DistributionFitter(exp_data)
    f.fit_all()
    tbl = f.summary_table()
    assert len(tbl) == 5
    assert "AIC" in tbl.columns


def test_exponential_data_passes_ks(exp_data):
    f = DistributionFitter(exp_data)
    r = f.fit("exponential")
    # Exponential data should fit exponential well
    assert r.ks_pvalue > 0.05, f"KS p={r.ks_pvalue} too low for exponential data"


def test_nan_handling_and_frozen_dist():
    rng = np.random.default_rng(7)
    data = np.append(rng.exponential(scale=3.0, size=100), [np.nan, np.nan])
    with pytest.warns(UserWarning):
        f = DistributionFitter(data)
    assert f.n == 100
    frozen = f.get_frozen_distribution("exponential")
    assert 0 <= frozen.cdf(3.0) <= 1


def test_crn_streams_synchronization():
    from des_toolkit.input_modeling import CRNStreams
    crn = CRNStreams(base_seed=42)
    s1 = crn.stream("arrivals")
    s2 = crn.stream("service")
    a1 = s1.exponential(rate=0.5, size=10)
    b1 = s2.weibull(shape=2.0, scale=5.0, size=10)
    assert not np.allclose(a1, b1)

    crn.reset_all()
    a2 = crn.stream("arrivals").exponential(rate=0.5, size=10)
    assert np.allclose(a1, a2)


def test_time_varying_arrival_rate():
    from des_toolkit.input_modeling import TimeVaryingArrivalRate
    rng = np.random.default_rng(8)
    arrivals = rng.uniform(0, 24, 240)
    tv = TimeVaryingArrivalRate(arrivals, horizon=24.0, n_intervals=24)
    df = tv.piecewise_rates()
    assert len(df) == 24
    assert df["count"].sum() == 240
    assert len(tv.peak_hours(3)) == 3
    sim_arrivals = tv.generate_arrivals(seed=42)
    assert len(sim_arrivals) > 0
    assert np.all((sim_arrivals >= 0) & (sim_arrivals <= 24.0))


def test_zero_values_and_constant_data():
    with pytest.warns(UserWarning):
        f = DistributionFitter([0.0, 0.0, 1.2, 2.5, 3.1, 0.4, 5.0, 1.1, 2.2, 0.8])
    results = f.fit_all()
    assert len(results) == 5
    assert all(np.isfinite(r.aic) for r in results.values())
    code = DistributionFitter.to_python_code(f.best_fit())
    assert "VariateGenerator" in code

    with pytest.raises(ValueError, match="zero variance"):
        DistributionFitter([5.0] * 10)
