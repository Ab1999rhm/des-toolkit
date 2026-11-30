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
