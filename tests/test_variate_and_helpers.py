"""
Tests for VariateGenerator and utility helpers.
"""
import numpy as np
import pandas as pd
import pytest

from des_toolkit.input_modeling import DistributionFitter, VariateGenerator
from des_toolkit.input_modeling.fitter import FitResult
from des_toolkit.utils.helpers import load_csv_column, print_summary, summary_stats


def test_variate_generator_reset_reproducibility():
    gen = VariateGenerator(seed=42)
    first = gen.exponential(rate=0.5, size=20)
    gen.reset()
    second = gen.exponential(rate=0.5, size=20)
    assert np.allclose(first, second)


def test_variate_generator_distributions():
    gen = VariateGenerator(seed=123)

    exp_s = gen.exponential(rate=2.0, size=5000)
    assert np.all(exp_s > 0)
    assert abs(exp_s.mean() - 0.5) < 0.05

    erl_s = gen.erlang(k=3, scale=2.0, size=5000)
    assert np.all(erl_s > 0)
    assert abs(erl_s.mean() - 6.0) < 0.2

    wb_s = gen.weibull(shape=2.0, scale=10.0, size=5000)
    assert np.all(wb_s > 0)

    ln_s = gen.lognormal(mu=1.0, sigma=0.5, size=5000)
    assert np.all(ln_s > 0)
    assert abs(np.log(ln_s).mean() - 1.0) < 0.05

    tri_s = gen.triangular(low=2.0, mode=5.0, high=10.0, size=5000)
    assert np.all((tri_s >= 2.0) & (tri_s <= 10.0))
    assert abs(tri_s.mean() - (2.0 + 5.0 + 10.0) / 3.0) < 0.1

    uni_s = gen.uniform(low=1.0, high=4.0, size=1000)
    assert np.all((uni_s >= 1.0) & (uni_s < 4.0))


def test_variate_generator_from_fit_result_all_distributions():
    rng = np.random.default_rng(9)
    sample = rng.weibull(2.0, size=200) * 5.0 + 0.5
    fitter = DistributionFitter(sample)
    results = fitter.fit_all()

    gen = VariateGenerator(seed=7)
    for dist_name, fit_res in results.items():
        draws = gen.from_fit_result(fit_res, size=50)
        assert len(draws) == 50, f"Unexpected sample length for {dist_name}"
        assert np.all(np.isfinite(draws))


def test_variate_generator_from_fit_result_invalid_raises():
    fake = FitResult(
        distribution="cauchy",
        params={},
        ks_statistic=0.0,
        ks_pvalue=1.0,
        chi2_statistic=0.0,
        chi2_pvalue=1.0,
        ad_statistic=0.0,
        ad_critical_values=[1.0],
        ad_significance_levels=[5.0],
        aic=0.0,
        bic=0.0,
        n_samples=10,
    )
    gen = VariateGenerator(seed=1)
    with pytest.raises(ValueError, match="Unknown distribution"):
        gen.from_fit_result(fake, size=10)


def test_load_csv_column_and_missing_error(tmp_path):
    csv_file = tmp_path / "metrics.csv"
    df = pd.DataFrame({"wait": [1.5, np.nan, 3.5, 4.0], "other": [10, 20, 30, 40]})
    df.to_csv(csv_file, index=False)

    vals = load_csv_column(str(csv_file), "wait")
    assert np.allclose(vals, [1.5, 3.5, 4.0])
    assert vals.dtype == float

    with pytest.raises(ValueError, match="not in CSV"):
        load_csv_column(str(csv_file), "nonexistent")


def test_summary_stats_and_print_summary(capsys):
    data = [2.0, 4.0, 6.0, 8.0, 10.0]
    stats = summary_stats(data)
    assert stats["n"] == 5
    assert stats["mean"] == pytest.approx(6.0)
    assert stats["median"] == pytest.approx(6.0)
    assert stats["min"] == pytest.approx(2.0)
    assert stats["max"] == pytest.approx(10.0)
    assert stats["p25"] == pytest.approx(4.0)
    assert stats["p75"] == pytest.approx(8.0)

    print_summary(data, label="WaitTime")
    captured = capsys.readouterr().out
    assert "WaitTime Summary (n=5)" in captured
    assert "Mean   : 6.0000" in captured
