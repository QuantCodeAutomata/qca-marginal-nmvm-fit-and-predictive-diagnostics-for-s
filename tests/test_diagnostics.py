"""Tests for model diagnostics utilities in src/diagnostics.py."""

import numpy as np
import pytest
import scipy.stats

from src.diagnostics import aic, bic, ks_distance, log_score, tail_quantile_errors


def test_log_score_basic():
    """log_score of all-zero log densities is exactly 0.0."""
    log_densities = np.zeros(100)
    assert log_score(log_densities) == pytest.approx(0.0, abs=1e-15)


def test_aic_formula():
    """AIC = -2 * log_likelihood + 2 * k."""
    loglik = 10.0
    k = 3
    expected = -2.0 * loglik + 2.0 * k  # = -14.0
    assert aic(loglik, k) == pytest.approx(expected, abs=1e-12)


def test_bic_formula():
    """BIC = -2 * log_likelihood + k * log(n)."""
    loglik = 10.0
    k = 3
    n = 100
    expected = -2.0 * loglik + k * np.log(n)
    assert bic(loglik, k, n) == pytest.approx(expected, abs=1e-12)


def test_tail_quantile_errors_shape():
    """tail_quantile_errors returns a dict with the expected keys and shapes."""
    rng = np.random.default_rng(0)
    samples = rng.standard_normal(500)
    ppf_func = scipy.stats.norm.ppf

    result = tail_quantile_errors(samples, ppf_func)

    assert set(result.keys()) == {"probs", "empirical_q", "fitted_q", "errors"}

    default_probs = np.array([0.01, 0.025, 0.05, 0.95, 0.975, 0.99])
    assert result["probs"].shape == default_probs.shape
    assert result["empirical_q"].shape == default_probs.shape
    assert result["fitted_q"].shape == default_probs.shape
    assert result["errors"].shape == default_probs.shape


def test_ks_distance_uniform():
    """KS distance between large uniform sample and its true CDF is < 0.1."""
    rng = np.random.default_rng(42)
    samples = rng.uniform(0.0, 1.0, size=2000)
    ks = ks_distance(samples, scipy.stats.uniform.cdf)
    assert ks < 0.1, f"KS distance to uniform CDF = {ks:.4f}, expected < 0.1"


def test_ks_distance_wrong_dist():
    """KS distance between N(0,1) samples and an exponential CDF exceeds 0.1."""
    rng = np.random.default_rng(42)
    samples = rng.standard_normal(500)

    # Exponential(1) CDF is very different from N(0,1)
    exp_cdf = scipy.stats.expon.cdf

    ks = ks_distance(samples, exp_cdf)
    assert ks > 0.1, f"KS distance = {ks:.4f} expected to be > 0.1"
