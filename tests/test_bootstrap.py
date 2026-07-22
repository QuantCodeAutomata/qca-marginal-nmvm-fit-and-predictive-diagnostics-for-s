"""Tests for bootstrap utilities in src/portfolio/bootstrap.py."""

import numpy as np
import pytest

from src.portfolio.bootstrap import bootstrap_mean_ci, build_ambiguity_set, circular_block_bootstrap


def test_circular_bootstrap_shape():
    """circular_block_bootstrap output shape is (n_bootstrap, n)."""
    rng = np.random.default_rng(0)
    n = 120
    data = rng.standard_normal(n)

    resamples = circular_block_bootstrap(data, block_length=5, n_bootstrap=200, seed=1)

    assert resamples.shape == (200, n), (
        f"Expected shape (200, {n}), got {resamples.shape}"
    )


def test_circular_bootstrap_mean_coverage():
    """For i.i.d. normal data, the 95 % bootstrap CI for the mean is finite and lower < upper."""
    rng = np.random.default_rng(99)
    data = rng.standard_normal(300)

    lower, upper = bootstrap_mean_ci(data, block_length=1, n_bootstrap=2000, alpha=0.05, seed=42)

    assert np.isfinite(lower), "lower CI endpoint is not finite"
    assert np.isfinite(upper), "upper CI endpoint is not finite"
    assert lower < upper, f"lower={lower:.4f} is not less than upper={upper:.4f}"


def test_ambiguity_set_includes_best():
    """build_ambiguity_set always retains the best model."""
    rng = np.random.default_rng(0)
    n = 300

    scores = {
        "best": rng.standard_normal(n) + 1.0,
        "other_a": rng.standard_normal(n) + 0.5,
        "other_b": rng.standard_normal(n),
    }

    retained = build_ambiguity_set("best", scores, n_bootstrap=500, seed=7)

    assert "best" in retained, "'best' must always be in the ambiguity set"


def test_ambiguity_set_excludes_worse():
    """A model with much lower per-period log scores is excluded from the ambiguity set.

    The difference series d_k = best_scores - worse_scores has a large positive mean,
    so the bootstrap CI for the mean of d_k lies entirely above 0, and the worse model
    is excluded.
    """
    n = 500
    best_scores = np.zeros(n)           # per-period log-scores of best model
    worse_scores = np.full(n, -10.0)   # much worse

    model_log_scores = {"best": best_scores, "worse": worse_scores}

    retained = build_ambiguity_set(
        "best",
        model_log_scores,
        block_length=5,
        n_bootstrap=2000,
        alpha=0.05,
        seed=42,
    )

    assert "worse" not in retained, (
        "Model with much lower log-scores should be excluded from the ambiguity set"
    )
