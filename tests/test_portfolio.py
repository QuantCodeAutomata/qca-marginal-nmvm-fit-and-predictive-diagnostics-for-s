"""Tests for CPT portfolio utilities in src/portfolio/cpt.py."""

import numpy as np
import pytest

from src.portfolio.cpt import (
    compress_scenarios,
    cpt_value,
    robust_cpt_value,
    w_minus,
    w_plus,
)


# ---------------------------------------------------------------------------
# CPT value function
# ---------------------------------------------------------------------------

def test_cpt_value_all_gains():
    """CPT value is positive when all portfolio outcomes are gains (> 0)."""
    # All scenarios positive; with c=1 and r_f=r_0=0, all outcomes are positive.
    scenarios = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    val = cpt_value(c=1.0, scenarios=scenarios, r_f=0.0, r_0=0.0)
    assert val > 0.0, f"CPT value with all gains expected > 0, got {val:.6f}"


def test_cpt_value_all_losses():
    """CPT value is negative when all portfolio outcomes are losses (< 0)."""
    scenarios = np.array([-1.0, -2.0, -3.0, -4.0, -5.0])
    val = cpt_value(c=1.0, scenarios=scenarios, r_f=0.0, r_0=0.0)
    assert val < 0.0, f"CPT value with all losses expected < 0, got {val:.6f}"


def test_cpt_value_zero_exposure():
    """At c=0 with r_f=r_0, all outcomes are 0 and CPT value equals 0.

    When c=0: portfolio return = r_f for all scenarios → outcome = r_f - r_0.
    Setting r_f = r_0 = 0 gives outcome = 0 → v(0) = 0 → CPT = 0.
    """
    scenarios = np.array([-2.0, 0.5, 1.0, 3.0, -1.0])
    val = cpt_value(c=0.0, scenarios=scenarios, r_f=0.0, r_0=0.0)
    assert val == pytest.approx(0.0, abs=1e-12), (
        f"CPT value at c=0 with r_f=r_0=0 expected 0.0, got {val:.2e}"
    )


# ---------------------------------------------------------------------------
# Probability weighting functions
# ---------------------------------------------------------------------------

def test_w_plus_monotone():
    """w_plus is strictly monotonically increasing on (0, 1)."""
    probs = np.linspace(0.01, 0.99, 100)
    weights = w_plus(probs)
    diffs = np.diff(weights)
    assert np.all(diffs > 0), (
        f"w_plus is not monotone; min diff = {diffs.min():.2e}"
    )


def test_w_minus_monotone():
    """w_minus is strictly monotonically increasing on (0, 1)."""
    probs = np.linspace(0.01, 0.99, 100)
    weights = w_minus(probs)
    diffs = np.diff(weights)
    assert np.all(diffs > 0), (
        f"w_minus is not monotone; min diff = {diffs.min():.2e}"
    )


# ---------------------------------------------------------------------------
# Scenario compression
# ---------------------------------------------------------------------------

def test_compress_scenarios_length():
    """compress_scenarios returns exactly M representative scenarios."""
    rng = np.random.default_rng(0)
    scenarios = rng.standard_normal(250)
    M = 20

    compressed = compress_scenarios(scenarios, M)

    assert len(compressed) == M, (
        f"Expected {M} scenarios, got {len(compressed)}"
    )


# ---------------------------------------------------------------------------
# Robust CPT value
# ---------------------------------------------------------------------------

def test_robust_cpt_value_leq_all_branches():
    """robust_cpt_value (min over models) is <= each individual model's CPT value."""
    rng = np.random.default_rng(5)
    scenarios_list = [rng.standard_normal(200) for _ in range(4)]
    c = 0.3

    robust_val = robust_cpt_value(c, scenarios_list, r_f=0.0, r_0=0.0)

    for k, scen in enumerate(scenarios_list):
        individual_val = cpt_value(c, scen, r_f=0.0, r_0=0.0)
        assert robust_val <= individual_val + 1e-12, (
            f"robust_cpt_value={robust_val:.6f} > branch {k} value={individual_val:.6f}"
        )
