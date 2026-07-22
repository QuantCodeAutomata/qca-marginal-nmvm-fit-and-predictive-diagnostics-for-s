"""Tests for GIG distribution utilities in src/distributions/gig.py."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import digamma, kve

from src.distributions.gig import (
    bessel_ratio,
    fit_gamma_mstep,
    fit_inv_gamma_mstep,
    fit_lognormal_mstep,
    gig_moments,
    log_gig_density,
    log_kve,
)


def test_log_kve_basic():
    """kve returns a positive value; log_kve gives a finite log."""
    val = kve(1.0, 1.0)
    assert val > 0.0

    lv = log_kve(1.0, 1.0)
    assert np.isfinite(lv)


def test_bessel_ratio_positive():
    """bessel_ratio returns a positive value for positive inputs."""
    ratio = bessel_ratio(1.0, 0.0, 1.0)
    assert ratio > 0.0

    ratio2 = bessel_ratio(2.0, 1.0, 2.0)
    assert ratio2 > 0.0


def test_gig_moments_gamma_limit():
    """For GIG with chi→0, psi=2*beta, lam=k, verify E[Z] ≈ k/beta.

    Gamma(k, beta) is the GIG limit as chi → 0 with lam=k and psi=2*beta.
    The mean of Gamma(k, beta) is k/beta.
    """
    k = 3.0
    beta = 2.0
    chi = 1e-10  # near-zero, approximating the Gamma limit
    psi = 2.0 * beta
    lam = k

    moments = gig_moments(lam, chi, psi)
    ez = moments["E[Z]"]

    expected = k / beta  # = 1.5
    assert abs(ez - expected) / expected < 0.05, (
        f"Gamma limit: E[Z]={ez:.6f}, expected {expected:.6f}"
    )


def test_gig_moments_invgamma_limit():
    """For GIG with lam=-alpha, chi=2*beta, psi→0, verify E[Z] ≈ beta/(alpha-1).

    InvGamma(alpha, beta) is the GIG limit as psi → 0 with lam=-alpha and
    chi=2*beta.  The mean of InvGamma(alpha, beta) is beta/(alpha-1).
    """
    alpha = 3.0
    beta = 4.0
    lam = -alpha
    chi = 2.0 * beta  # = 8.0
    psi = 1e-10  # near-zero, approximating the InvGamma limit

    moments = gig_moments(lam, chi, psi)
    ez = moments["E[Z]"]

    expected = beta / (alpha - 1.0)  # = 2.0
    assert abs(ez - expected) / expected < 0.05, (
        f"InvGamma limit: E[Z]={ez:.6f}, expected {expected:.6f}"
    )


def test_log_gig_density_integrates_to_one():
    """For valid GIG parameters, exp(log_gig_density) integrates to 1 over (0, ∞)."""
    lam, chi, psi = 1.5, 2.0, 3.0

    result, err = quad(
        lambda z: np.exp(log_gig_density(z, lam, chi, psi)),
        0.0,
        np.inf,
        limit=500,
    )

    assert abs(result - 1.0) < 1e-5, (
        f"GIG density integrates to {result:.8f}, expected 1.0 (err={err:.2e})"
    )


def test_fit_gamma_mstep_consistency():
    """Simulate Gamma samples, compute a_bar and c_bar, fit, verify recovery.

    For Gamma(k, beta): E[Z] = k/beta, E[log Z] = digamma(k) - log(beta).
    The M-step should recover k and beta from these sufficient statistics.
    """
    k_true = 3.0
    beta_true = 2.0

    rng = np.random.default_rng(0)
    samples = rng.gamma(shape=k_true, scale=1.0 / beta_true, size=5000)

    a_bar = float(np.mean(samples))
    c_bar = float(np.mean(np.log(samples)))

    k_fit, beta_fit = fit_gamma_mstep(a_bar, c_bar)

    assert abs(k_fit - k_true) / k_true < 0.05, (
        f"k: got {k_fit:.4f}, expected {k_true}"
    )
    assert abs(beta_fit - beta_true) / beta_true < 0.05, (
        f"beta: got {beta_fit:.4f}, expected {beta_true}"
    )


def test_fit_inv_gamma_mstep_constraint():
    """fit_inv_gamma_mstep always returns alpha >= 2.05 (the enforced minimum)."""
    alpha_min = 2.05

    test_cases = [
        (1.0, 0.0),     # c_bar near zero → would push alpha to boundary
        (2.0, -5.0),    # extreme c_bar
        (0.5, 2.0),
        (3.0, 1.0),
    ]
    for b_bar, c_bar in test_cases:
        alpha, beta = fit_inv_gamma_mstep(b_bar, c_bar, alpha_min=alpha_min)
        assert alpha >= alpha_min, (
            f"alpha={alpha:.4f} < {alpha_min} for b_bar={b_bar}, c_bar={c_bar}"
        )


def test_fit_lognormal_mstep():
    """Verify eta and tau2 formulas from the M-step.

    For LogNormal(eta, tau2): E[log Z] = eta, E[(log Z)^2] = eta^2 + tau2.
    So: eta = c_bar, tau2 = d_bar - c_bar^2.
    """
    c_bar = 0.5
    d_bar = 0.75  # E[(log Z)^2]

    eta, tau2 = fit_lognormal_mstep(c_bar, d_bar)

    assert eta == pytest.approx(c_bar, abs=1e-12), f"eta={eta}, expected {c_bar}"
    expected_tau2 = d_bar - c_bar ** 2  # = 0.75 - 0.25 = 0.50
    assert tau2 == pytest.approx(expected_tau2, abs=1e-10), (
        f"tau2={tau2}, expected {expected_tau2}"
    )
    assert tau2 > 0.0
