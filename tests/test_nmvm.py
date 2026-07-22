"""Tests for NMVM model fitting (src/nmvm/)."""

import numpy as np
import pytest

from src.nmvm.gaussian import fit_gaussian, gaussian_log_density
from src.nmvm.npmle import NPMLENMVMModel
from src.nmvm.parametric import (
    GammaNMVMModel,
    GIGNMVMModel,
    InvGammaNMVMModel,
    LognormalNMVMModel,
)


# ---------------------------------------------------------------------------
# Gaussian MLE helpers
# ---------------------------------------------------------------------------

def test_gaussian_fit_1d():
    """fit_gaussian on 1-D data: recovered mu equals the sample mean."""
    rng = np.random.default_rng(42)
    X = rng.standard_normal(500)

    # Pass as (n, 1) column vector so fit_gaussian interprets it as 500 obs, d=1.
    result = fit_gaussian(X.reshape(-1, 1))
    mu_hat = result["mu"]

    np.testing.assert_allclose(mu_hat, X.mean(), atol=1e-10)


def test_gaussian_fit_nd():
    """fit_gaussian on n-D data: recovered mu and Sigma match sample statistics."""
    rng = np.random.default_rng(42)
    d = 3
    X = rng.standard_normal((500, d))

    result = fit_gaussian(X)

    np.testing.assert_allclose(result["mu"], X.mean(axis=0), atol=1e-10)
    Sigma_expected = np.cov(X.T, bias=True)
    np.testing.assert_allclose(result["Sigma"], Sigma_expected, atol=1e-10)


def test_gaussian_log_density_correct():
    """gaussian_log_density at the mode equals -d/2*log(2π) - 1/2*log(det(Σ))."""
    d = 2
    mu = np.array([1.0, -0.5])
    Sigma = np.array([[2.0, 0.5], [0.5, 1.0]])

    x_mode = mu[None, :]  # shape (1, d)
    log_dens = gaussian_log_density(x_mode, mu, Sigma)

    sign, log_det = np.linalg.slogdet(Sigma)
    expected = -0.5 * d * np.log(2.0 * np.pi) - 0.5 * log_det

    assert log_dens[0] == pytest.approx(expected, abs=1e-10)


# ---------------------------------------------------------------------------
# Parametric NMVM fits (smoke tests: no error + train_loglik attribute)
# ---------------------------------------------------------------------------

def _make_1d_data(n: int = 100, seed: int = 0) -> np.ndarray:
    """Return (n, 1) shaped data so NMVM models receive properly shaped input."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, 1))


def test_gig_nmvm_1d_fits_without_error():
    """GIGNMVMModel fits 100 standard-normal samples in 5 iterations without error."""
    X = _make_1d_data()
    model = GIGNMVMModel()
    model.fit(X, max_iter=5)
    assert hasattr(model, "train_loglik")
    assert np.isfinite(model.train_loglik)


def test_inv_gamma_nmvm_1d():
    """InvGammaNMVMModel fits without error and has a finite train_loglik."""
    X = _make_1d_data()
    model = InvGammaNMVMModel()
    model.fit(X, max_iter=5)
    assert hasattr(model, "train_loglik")
    assert np.isfinite(model.train_loglik)


def test_gamma_nmvm_1d():
    """GammaNMVMModel fits without error and has a finite train_loglik."""
    X = _make_1d_data()
    model = GammaNMVMModel()
    model.fit(X, max_iter=5)
    assert hasattr(model, "train_loglik")
    assert np.isfinite(model.train_loglik)


def test_lognormal_nmvm_1d():
    """LognormalNMVMModel fits without error and has a finite train_loglik."""
    X = _make_1d_data()
    model = LognormalNMVMModel(n_gh=20)
    model.fit(X, max_iter=5)
    assert hasattr(model, "train_loglik")
    assert np.isfinite(model.train_loglik)


def test_npmle_nmvm_1d():
    """NPMLENMVMModel fits without error and has a finite train_loglik."""
    X = _make_1d_data()
    model = NPMLENMVMModel(K=10)
    model.fit(X, max_iter=5)
    assert hasattr(model, "train_loglik")
    assert np.isfinite(model.train_loglik)


# ---------------------------------------------------------------------------
# Determinant normalisation
# ---------------------------------------------------------------------------

def test_determinant_normalization_1d():
    """After fitting with c0=1.0, det(Sigma) is within 1e-4 of 1.0."""
    X = _make_1d_data(n=200)
    model = GIGNMVMModel()
    model.fit(X, c0=1.0, max_iter=50)

    det_Sigma = float(np.linalg.det(model.Sigma))
    assert abs(det_Sigma - 1.0) < 1e-4, (
        f"det(Sigma)={det_Sigma:.8f}, expected ~1.0"
    )


# ---------------------------------------------------------------------------
# NPMLE-specific checks
# ---------------------------------------------------------------------------

def test_npmle_weights_sum_to_one():
    """After fitting, NPMLE mixing weights p_j sum to 1."""
    X = _make_1d_data(n=100)
    model = NPMLENMVMModel(K=10)
    model.fit(X, max_iter=20)

    weight_sum = float(np.sum(model.p_j))
    assert abs(weight_sum - 1.0) < 1e-10, f"sum(p_j)={weight_sum:.12f}"


def test_npmle_positive_support():
    """All NPMLE support points z_j are strictly positive."""
    X = _make_1d_data(n=100)
    model = NPMLENMVMModel(K=10)
    model.fit(X, max_iter=20)

    assert np.all(model.z_j > 0.0), (
        f"Non-positive support points found: {model.z_j[model.z_j <= 0]}"
    )


# ---------------------------------------------------------------------------
# Structural update consistency
# ---------------------------------------------------------------------------

def test_structural_update_consistency():
    """_structural_update produces (mu, gamma) satisfying both normal equations.

    The EM M-step solves:
        B1 * mu + n * gamma  = T   (T = sum_i b_i * x_i)
        n  * mu + A1 * gamma = S   (S = sum_i x_i)
    """
    rng = np.random.default_rng(7)
    n, d = 50, 2
    X = rng.standard_normal((n, d))
    a_i = np.abs(rng.standard_normal(n)) + 0.5  # positive weights
    b_i = np.abs(rng.standard_normal(n)) + 0.5

    model = GIGNMVMModel()
    mu_hat, gamma_hat, _ = model._structural_update(X, a_i, b_i)

    A1 = float(np.sum(a_i))
    B1 = float(np.sum(b_i))
    S = np.sum(X, axis=0)
    T = np.sum(b_i[:, None] * X, axis=0)

    np.testing.assert_allclose(B1 * mu_hat + n * gamma_hat, T, rtol=1e-10)
    np.testing.assert_allclose(n * mu_hat + A1 * gamma_hat, S, rtol=1e-10)
