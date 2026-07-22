"""Parametric Normal Mean-Variance Mixture (NMVM) models.

Model: X | Z ~ N(mu + Z*gamma, Z*Sigma),  Z ~ F_theta (parametric).

Includes GIG, Inverse Gaussian, Inverse Gamma, Gamma, Exponential, and
Lognormal mixing distributions. All analytic densities use the Generalized
Hyperbolic (GH) formula or its limiting cases.
"""

from __future__ import annotations

import numpy as np
import scipy.integrate
import scipy.optimize
import scipy.stats
from scipy.special import kve, digamma, gammaln

from src.distributions.gig import (
    gig_posterior_moments,
    fit_gig_mstep,
    fit_inv_gaussian_mstep,
    fit_gamma_mstep,
    fit_inv_gamma_mstep,
    fit_lognormal_mstep,
    gig_moments,
    log_kv,
)
from src.nmvm.base import NMVMBase
from src.nmvm.gaussian import gaussian_log_density

_LOG2PI = np.log(2.0 * np.pi)

# ---------------------------------------------------------------------------
# Density helpers
# ---------------------------------------------------------------------------

def nmvm_log_density(
    x: np.ndarray,
    mu: np.ndarray,
    gamma: np.ndarray,
    Sigma: np.ndarray,
    mixing_pdf: callable,
    n_quad: int = 200,
) -> np.ndarray:
    """Log density via numerical quadrature over the mixing variable Z.

    Uses adaptive Gauss-Legendre quadrature on [eps, z_max] for each row of x.
    Suitable for mixing distributions without analytic GH form (e.g. lognormal).

    Parameters
    ----------
    x         : (n, d) observations.
    mu, gamma : (d,) location and skewness.
    Sigma     : (d, d) scatter.
    mixing_pdf: callable z -> scalar probability density of Z.
    n_quad    : number of quadrature nodes (ignored; uses scipy.integrate.quad).

    Returns
    -------
    (n,) log densities.
    """
    x = np.atleast_2d(x)
    n = x.shape[0]
    log_f = np.empty(n)

    for i in range(n):
        xi = x[i]
        def integrand(z):
            if z <= 0:
                return 0.0
            log_phi = float(gaussian_log_density(xi[None, :], mu + z * gamma, z * Sigma)[0])
            log_fz = np.log(max(float(mixing_pdf(z)), 1e-300))
            return np.exp(log_phi + log_fz)

        val, _ = scipy.integrate.quad(integrand, 1e-8, np.inf, limit=200)
        log_f[i] = np.log(max(val, 1e-300))

    return log_f


def ghyp_log_density_nd(
    X: np.ndarray,
    mu: np.ndarray,
    gamma: np.ndarray,
    Sigma: np.ndarray,
    lam: float,
    chi: float,
    psi: float,
) -> np.ndarray:
    """Analytic log density of the d-dimensional Generalized Hyperbolic distribution.

    Model: X|Z ~ N(mu + Z*gamma, Z*Sigma),  Z ~ GIG(lam, chi, psi).

    Derivation: integrating over Z gives
        log f(x) = -d/2*log(2pi) - 0.5*log(det(Sigma))
                   + lam/2*(log(psi) - log(chi)) - log(K_lam(sqrt(chi*psi)))
                   + nu/2*(log(chi+delta_i) - log(psi+q))
                   + log(K_nu(sqrt((chi+delta_i)*(psi+q))))
                   + (x-mu)^T Sigma^{-1} gamma
    where nu = lam - d/2, delta_i = (x_i-mu)^T Sigma^{-1} (x_i-mu),
    q = gamma^T Sigma^{-1} gamma.

    When psi <= 1e-8 the InvGamma limit formulas are used for stability.

    Parameters
    ----------
    X           : (n, d) observations.
    mu, gamma   : (d,) parameters.
    Sigma       : (d, d) scatter.
    lam, chi, psi: GIG parameters.

    Returns
    -------
    (n,) log densities.
    """
    X = np.atleast_2d(X)
    n, d = X.shape

    L = np.linalg.cholesky(Sigma)
    log_det_Sigma = 2.0 * np.sum(np.log(np.diag(L)))
    Sigma_inv_gamma = np.linalg.solve(Sigma, gamma)
    q = float(gamma @ Sigma_inv_gamma)

    diff = X - mu  # (n, d)
    sol = np.linalg.solve(L, diff.T)  # (d, n)
    delta_i = np.sum(sol ** 2, axis=0)  # (n,)

    chi = max(chi, 1e-12)
    nu = lam - d / 2.0
    psi_q = psi + q
    chi_i = chi + delta_i  # (n,)

    # Normalising term (log C_GIG + log 2 cancel):
    #   lam/2*(log psi - log chi) - log K_lam(sqrt(chi*psi))
    # InvGamma limit (psi -> 0, lam = -alpha):
    #   -> alpha*log(chi/2) + log(2) - gammaln(alpha)
    _PSI_SMALL = 1e-8
    if psi <= _PSI_SMALL and lam < 0:
        alpha = -lam
        log_norm = alpha * np.log(chi / 2.0) + np.log(2.0) - gammaln(alpha)
    else:
        sqrt_cp = np.sqrt(chi * psi)
        kve_lam = kve(lam, sqrt_cp)
        log_K_lam = np.log(max(float(kve_lam), 1e-300)) - sqrt_cp
        log_norm = 0.5 * lam * (np.log(psi) - np.log(chi)) - log_K_lam

    # Posterior Bessel term: nu/2*(log(chi_i) - log(psi_q)) + log K_nu(sqrt(chi_i*psi_q))
    # For InvGamma limit with q > 0 (gamma != 0): psi_q = psi + q ≈ q, numerically stable.
    # For InvGamma limit with q ≈ 0 (gamma ≈ 0): use t-distribution formula.
    _PSI_Q_SMALL = 1e-10
    if psi_q <= _PSI_Q_SMALL:
        # gamma ≈ 0 and psi ≈ 0: InvGamma mixing, use multivariate-t formula.
        # f(x) = (2pi)^{-d/2} |Sigma|^{-1/2} * (chi/2)^alpha * Gamma(alpha+d/2) / Gamma(alpha)
        #        * ((chi+delta)/2)^{-(alpha+d/2)}
        alpha = -lam
        log_f = (
            -0.5 * d * _LOG2PI
            - 0.5 * log_det_Sigma
            + gammaln(alpha + d / 2.0) - gammaln(alpha)
            + alpha * np.log(chi / 2.0)
            - (alpha + d / 2.0) * np.log(chi_i / 2.0)
            + diff @ Sigma_inv_gamma  # drift; negligible when gamma≈0
        )
        return log_f

    sqrt_term = np.sqrt(chi_i * psi_q)  # (n,)
    kve_nu_i = kve(nu, sqrt_term)
    log_K_nu_i = np.log(np.maximum(kve_nu_i, 1e-300)) - sqrt_term

    log_f = (
        -0.5 * d * _LOG2PI
        - 0.5 * log_det_Sigma
        + log_norm
        + 0.5 * nu * (np.log(chi_i) - np.log(psi_q))
        + log_K_nu_i
        + diff @ Sigma_inv_gamma
    )

    return log_f


def _lognormal_log_phi_matrix(
    X: np.ndarray,
    mu: np.ndarray,
    gamma: np.ndarray,
    Sigma: np.ndarray,
    z_k: np.ndarray,
) -> np.ndarray:
    """Vectorised (n, n_gh) matrix of log phi_d(x_i; mu+z_k*gamma, z_k*Sigma).

    Uses the GH-decomposition of the log-density to avoid inner loops:
        log phi_ij = C - d/2*log(z_k) - delta_i/(2*z_k) - z_k*q/2 + dot_i
    where delta_i = (x_i-mu)^T Sigma^{-1} (x_i-mu),
          dot_i   = (x_i-mu)^T Sigma^{-1} gamma,
          q       = gamma^T Sigma^{-1} gamma.
    """
    X = np.atleast_2d(X)
    n, d = X.shape
    L = np.linalg.cholesky(Sigma)
    log_det_Sigma = 2.0 * np.sum(np.log(np.diag(L)))

    diff = X - mu                                  # (n, d)
    sol = np.linalg.solve(L, diff.T)               # (d, n)
    delta_i = np.sum(sol ** 2, axis=0)             # (n,)
    Sigma_inv_gamma = np.linalg.solve(Sigma, gamma)
    dot_i = diff @ Sigma_inv_gamma                 # (n,)
    q = float(gamma @ Sigma_inv_gamma)

    const = -0.5 * d * _LOG2PI - 0.5 * log_det_Sigma
    # Broadcasting: (n, 1) op (1, n_gh)
    log_phi = (
        const
        - 0.5 * d * np.log(z_k)[None, :]
        - 0.5 * delta_i[:, None] / z_k[None, :]
        - 0.5 * q * z_k[None, :]
        + dot_i[:, None]
    )
    return log_phi  # (n, n_gh)


def _lognormal_gh_density(
    X: np.ndarray,
    mu: np.ndarray,
    gamma: np.ndarray,
    Sigma: np.ndarray,
    eta: float,
    tau2: float,
    n_gh: int = 64,
) -> np.ndarray:
    """Log density of NMVM with lognormal mixing, via Gauss-Hermite quadrature.

    Z ~ LogNormal(eta, tau2): change variables u=(log z - eta)/sqrt(2*tau2).
    f(x) ≈ 1/sqrt(pi) * sum_k w_k * phi_d(x; mu+z_k*gamma, z_k*Sigma).
    Fully vectorised: no Python loop over observations.
    """
    X = np.atleast_2d(X)
    t_k, w_k = np.polynomial.hermite.hermgauss(n_gh)
    z_k = np.exp(eta + np.sqrt(2.0 * tau2) * t_k)   # (n_gh,)
    log_w = np.log(w_k)                               # (n_gh,)

    log_phi = _lognormal_log_phi_matrix(X, mu, gamma, Sigma, z_k)  # (n, n_gh)
    log_terms = log_w[None, :] + log_phi                            # (n, n_gh)
    from scipy.special import logsumexp as _lse_sp
    log_f = -0.5 * np.log(np.pi) + _lse_sp(log_terms, axis=1)      # (n,)
    return log_f


def _logsumexp(a: np.ndarray) -> float:
    a_max = np.max(a)
    return float(a_max + np.log(np.sum(np.exp(a - a_max))))


# ---------------------------------------------------------------------------
# Shared EM scaffolding
# ---------------------------------------------------------------------------

def _mahalanobis_sq(X: np.ndarray, mu: np.ndarray, L: np.ndarray) -> np.ndarray:
    """Squared Mahalanobis distances given Cholesky factor L of Sigma."""
    diff = X - mu  # (n, d)
    sol = np.linalg.solve(L, diff.T)  # (d, n)
    return np.sum(sol ** 2, axis=0)   # (n,)


def _init_structural(X: np.ndarray, c0: float, rng: np.random.Generator):
    """Initialise mu, gamma, Sigma for EM (symmetric start)."""
    n, d = X.shape
    mu = X.mean(axis=0)
    Sigma_hat = np.cov(X.T, bias=True)
    if Sigma_hat.ndim == 0:
        Sigma_hat = np.atleast_2d(Sigma_hat)
    if d == 1:
        Sigma_hat = np.atleast_2d(Sigma_hat)
    # Normalize determinant
    sign, log_det = np.linalg.slogdet(Sigma_hat)
    s = (c0 / np.exp(log_det)) ** (1.0 / d)
    Sigma = s * Sigma_hat
    gamma = np.zeros(d)
    return mu, gamma, Sigma


def _n_struct_params(d: int) -> int:
    """Number of free structural parameters: d (mu) + d (gamma) + d(d+1)/2 - 1 (Sigma)."""
    return 2 * d + d * (d + 1) // 2 - 1


# ---------------------------------------------------------------------------
# GIG NMVM  (Generalized Hyperbolic)
# ---------------------------------------------------------------------------

class GIGNMVMModel(NMVMBase):
    """NMVM with Generalized Inverse Gaussian mixing.

    Z ~ GIG(lam, chi, psi). Marginal X is Generalized Hyperbolic.

    Parameters (3 mixing params: lam, chi, psi):
        n_params = 2*d + d*(d+1)//2 - 1 + 3
    """

    def __init__(self) -> None:
        super().__init__("GIG")
        self.lam: float = 1.0
        self.chi: float = 1.0
        self.psi: float = 1.0

    def fit(
        self,
        X: np.ndarray,
        c0: float = 1.0,
        max_iter: int = 300,
        tol: float = 1e-6,
    ) -> None:
        """EM/ECM fit for GIG-NMVM (Generalized Hyperbolic)."""
        X = np.atleast_2d(X)
        n, d = X.shape
        self.d = d
        self.n_train = n
        self.n_params = _n_struct_params(d) + 3

        rng = np.random.default_rng(0)
        mu, gamma, Sigma = _init_structural(X, c0, rng)
        lam, chi, psi = 1.0, 1.0, 1.0

        prev_loglik = -np.inf

        for _ in range(max_iter):
            L = np.linalg.cholesky(Sigma)
            Sigma_inv_g = np.linalg.solve(Sigma, gamma)
            q = float(gamma @ Sigma_inv_g)
            delta_i = _mahalanobis_sq(X, mu, L)

            # E-step
            a_i, b_i, c_i = gig_posterior_moments(lam, chi, psi, delta_i, q, d)

            # M-step structural
            mu, gamma, Sigma = self._structural_update(X, a_i, b_i)
            Sigma, gamma, s = self._determinant_normalize(Sigma, gamma, c0)
            chi /= s
            psi *= s

            # M-step mixing
            a_bar = float(np.mean(a_i))
            b_bar = float(np.mean(b_i))
            c_bar = float(np.mean(c_i)) - np.log(s)   # adjust for rescaling
            lam, chi, psi = fit_gig_mstep(a_bar / s, b_bar * s, c_bar,
                                           lam_init=lam, chi_init=chi, psi_init=psi)

            # Convergence check
            log_lik = float(np.sum(ghyp_log_density_nd(X, mu, gamma, Sigma, lam, chi, psi)))
            if abs(log_lik - prev_loglik) < tol * max(1.0, abs(prev_loglik)):
                break
            prev_loglik = log_lik

        self.mu = mu
        self.gamma = gamma
        self.Sigma = Sigma
        self.lam = lam
        self.chi = chi
        self.psi = psi

        moments = gig_moments(lam, chi, psi)
        self.m = moments["E[Z]"]
        self.var_Z = moments["Var[Z]"]
        self.train_loglik = float(np.sum(self.predict_log_density(X)))
        self.is_fitted = True

    def predict_log_density(self, X: np.ndarray) -> np.ndarray:
        return ghyp_log_density_nd(X, self.mu, self.gamma, self.Sigma,
                                   self.lam, self.chi, self.psi)


# ---------------------------------------------------------------------------
# Inverse Gaussian NMVM  (lam = -0.5 fixed)
# ---------------------------------------------------------------------------

class InvGaussianNMVMModel(NMVMBase):
    """NMVM with Inverse Gaussian mixing (GIG with lam=-0.5).

    Parameters (2 mixing params: chi, psi):
        n_params = 2*d + d*(d+1)//2 - 1 + 2
    """

    def __init__(self) -> None:
        super().__init__("InvGaussian")
        self.chi: float = 1.0
        self.psi: float = 1.0

    def fit(
        self,
        X: np.ndarray,
        c0: float = 1.0,
        max_iter: int = 300,
        tol: float = 1e-6,
    ) -> None:
        X = np.atleast_2d(X)
        n, d = X.shape
        self.d = d
        self.n_train = n
        self.n_params = _n_struct_params(d) + 2

        rng = np.random.default_rng(0)
        mu, gamma, Sigma = _init_structural(X, c0, rng)
        lam = -0.5
        chi, psi = 1.0, 1.0

        prev_loglik = -np.inf

        for _ in range(max_iter):
            L = np.linalg.cholesky(Sigma)
            Sigma_inv_g = np.linalg.solve(Sigma, gamma)
            q = float(gamma @ Sigma_inv_g)
            delta_i = _mahalanobis_sq(X, mu, L)

            a_i, b_i, c_i = gig_posterior_moments(lam, chi, psi, delta_i, q, d)

            mu, gamma, Sigma = self._structural_update(X, a_i, b_i)
            Sigma, gamma, s = self._determinant_normalize(Sigma, gamma, c0)
            chi /= s
            psi *= s

            a_bar = float(np.mean(a_i)) / s
            b_bar = float(np.mean(b_i)) * s
            chi, psi = fit_inv_gaussian_mstep(a_bar, b_bar)

            log_lik = float(np.sum(ghyp_log_density_nd(X, mu, gamma, Sigma, lam, chi, psi)))
            if abs(log_lik - prev_loglik) < tol * max(1.0, abs(prev_loglik)):
                break
            prev_loglik = log_lik

        self.mu = mu
        self.gamma = gamma
        self.Sigma = Sigma
        self.chi = chi
        self.psi = psi

        moments = gig_moments(lam, chi, psi)
        self.m = moments["E[Z]"]
        self.var_Z = moments["Var[Z]"]
        self.train_loglik = float(np.sum(self.predict_log_density(X)))
        self.is_fitted = True

    def predict_log_density(self, X: np.ndarray) -> np.ndarray:
        return ghyp_log_density_nd(X, self.mu, self.gamma, self.Sigma,
                                   -0.5, self.chi, self.psi)


# ---------------------------------------------------------------------------
# Inverse Gamma NMVM  (psi -> 0, lam = -alpha < 0)
# ---------------------------------------------------------------------------

class InvGammaNMVMModel(NMVMBase):
    """NMVM with Inverse Gamma mixing.

    InvGamma(alpha, beta) = GIG(-alpha, 2*beta, psi=0+).
    Uses GIG with psi=1e-10.

    Parameters (2 mixing params: alpha, beta):
        n_params = 2*d + d*(d+1)//2 - 1 + 2
    """

    def __init__(self) -> None:
        super().__init__("InvGamma")
        self.alpha: float = 3.0
        self.beta: float = 1.0

    def fit(
        self,
        X: np.ndarray,
        c0: float = 1.0,
        max_iter: int = 300,
        tol: float = 1e-6,
    ) -> None:
        X = np.atleast_2d(X)
        n, d = X.shape
        self.d = d
        self.n_train = n
        self.n_params = _n_struct_params(d) + 2

        _PSI_EPS = 1e-10

        rng = np.random.default_rng(0)
        mu, gamma, Sigma = _init_structural(X, c0, rng)
        alpha, beta = 3.0, 1.0

        prev_loglik = -np.inf

        for _ in range(max_iter):
            lam = -alpha
            chi = 2.0 * beta

            try:
                L = np.linalg.cholesky(Sigma)
            except np.linalg.LinAlgError:
                Sigma += np.eye(d) * 1e-6 * np.trace(Sigma) / d
                L = np.linalg.cholesky(Sigma)

            Sigma_inv_g = np.linalg.solve(Sigma, gamma)
            q = float(gamma @ Sigma_inv_g)
            delta_i = _mahalanobis_sq(X, mu, L)

            a_i, b_i, c_i = gig_posterior_moments(lam, chi, _PSI_EPS, delta_i, q, d)

            # Guard against non-finite moments
            a_i = np.where(np.isfinite(a_i) & (a_i > 0), a_i, np.median(a_i[np.isfinite(a_i) & (a_i > 0)]) if np.any(np.isfinite(a_i) & (a_i > 0)) else 1.0)
            b_i = np.where(np.isfinite(b_i) & (b_i > 0), b_i, np.median(b_i[np.isfinite(b_i) & (b_i > 0)]) if np.any(np.isfinite(b_i) & (b_i > 0)) else 1.0)
            c_i = np.where(np.isfinite(c_i), c_i, 0.0)

            mu_new, gamma_new, Sigma_new = self._structural_update(X, a_i, b_i)

            if not np.all(np.isfinite(Sigma_new)):
                pass  # keep previous Sigma
            else:
                mu, gamma, Sigma = mu_new, gamma_new, Sigma_new

            Sigma, gamma, s = self._determinant_normalize(Sigma, gamma, c0)
            beta /= s

            b_bar = float(np.mean(b_i)) * s
            c_bar = float(np.mean(c_i)) - np.log(s)
            alpha, beta_new = fit_inv_gamma_mstep(b_bar, c_bar)
            beta = beta_new

            log_lik = float(np.sum(ghyp_log_density_nd(
                X, mu, gamma, Sigma, -alpha, 2.0 * beta, _PSI_EPS)))
            if not np.isfinite(log_lik):
                break
            if abs(log_lik - prev_loglik) < tol * max(1.0, abs(prev_loglik)):
                break
            prev_loglik = log_lik

        self.mu = mu
        self.gamma = gamma
        self.Sigma = Sigma
        self.alpha = alpha
        self.beta = beta

        # InvGamma moments: E[Z]=beta/(alpha-1), Var[Z]=beta^2/((alpha-1)^2*(alpha-2))
        self.m = beta / (alpha - 1.0) if alpha > 1.0 else np.nan
        self.var_Z = (beta ** 2) / ((alpha - 1.0) ** 2 * (alpha - 2.0)) if alpha > 2.0 else np.nan
        self.train_loglik = float(np.sum(self.predict_log_density(X)))
        self.is_fitted = True

    def predict_log_density(self, X: np.ndarray) -> np.ndarray:
        return ghyp_log_density_nd(X, self.mu, self.gamma, self.Sigma,
                                   -self.alpha, 2.0 * self.beta, 1e-10)


# ---------------------------------------------------------------------------
# Gamma NMVM  (chi -> 0, lam = k > 0)
# ---------------------------------------------------------------------------

class GammaNMVMModel(NMVMBase):
    """NMVM with Gamma mixing.

    Gamma(k, beta) = GIG(k, chi=0+, 2*beta).
    Uses GIG with chi=1e-10.

    Parameters (2 mixing params: k, beta):
        n_params = 2*d + d*(d+1)//2 - 1 + 2
    """

    def __init__(self) -> None:
        super().__init__("Gamma")
        self.k: float = 1.0
        self.beta: float = 1.0

    def fit(
        self,
        X: np.ndarray,
        c0: float = 1.0,
        max_iter: int = 300,
        tol: float = 1e-6,
    ) -> None:
        X = np.atleast_2d(X)
        n, d = X.shape
        self.d = d
        self.n_train = n
        self.n_params = _n_struct_params(d) + 2

        _CHI_EPS = 1e-10

        rng = np.random.default_rng(0)
        mu, gamma, Sigma = _init_structural(X, c0, rng)
        k, beta = 1.0, 1.0

        prev_loglik = -np.inf

        for _ in range(max_iter):
            lam = k
            chi = _CHI_EPS
            psi = 2.0 * beta

            L = np.linalg.cholesky(Sigma)
            Sigma_inv_g = np.linalg.solve(Sigma, gamma)
            q = float(gamma @ Sigma_inv_g)
            delta_i = _mahalanobis_sq(X, mu, L)

            a_i, b_i, c_i = gig_posterior_moments(lam, chi, psi, delta_i, q, d)

            mu, gamma, Sigma = self._structural_update(X, a_i, b_i)
            Sigma, gamma, s = self._determinant_normalize(Sigma, gamma, c0)
            # psi = 2*beta scales by s; beta *= s
            beta *= s

            a_bar = float(np.mean(a_i)) / s
            c_bar = float(np.mean(c_i)) - np.log(s)
            k, beta_new = fit_gamma_mstep(a_bar, c_bar)
            beta = beta_new

            log_lik = float(np.sum(ghyp_log_density_nd(
                X, mu, gamma, Sigma, k, _CHI_EPS, 2.0 * beta)))
            if abs(log_lik - prev_loglik) < tol * max(1.0, abs(prev_loglik)):
                break
            prev_loglik = log_lik

        self.mu = mu
        self.gamma = gamma
        self.Sigma = Sigma
        self.k = k
        self.beta = beta

        # Gamma moments: E[Z]=k/beta, Var[Z]=k/beta^2
        self.m = k / beta
        self.var_Z = k / beta ** 2
        self.train_loglik = float(np.sum(self.predict_log_density(X)))
        self.is_fitted = True

    def predict_log_density(self, X: np.ndarray) -> np.ndarray:
        return ghyp_log_density_nd(X, self.mu, self.gamma, self.Sigma,
                                   self.k, 1e-10, 2.0 * self.beta)


# ---------------------------------------------------------------------------
# Exponential NMVM  (Gamma with k=1 fixed)
# ---------------------------------------------------------------------------

class ExponentialNMVMModel(NMVMBase):
    """NMVM with Exponential mixing (Gamma with k=1).

    Exp(beta) = GIG(1, chi=0+, 2*beta).

    Parameters (1 mixing param: beta):
        n_params = 2*d + d*(d+1)//2 - 1 + 1
    """

    def __init__(self) -> None:
        super().__init__("Exponential")
        self.beta: float = 1.0

    def fit(
        self,
        X: np.ndarray,
        c0: float = 1.0,
        max_iter: int = 300,
        tol: float = 1e-6,
    ) -> None:
        X = np.atleast_2d(X)
        n, d = X.shape
        self.d = d
        self.n_train = n
        self.n_params = _n_struct_params(d) + 1

        _CHI_EPS = 1e-10
        k = 1.0

        rng = np.random.default_rng(0)
        mu, gamma, Sigma = _init_structural(X, c0, rng)
        beta = 1.0

        prev_loglik = -np.inf

        for _ in range(max_iter):
            psi = 2.0 * beta

            L = np.linalg.cholesky(Sigma)
            Sigma_inv_g = np.linalg.solve(Sigma, gamma)
            q = float(gamma @ Sigma_inv_g)
            delta_i = _mahalanobis_sq(X, mu, L)

            a_i, b_i, c_i = gig_posterior_moments(k, _CHI_EPS, psi, delta_i, q, d)

            mu, gamma, Sigma = self._structural_update(X, a_i, b_i)
            Sigma, gamma, s = self._determinant_normalize(Sigma, gamma, c0)
            beta *= s

            # M-step for beta: Exp(beta) => E[Z]=1/beta, so beta = 1/a_bar
            a_bar = float(np.mean(a_i)) / s
            beta = 1.0 / a_bar

            log_lik = float(np.sum(ghyp_log_density_nd(
                X, mu, gamma, Sigma, k, _CHI_EPS, 2.0 * beta)))
            if abs(log_lik - prev_loglik) < tol * max(1.0, abs(prev_loglik)):
                break
            prev_loglik = log_lik

        self.mu = mu
        self.gamma = gamma
        self.Sigma = Sigma
        self.beta = beta

        self.m = 1.0 / beta
        self.var_Z = 1.0 / beta ** 2
        self.train_loglik = float(np.sum(self.predict_log_density(X)))
        self.is_fitted = True

    def predict_log_density(self, X: np.ndarray) -> np.ndarray:
        return ghyp_log_density_nd(X, self.mu, self.gamma, self.Sigma,
                                   1.0, 1e-10, 2.0 * self.beta)


# ---------------------------------------------------------------------------
# Lognormal NMVM  (Gauss-Hermite quadrature)
# ---------------------------------------------------------------------------

class LognormalNMVMModel(NMVMBase):
    """NMVM with Lognormal mixing, fitted via EM with Gauss-Hermite E-step.

    Z ~ LogNormal(eta, tau2).

    Parameters (2 mixing params: eta, tau2):
        n_params = 2*d + d*(d+1)//2 - 1 + 2
    """

    def __init__(self, n_gh: int = 64) -> None:
        super().__init__("Lognormal")
        self.eta: float = 0.0
        self.tau2: float = 1.0
        self.n_gh = n_gh

    def _gh_e_step(
        self,
        X: np.ndarray,
        mu: np.ndarray,
        gamma: np.ndarray,
        Sigma: np.ndarray,
        eta: float,
        tau2: float,
    ) -> tuple:
        """Gauss-Hermite E-step: returns a_i, b_i, c_i, d_i for each obs.

        Fully vectorised — no Python loop over observations.
        Change of variable: z = exp(eta + sqrt(2*tau2)*t), GH nodes t_k.
        Posterior weight tau_{ik} prop to w_k * phi_d(x_i; mu+z_k*gamma, z_k*Sigma).
        """
        from scipy.special import logsumexp as _lse_sp
        t_k, w_k = np.polynomial.hermite.hermgauss(self.n_gh)
        z_k = np.exp(eta + np.sqrt(2.0 * tau2) * t_k)   # (n_gh,)
        log_w = np.log(w_k)                               # (n_gh,)
        log_z_k = np.log(z_k)                             # (n_gh,)

        # Vectorised log-phi matrix: (n, n_gh)
        log_phi = _lognormal_log_phi_matrix(X, mu, gamma, Sigma, z_k)
        log_unnorm = log_w[None, :] + log_phi             # (n, n_gh)
        log_norm = _lse_sp(log_unnorm, axis=1, keepdims=True)  # (n, 1)
        log_tau = log_unnorm - log_norm                    # (n, n_gh)
        tau = np.exp(log_tau)                              # (n, n_gh)

        a_i = tau @ z_k           # (n,)
        b_i = tau @ (1.0 / z_k)  # (n,)
        c_i = tau @ log_z_k      # (n,)
        d_i = tau @ (log_z_k ** 2)  # (n,)
        return a_i, b_i, c_i, d_i

    def fit(
        self,
        X: np.ndarray,
        c0: float = 1.0,
        max_iter: int = 300,
        tol: float = 1e-6,
    ) -> None:
        X = np.atleast_2d(X)
        n, d = X.shape
        self.d = d
        self.n_train = n
        self.n_params = _n_struct_params(d) + 2

        rng = np.random.default_rng(0)
        mu, gamma, Sigma = _init_structural(X, c0, rng)
        eta, tau2 = 0.0, 1.0

        prev_loglik = -np.inf

        for _ in range(max_iter):
            # E-step via Gauss-Hermite
            a_i, b_i, c_i, d_i = self._gh_e_step(X, mu, gamma, Sigma, eta, tau2)

            # M-step structural
            mu, gamma, Sigma = self._structural_update(X, a_i, b_i)
            Sigma, gamma, s = self._determinant_normalize(Sigma, gamma, c0)

            # Adjust E-step stats for the scale change Z_new = Z/s
            a_bar = float(np.mean(a_i)) / s
            b_bar = float(np.mean(b_i)) * s
            c_bar = float(np.mean(c_i)) - np.log(s)
            d_bar = float(np.mean(d_i)) - 2.0 * np.log(s) * float(np.mean(c_i)) + np.log(s) ** 2

            # M-step mixing
            eta, tau2 = fit_lognormal_mstep(c_bar, d_bar)

            log_lik = float(np.sum(_lognormal_gh_density(X, mu, gamma, Sigma, eta, tau2, self.n_gh)))
            if abs(log_lik - prev_loglik) < tol * max(1.0, abs(prev_loglik)):
                break
            prev_loglik = log_lik

        self.mu = mu
        self.gamma = gamma
        self.Sigma = Sigma
        self.eta = eta
        self.tau2 = tau2

        self.m = np.exp(eta + 0.5 * tau2)
        self.var_Z = (np.exp(tau2) - 1.0) * np.exp(2.0 * eta + tau2)
        self.train_loglik = float(np.sum(self.predict_log_density(X)))
        self.is_fitted = True

    def predict_log_density(self, X: np.ndarray) -> np.ndarray:
        return _lognormal_gh_density(X, self.mu, self.gamma, self.Sigma,
                                     self.eta, self.tau2, self.n_gh)
