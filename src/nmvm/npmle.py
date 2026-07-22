"""Non-Parametric Maximum Likelihood Estimator (NPMLE) for NMVM models.

Estimates the mixing distribution F non-parametrically as a discrete
distribution on K support points using the EM algorithm.

Model: X | Z ~ N(mu + Z*gamma, Z*Sigma),  Z ~ sum_j p_j * delta_{z_j}.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp as sp_logsumexp

from src.nmvm.base import NMVMBase

_LOG2PI = np.log(2.0 * np.pi)


class NPMLENMVMModel(NMVMBase):
    """NPMLE semiparametric NMVM via discrete EM on K support points.

    Support points z_j are log-spaced on [z_min, z_max] and are updated
    each EM iteration by determinant-normalizing Sigma (remapping z_j <- z_j/s).

    Parameters
    ----------
    K      : number of support points (default 45).
    z_min  : lower bound of initial support (default 0.025).
    z_max  : upper bound of initial support (default 16.0).
    """

    def __init__(
        self,
        K: int = 45,
        z_min: float = 0.025,
        z_max: float = 16.0,
    ) -> None:
        super().__init__("NPMLE")
        self.K = K
        self.z_min = z_min
        self.z_max = z_max
        self.z_j: np.ndarray | None = None   # (K,) support points
        self.p_j: np.ndarray | None = None   # (K,) mixing weights

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _log_phi_matrix(
        X: np.ndarray,
        mu: np.ndarray,
        gamma: np.ndarray,
        L: np.ndarray,
        log_det_Sigma: float,
        z_j: np.ndarray,
        Sigma_inv_gamma: np.ndarray,
    ) -> np.ndarray:
        """Compute (n, K) matrix of log phi_d(x_i; mu+z_j*gamma, z_j*Sigma).

        Uses the decomposition:
            log phi_ij = C - d/2*log(z_j) - 1/2*(delta_i/z_j + z_j*q
                         - 2*dot(diff_i, Sigma_inv_gamma))
        where C = -d/2*log(2*pi) - 1/2*log_det_Sigma,
              delta_i = (x_i - mu)^T Sigma^{-1} (x_i - mu),
              q = gamma^T Sigma_inv_gamma.
        """
        n, d = X.shape
        K = len(z_j)

        diff = X - mu  # (n, d)
        sol = np.linalg.solve(L, diff.T)  # (d, n)
        delta_i = np.sum(sol ** 2, axis=0)  # (n,)
        dot_i = diff @ Sigma_inv_gamma       # (n,)   diff_i^T Sigma^{-1} gamma
        q = float(gamma @ Sigma_inv_gamma)

        const = -0.5 * d * _LOG2PI - 0.5 * log_det_Sigma

        # Broadcast: (n, K)
        log_phi = (
            const
            - 0.5 * d * np.log(z_j)[None, :]          # (1, K)
            - 0.5 * delta_i[:, None] / z_j[None, :]   # (n, K)
            - 0.5 * q * z_j[None, :]                   # (1, K)
            + dot_i[:, None]                            # (n, 1)
        )
        return log_phi  # (n, K)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
        c0: float = 1.0,
        max_iter: int = 300,
        tol: float = 1e-6,
    ) -> None:
        """Fit NPMLE-NMVM via EM.

        E-step : compute responsibilities tau_{ij} in log-space.
        M-step : update weights p_j, structural params (mu, gamma, Sigma),
                 and remap support z_j <- z_j / s after det-normalization.
        """
        X = np.atleast_2d(X)
        n, d = X.shape
        self.d = d
        self.n_train = n
        self.n_params = (2 * d + d * (d + 1) // 2 - 1) + (self.K - 1)

        # Initialise support and weights
        z_j = np.logspace(np.log10(self.z_min), np.log10(self.z_max), self.K)
        p_j = np.full(self.K, 1.0 / self.K)

        # Initialise structural params
        mu = X.mean(axis=0)
        Sigma_raw = np.cov(X.T, bias=True)
        if Sigma_raw.ndim == 0:
            Sigma_raw = np.atleast_2d(Sigma_raw)
        sign, log_det = np.linalg.slogdet(Sigma_raw)
        s0 = (c0 / np.exp(log_det)) ** (1.0 / d)
        Sigma = s0 * Sigma_raw
        gamma = np.zeros(d)

        prev_loglik = -np.inf

        for _ in range(max_iter):
            L = np.linalg.cholesky(Sigma)
            log_det_Sigma = 2.0 * np.sum(np.log(np.diag(L)))
            Sigma_inv_gamma = np.linalg.solve(Sigma, gamma)

            # ----------------------------------------------------------
            # E-step: responsibilities (n, K)
            # ----------------------------------------------------------
            log_phi = self._log_phi_matrix(
                X, mu, gamma, L, log_det_Sigma, z_j, Sigma_inv_gamma
            )
            log_p = np.log(np.maximum(p_j, 1e-300))
            log_tau_unnorm = log_p[None, :] + log_phi  # (n, K)
            log_norm = sp_logsumexp(log_tau_unnorm, axis=1)  # (n,)
            log_tau = log_tau_unnorm - log_norm[:, None]      # (n, K)
            tau = np.exp(log_tau)                              # (n, K)

            # ----------------------------------------------------------
            # M-step weights
            # ----------------------------------------------------------
            p_j = tau.mean(axis=0)           # (K,)
            p_j = np.maximum(p_j, 0.0)
            p_j /= p_j.sum()

            # ----------------------------------------------------------
            # Mixing moments per observation
            # ----------------------------------------------------------
            a_i = tau @ z_j           # E[Z | x_i]   (n,)
            b_i = tau @ (1.0 / z_j)  # E[1/Z | x_i] (n,)

            # ----------------------------------------------------------
            # M-step structural + determinant normalisation
            # ----------------------------------------------------------
            mu, gamma, Sigma = self._structural_update(X, a_i, b_i)
            Sigma, gamma, s = self._determinant_normalize(Sigma, gamma, c0)

            # Remap support points to account for Z_new = Z_old / s
            z_j = z_j / s

            # ----------------------------------------------------------
            # Convergence check via log-likelihood
            # ----------------------------------------------------------
            L2 = np.linalg.cholesky(Sigma)
            log_det2 = 2.0 * np.sum(np.log(np.diag(L2)))
            Sigma_inv_g2 = np.linalg.solve(Sigma, gamma)
            log_phi2 = self._log_phi_matrix(
                X, mu, gamma, L2, log_det2, z_j, Sigma_inv_g2
            )
            log_p2 = np.log(np.maximum(p_j, 1e-300))
            log_lik = float(np.sum(sp_logsumexp(log_p2[None, :] + log_phi2, axis=1)))

            if abs(log_lik - prev_loglik) < tol * max(1.0, abs(prev_loglik)):
                break
            prev_loglik = log_lik

        self.mu = mu
        self.gamma = gamma
        self.Sigma = Sigma
        self.z_j = z_j
        self.p_j = p_j

        m_hat = float(p_j @ z_j)
        self.m = m_hat
        self.var_Z = float(p_j @ (z_j - m_hat) ** 2)
        self.train_loglik = float(np.sum(self.predict_log_density(X)))
        self.is_fitted = True

    def predict_log_density(self, X: np.ndarray) -> np.ndarray:
        """Log density at each row of X via logsumexp over support points."""
        X = np.atleast_2d(X)
        L = np.linalg.cholesky(self.Sigma)
        log_det_Sigma = 2.0 * np.sum(np.log(np.diag(L)))
        Sigma_inv_gamma = np.linalg.solve(self.Sigma, self.gamma)

        log_phi = self._log_phi_matrix(
            X, self.mu, self.gamma, L, log_det_Sigma, self.z_j, Sigma_inv_gamma
        )
        log_p = np.log(np.maximum(self.p_j, 1e-300))
        return sp_logsumexp(log_p[None, :] + log_phi, axis=1)  # (n,)

    def effective_support(self, threshold: float = 1e-3) -> np.ndarray:
        """Return support points z_j with p_j > threshold."""
        mask = self.p_j > threshold
        return self.z_j[mask]
