"""Base class for Normal Mean-Variance Mixture (NMVM) models.

Model: X | Z ~ N(mu + Z*gamma, Z*Sigma),  Z ~ F (mixing distribution).
"""

from __future__ import annotations

import numpy as np
from abc import ABC, abstractmethod

from src.nmvm.gaussian import gaussian_log_density


class NMVMBase(ABC):
    """Abstract base class for NMVM models.

    Attributes
    ----------
    name        : model identifier string.
    mu          : (d,) location parameter.
    gamma       : (d,) skewness parameter.
    Sigma       : (d, d) normalized scatter matrix (det = c0).
    m           : mixing mean E[Z].
    var_Z       : mixing variance Var[Z].
    train_loglik: training log-likelihood (set after fit).
    n_params    : number of free model parameters.
    is_fitted   : whether fit() has been called.
    d           : observation dimension (set after fit).
    n_train     : number of training observations.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.mu: np.ndarray | None = None
        self.gamma: np.ndarray | None = None
        self.Sigma: np.ndarray | None = None
        self.m: float | None = None
        self.var_Z: float | None = None
        self.train_loglik: float | None = None
        self.n_params: int | None = None
        self.is_fitted: bool = False
        self.d: int | None = None
        self.n_train: int | None = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _determinant_normalize(
        self,
        Sigma_tilde: np.ndarray,
        gamma_tilde: np.ndarray,
        c0: float,
    ) -> tuple:
        """Normalize Sigma_tilde so that det(Sigma) = c0.

        Computes s = (c0 / det(Sigma_tilde))^{1/d}, then:
            Sigma = s * Sigma_tilde
            gamma = s * gamma_tilde

        Parameters
        ----------
        Sigma_tilde : (d, d) unnormalized scatter matrix.
        gamma_tilde : (d,) unnormalized skewness.
        c0          : target determinant value.

        Returns
        -------
        (Sigma, gamma, s)
        """
        d = Sigma_tilde.shape[0]
        sign, log_det = np.linalg.slogdet(Sigma_tilde)
        s = (c0 / np.exp(log_det)) ** (1.0 / d)
        Sigma = s * Sigma_tilde
        gamma = s * gamma_tilde
        return Sigma, gamma, s

    def _structural_update(
        self,
        X: np.ndarray,
        a_i: np.ndarray,
        b_i: np.ndarray,
    ) -> tuple:
        """EM M-step update for (mu, gamma, Sigma) given mixing weights.

        Solves the first-order conditions from maximizing:
            E[log p(X | Z, theta)] = -0.5 * sum_i [b_i*||x_i-mu||^2_Sigma
                                      - 2*(x_i-mu)^T Sigma^{-1} gamma
                                      + a_i*||gamma||^2_Sigma]

        System (Sigma cancels):
            B1*mu + n*gamma = T   (T = sum_i b_i * x_i)
            n*mu + A1*gamma = S   (S = sum_i x_i)

        Parameters
        ----------
        X   : (n, d) observations.
        a_i : (n,) posterior E[Z_i | x_i].
        b_i : (n,) posterior E[Z_i^{-1} | x_i].

        Returns
        -------
        (mu_hat, gamma_hat, Sigma_hat)
        """
        n, d = X.shape
        A1 = float(np.sum(a_i))
        B1 = float(np.sum(b_i))
        S = np.sum(X, axis=0)                    # (d,)
        T = np.sum(b_i[:, None] * X, axis=0)    # (d,)

        denom = A1 * B1 - n ** 2
        mu_hat = (A1 * T - n * S) / denom
        gamma_hat = (B1 * S - n * T) / denom

        r_i = X - mu_hat  # (n, d)
        Sigma_hat = (
            np.einsum("i,ij,ik->jk", b_i, r_i, r_i)
            - np.outer(np.sum(r_i, axis=0), gamma_hat)
            - np.outer(gamma_hat, np.sum(r_i, axis=0))
            + A1 * np.outer(gamma_hat, gamma_hat)
        ) / n

        return mu_hat, gamma_hat, Sigma_hat

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def fit(
        self,
        X: np.ndarray,
        c0: float = 1.0,
        max_iter: int = 300,
        tol: float = 1e-6,
    ) -> None:
        """Fit model parameters to data X via EM/ECM."""

    @abstractmethod
    def predict_log_density(self, X: np.ndarray) -> np.ndarray:
        """Return log density at each row of X."""

    # ------------------------------------------------------------------
    # Scoring utilities
    # ------------------------------------------------------------------

    def training_log_score(self, X: np.ndarray) -> float:
        """Mean log density on training data."""
        return float(np.mean(self.predict_log_density(X)))

    def holdout_log_score(self, X_holdout: np.ndarray) -> float:
        """Mean log density on held-out data."""
        return float(np.mean(self.predict_log_density(X_holdout)))

    def compute_aic(self) -> float:
        """AIC = -2 * train_loglik + 2 * n_params."""
        return -2.0 * self.train_loglik + 2.0 * self.n_params

    def compute_bic(self) -> float:
        """BIC = -2 * train_loglik + log(n_train) * n_params."""
        return -2.0 * self.train_loglik + np.log(self.n_train) * self.n_params
