"""Multivariate Gaussian MLE benchmark utilities."""

import numpy as np
import scipy.stats


def fit_gaussian(X: np.ndarray) -> dict:
    """Fit MLE multivariate (or univariate) Gaussian to data.

    Parameters
    ----------
    X : (n, d) or (n,) array of observations.

    Returns
    -------
    dict with keys:
        'mu'             : (d,) mean vector (or scalar for d=1)
        'Sigma'          : (d, d) covariance matrix (or scalar for d=1)
        'log_likelihood' : total log-likelihood
        'n_params'       : number of free parameters  d + d*(d+1)//2
    """
    X = X.reshape(-1, 1) if X.ndim == 1 else X
    n, d = X.shape

    mu = X.mean(axis=0)
    Sigma = np.cov(X.T, bias=True)  # MLE uses 1/n

    if d == 1:
        Sigma = float(Sigma)
        log_lik = float(np.sum(scipy.stats.norm.logpdf(X[:, 0], loc=mu[0], scale=np.sqrt(Sigma))))
    else:
        log_lik = float(np.sum(gaussian_log_density(X, mu, Sigma)))

    n_params = d + d * (d + 1) // 2

    return {
        "mu": mu,
        "Sigma": Sigma,
        "log_likelihood": log_lik,
        "n_params": n_params,
    }


def gaussian_log_density(
    x: np.ndarray,
    mu: np.ndarray,
    Sigma: np.ndarray,
) -> np.ndarray:
    """Vectorized log density of N(mu, Sigma) at each row of x.

    Parameters
    ----------
    x     : (n, d) array of observations.
    mu    : (d,) mean vector.
    Sigma : (d, d) covariance matrix.

    Returns
    -------
    (n,) array of log densities.
    """
    x = np.asarray(x)
    x = x.reshape(-1, 1) if x.ndim == 1 else x
    n, d = x.shape
    mu = np.asarray(mu).ravel()

    if d == 1:
        sigma = float(Sigma) if np.ndim(Sigma) == 0 else float(np.asarray(Sigma).ravel()[0])
        return scipy.stats.norm.logpdf(x[:, 0], loc=mu[0], scale=np.sqrt(sigma))

    Sigma = np.atleast_2d(Sigma)
    L = np.linalg.cholesky(Sigma)
    log_det = 2.0 * np.sum(np.log(np.diag(L)))
    diff = x - mu  # (n, d)
    sol = np.linalg.solve(L, diff.T)  # (d, n)
    maha2 = np.sum(sol ** 2, axis=0)  # (n,)
    return -0.5 * (d * np.log(2.0 * np.pi) + log_det + maha2)


def gaussian_cdf_1d(
    x: np.ndarray,
    mu: float,
    sigma2: float,
) -> np.ndarray:
    """CDF of N(mu, sigma2) at each point in x.

    Parameters
    ----------
    x      : array of evaluation points.
    mu     : mean.
    sigma2 : variance.

    Returns
    -------
    Array of CDF values.
    """
    return scipy.stats.norm.cdf(x, loc=mu, scale=np.sqrt(sigma2))
