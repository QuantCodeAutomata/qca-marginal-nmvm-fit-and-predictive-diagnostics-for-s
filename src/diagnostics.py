import numpy as np
import pandas as pd
import scipy.stats


def log_score(log_densities: np.ndarray) -> float:
    """Return the mean log-predictive density (log-score).

    Parameters
    ----------
    log_densities:
        Array of log p(x_t | model) evaluated at each holdout observation.

    Returns
    -------
    float
        Mean log-density.
    """
    return float(np.mean(log_densities))


def ks_distance(samples: np.ndarray, cdf_func: callable) -> float:
    """Compute the one-sample Kolmogorov-Smirnov statistic.

    Measures the maximum absolute difference between the empirical CDF of
    *samples* and the theoretical CDF given by *cdf_func*.

    Parameters
    ----------
    samples:
        Observed data points.
    cdf_func:
        Callable F(x) returning the fitted CDF evaluated at x.

    Returns
    -------
    float
        KS statistic D = sup_x |F_n(x) - F(x)|.
    """
    result = scipy.stats.ks_1samp(samples, cdf_func)
    return float(result.statistic)


def tail_quantile_errors(
    samples: np.ndarray,
    ppf_func: callable,
    probs: np.ndarray = None,
) -> dict:
    """Compute quantile errors between empirical and fitted distributions.

    For each probability level p in *probs*, the empirical quantile is
    compared against the quantile predicted by the fitted model
    (``ppf_func(p)``).

    Parameters
    ----------
    samples:
        Observed data points.
    ppf_func:
        Percent-point function (inverse CDF) of the fitted model.
    probs:
        Probability levels to evaluate. Defaults to
        [0.01, 0.025, 0.05, 0.95, 0.975, 0.99].

    Returns
    -------
    dict with keys:
        'probs'      : np.ndarray of probability levels
        'empirical_q': np.ndarray of empirical quantiles
        'fitted_q'   : np.ndarray of model quantiles
        'errors'     : np.ndarray of empirical_q - fitted_q
    """
    if probs is None:
        probs = np.array([0.01, 0.025, 0.05, 0.95, 0.975, 0.99])
    probs = np.asarray(probs)
    empirical_q = np.quantile(samples, probs)
    fitted_q = np.array([ppf_func(p) for p in probs])
    errors = empirical_q - fitted_q
    return {
        "probs": probs,
        "empirical_q": empirical_q,
        "fitted_q": fitted_q,
        "errors": errors,
    }


def aic(log_likelihood: float, n_params: int) -> float:
    """Akaike Information Criterion.

    Parameters
    ----------
    log_likelihood:
        Maximised log-likelihood of the fitted model.
    n_params:
        Number of free parameters.

    Returns
    -------
    float
        AIC = -2 * log_likelihood + 2 * n_params.
    """
    return -2.0 * log_likelihood + 2.0 * n_params


def bic(log_likelihood: float, n_params: int, n_obs: int) -> float:
    """Bayesian Information Criterion.

    Parameters
    ----------
    log_likelihood:
        Maximised log-likelihood of the fitted model.
    n_params:
        Number of free parameters.
    n_obs:
        Number of observations used for fitting.

    Returns
    -------
    float
        BIC = -2 * log_likelihood + n_params * log(n_obs).
    """
    return -2.0 * log_likelihood + n_params * np.log(n_obs)


def compute_model_diagnostics(
    model_name: str,
    train_loglik: float,
    holdout_log_densities: np.ndarray,
    n_params: int,
    n_train: int,
    holdout_samples: np.ndarray,
    cdf_func: callable = None,
) -> dict:
    """Compute a full suite of diagnostics for a fitted model.

    Parameters
    ----------
    model_name:
        Human-readable name for the model (used as a label in the output).
    train_loglik:
        Total log-likelihood on the training set (used for AIC/BIC).
    holdout_log_densities:
        Per-observation log p(x_t | model) on the test/holdout set.
    n_params:
        Number of free parameters in the model.
    n_train:
        Number of training observations (for BIC).
    holdout_samples:
        Raw holdout observations (for KS and quantile diagnostics).
    cdf_func:
        Optional fitted CDF callable; required for KS distance and quantile
        errors.  When *None* those diagnostics are omitted.

    Returns
    -------
    dict with keys:
        'model'         : str
        'log_score'     : float — mean holdout log-density
        'aic'           : float
        'bic'           : float
        'ks_distance'   : float or None
        'quantile_errors': dict or None — output of tail_quantile_errors
    """
    diagnostics = {
        "model": model_name,
        "log_score": log_score(holdout_log_densities),
        "aic": aic(train_loglik, n_params),
        "bic": bic(train_loglik, n_params, n_train),
        "ks_distance": None,
        "quantile_errors": None,
    }
    if cdf_func is not None:
        diagnostics["ks_distance"] = ks_distance(holdout_samples, cdf_func)
        diagnostics["quantile_errors"] = tail_quantile_errors(
            holdout_samples, cdf_func
        )
    return diagnostics
