import math

import numpy as np


def circular_block_bootstrap(
    data: np.ndarray,
    block_length: int,
    n_bootstrap: int,
    seed: int = 42,
) -> np.ndarray:
    """Circular block bootstrap for time-series data.

    Blocks can start at any position in {0, ..., n-1}.  When a block extends
    beyond the end of *data* it wraps around to the beginning (circular
    indexing), so every observation has equal probability of appearing in any
    position of any block.

    Parameters
    ----------
    data:
        1-D array of observations (length n).
    block_length:
        Length of each contiguous block.
    n_bootstrap:
        Number of bootstrap resamples to generate.
    seed:
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        Shape (n_bootstrap, n).  Row i is the i-th bootstrap resample of
        *data*, constructed by concatenating randomly chosen blocks and
        truncating to exactly n observations.
    """
    rng = np.random.default_rng(seed)
    n = len(data)
    n_blocks = math.ceil(n / block_length)

    # Starting indices: shape (n_bootstrap, n_blocks)
    starts = rng.integers(0, n, size=(n_bootstrap, n_blocks))

    # Within-block offsets: shape (block_length,)
    offsets = np.arange(block_length)

    # Absolute indices with circular wrap: (n_bootstrap, n_blocks, block_length)
    indices = (starts[:, :, np.newaxis] + offsets[np.newaxis, np.newaxis, :]) % n

    # Flatten blocks and truncate to n: (n_bootstrap, n)
    indices = indices.reshape(n_bootstrap, -1)[:, :n]

    return data[indices]


def bootstrap_mean_ci(
    data: np.ndarray,
    block_length: int = 5,
    n_bootstrap: int = 4000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple:
    """Percentile confidence interval for the mean via circular block bootstrap.

    Parameters
    ----------
    data:
        1-D array of observations.
    block_length:
        Block length passed to :func:`circular_block_bootstrap`.
    n_bootstrap:
        Number of bootstrap resamples.
    alpha:
        Significance level.  The CI covers the central ``(1 - alpha)``
        probability mass.
    seed:
        Random seed.

    Returns
    -------
    tuple[float, float]
        ``(lower, upper)`` endpoints of the ``(1 - alpha)`` percentile CI
        for the population mean of *data*.
    """
    resamples = circular_block_bootstrap(data, block_length, n_bootstrap, seed)
    means = resamples.mean(axis=1)
    lower = float(np.percentile(means, 100.0 * alpha / 2.0))
    upper = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return lower, upper


def build_ambiguity_set(
    best_model: str,
    model_log_scores: dict,
    block_length: int = 5,
    n_bootstrap: int = 4000,
    alpha: float = 0.05,
    seed: int = 42,
) -> list:
    """Construct an ambiguity set of statistically indistinguishable models.

    For each candidate model k other than *best_model*, the per-period
    log-score difference

        d_{k,t} = log_score_best_t - log_score_k_t

    is computed.  A ``(1 - alpha)`` bootstrap CI for the mean of d_{k,t} is
    built using :func:`bootstrap_mean_ci`.  Model k is retained in the
    ambiguity set if and only if the CI contains 0 (i.e. the null hypothesis
    that the two models have equal expected log-score cannot be rejected at
    level *alpha*).  The best model is always retained.

    Parameters
    ----------
    best_model:
        Name of the reference (best-performing) model.
    model_log_scores:
        Dict mapping model name -> 1-D array of per-period log-score values.
        All arrays must have the same length.
    block_length:
        Block length for the circular block bootstrap.
    n_bootstrap:
        Number of bootstrap resamples.
    alpha:
        Significance level for the CI test.
    seed:
        Random seed.

    Returns
    -------
    list[str]
        Names of models retained in the ambiguity set, always including
        *best_model*.
    """
    best_scores = np.asarray(model_log_scores[best_model])
    retained = [best_model]

    for model_name, scores in model_log_scores.items():
        if model_name == best_model:
            continue
        d_k = best_scores - np.asarray(scores)
        lower, upper = bootstrap_mean_ci(d_k, block_length, n_bootstrap, alpha, seed)
        if lower <= 0.0 <= upper:
            retained.append(model_name)

    return retained
