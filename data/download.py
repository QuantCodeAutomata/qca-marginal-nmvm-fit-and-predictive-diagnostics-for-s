import os

import numpy as np
import pandas as pd
import yfinance as yf

EXP1_TICKERS = ["AAPL", "AMZN", "GOOGL", "MSFT"]

EXP2_TICKERS = [
    "MMM", "AXP", "AMGN", "AMZN", "AAPL", "BA", "CAT", "CVX", "CSCO", "KO",
    "DIS", "GS", "HD", "HON", "IBM", "JNJ", "JPM", "MCD", "MRK", "MSFT",
    "NKE", "NVDA", "PG", "CRM", "SHW", "TRV", "UNH", "VZ", "V", "WMT",
]

_DATA_DIR = os.path.dirname(os.path.abspath(__file__))


def download_prices(tickers: list, start: str, end: str) -> pd.DataFrame:
    """Download adjusted close prices for *tickers* over [start, end).

    Parameters
    ----------
    tickers:
        List of ticker symbols.
    start, end:
        ISO-format date strings passed directly to yfinance.

    Returns
    -------
    pd.DataFrame
        Adjusted close prices with a DatetimeIndex and one column per ticker.
    """
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        # yfinance returns flat columns when only one ticker is fetched
        prices = raw[["Close"]]
        prices.columns = tickers
    prices.index = pd.to_datetime(prices.index)
    # Guarantee column order matches the requested ticker list
    prices = prices.reindex(columns=tickers)
    return prices


def compute_log_returns(prices: pd.DataFrame, scale: float = 100.0) -> pd.DataFrame:
    """Compute scaled log returns r_t = scale * [log(P_t) - log(P_{t-1})].

    The first row (which is NaN by construction) is dropped.

    Parameters
    ----------
    prices:
        DataFrame of prices (DatetimeIndex, one column per asset).
    scale:
        Multiplicative factor; 100.0 converts to percentage returns.

    Returns
    -------
    pd.DataFrame
        Log returns of the same shape minus one row.
    """
    log_returns = scale * (np.log(prices) - np.log(prices.shift(1)))
    return log_returns.iloc[1:]


def get_train_test_split(returns: pd.DataFrame, n_train: int = 1127) -> tuple:
    """Split *returns* chronologically into training and test sets.

    Parameters
    ----------
    returns:
        Full returns DataFrame sorted by date.
    n_train:
        Number of rows allocated to the training set.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (train_df, test_df)
    """
    train_df = returns.iloc[:n_train]
    test_df = returns.iloc[n_train:]
    return train_df, test_df


def load_exp1_data() -> dict:
    """Load Experiment 1 data: AAPL, AMZN, GOOGL, MSFT log returns.

    Downloads adjusted close prices from yfinance (2020-01-02 to 2026-06-01),
    computes log returns scaled to percentage units, aligns on common trading
    dates by dropping any row with a missing value, and splits into
    1127 training and 483 test observations.

    Returns are cached to ``data/exp1_returns.parquet`` after the first
    download; subsequent calls load directly from disk.

    Returns
    -------
    dict with keys:
        'train' : pd.DataFrame of shape (1127, 4)
        'test'  : pd.DataFrame of shape (483, 4)
    """
    cache_path = os.path.join(_DATA_DIR, "exp1_returns.parquet")
    if os.path.exists(cache_path):
        returns = pd.read_parquet(cache_path)
    else:
        prices = download_prices(EXP1_TICKERS, start="2020-01-02", end="2026-06-01")
        returns = compute_log_returns(prices)
        returns = returns.dropna()
        returns.to_parquet(cache_path)

    train_df, test_df = get_train_test_split(returns, n_train=1127)
    return {"train": train_df, "test": test_df}


def load_exp2_data() -> dict:
    """Load Experiment 2 data: 30 Dow-Jones-universe stocks log returns.

    Downloads adjusted close prices from yfinance (2020-01-02 to 2026-06-01),
    computes log returns scaled to percentage units, aligns all 30 series on
    common trading dates, and splits into 1127 training and 483 test
    observations.

    Returns are cached to ``data/exp2_returns.parquet`` after the first
    download; subsequent calls load directly from disk.

    Returns
    -------
    dict with keys:
        'train'    : np.ndarray of shape (1127, 30)
        'test'     : np.ndarray of shape (483, 30)
        'tickers'  : list of 30 ticker strings (column order)
        'train_df' : pd.DataFrame of shape (1127, 30)
        'test_df'  : pd.DataFrame of shape (483, 30)
    """
    cache_path = os.path.join(_DATA_DIR, "exp2_returns.parquet")
    if os.path.exists(cache_path):
        returns = pd.read_parquet(cache_path)
    else:
        prices = download_prices(EXP2_TICKERS, start="2020-01-02", end="2026-06-01")
        returns = compute_log_returns(prices)
        returns = returns.dropna()
        returns.to_parquet(cache_path)

    train_df, test_df = get_train_test_split(returns, n_train=1127)
    tickers = list(returns.columns)
    return {
        "train": train_df.to_numpy(),
        "test": test_df.to_numpy(),
        "tickers": tickers,
        "train_df": train_df,
        "test_df": test_df,
    }
