# NMVM Experiments

A research codebase for **Normal Mean-Variance Mixture (NMVM)** models applied to financial return data.

## Overview

NMVM models represent financial returns as:

```
X = mu + beta * W + sqrt(W) * epsilon,   epsilon ~ N(0, Sigma)
```

where `W` is a positive mixing variable drawn from a mixing distribution (e.g. Generalised Inverse Gaussian, Inverse Gaussian, Gamma). This family nests the Normal-Inverse Gaussian (NIG), Variance-Gamma (VG), Hyperbolic, and Student-t distributions, providing heavy tails and skewness that better capture empirical features of financial returns than the Gaussian model.

Parameters are estimated via **EM/ECM algorithms** with a **determinant normalisation** constraint `|Sigma| = |S_n|` (sample covariance determinant) to ensure identifiability of the scale matrix in the multivariate setting.

---

## Experiments

### Experiment 1 — Marginal Univariate Fit (`exp/exp1_marginal.py`)

Fits a suite of univariate NMVM models (NIG, VG, Hyperbolic, Student-t) and a Gaussian baseline to the daily log-returns of four large-cap equities (AAPL, AMZN, GOOGL, MSFT). Evaluation uses:

- Log-score on a held-out test set
- AIC / BIC on the training set
- KS distance to the fitted CDF
- Left/right tail quantile errors at the 1%, 2.5%, and 5% levels

Results are written to `results/`.

### Experiment 2 — 30-Dimensional Multivariate Forecasting (`exp/exp2_multivariate.py`)

Fits multivariate NMVM models to 30 Dow-Jones-universe stocks (2020–2026). One-step-ahead rolling forecasts are generated over a 483-day test window. Performance is measured by:

- Mean log-score on the multivariate density
- Portfolio Value-at-Risk (VaR) and Expected Shortfall (ES) coverage

Results are written to `results/`.

### Experiment 3 — CPT Portfolio Optimisation (`exp/exp3_portfolio.py`)

Uses the fitted multivariate NMVM models as scenario generators for a **Cumulative Prospect Theory (CPT)** portfolio optimisation. An ambiguity set is constructed via circular block bootstrap to account for model uncertainty. The experiment reports:

- In-sample and out-of-sample Sharpe ratios
- CPT certainty-equivalent values
- Portfolio weight trajectories

Results are written to `results/`.

---

## Project Structure

```
.
├── data/
│   ├── download.py          # Price download and return computation helpers
│   └── __init__.py
├── exp/
│   ├── exp1_marginal.py
│   ├── exp2_multivariate.py
│   └── exp3_portfolio.py
├── results/
│   └── RESULTS.md           # Human-readable summary of experiment outcomes
├── src/
│   ├── diagnostics.py       # Log-score, KS, AIC/BIC, tail quantile helpers
│   ├── distributions/       # Univariate NMVM distribution implementations
│   ├── nmvm/                # EM/ECM model fitting (univariate & multivariate)
│   └── portfolio/
│       └── bootstrap.py     # Circular block bootstrap & ambiguity-set construction
└── tests/
```

---

## Installation

```bash
pip install -r requirements.txt
```

Key dependencies: `numpy`, `scipy`, `pandas`, `yfinance`, `matplotlib`.

---

## Usage

Run each experiment from the repository root:

```bash
# Experiment 1 — univariate marginal fit
python exp/exp1_marginal.py

# Experiment 2 — 30-D multivariate forecasting
python exp/exp2_multivariate.py

# Experiment 3 — CPT portfolio optimisation
python exp/exp3_portfolio.py
```

Downloaded price data is cached as Parquet files under `data/` so subsequent runs skip the network requests.

---

## Results

See [`results/RESULTS.md`](results/RESULTS.md) for a narrative summary of all experiment outcomes, tables, and figures.
