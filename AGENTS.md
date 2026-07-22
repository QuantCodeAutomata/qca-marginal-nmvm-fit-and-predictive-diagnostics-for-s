# Repository Knowledge — NMVM Experiments

Persistent notes for AI agents working in this repository.

---

## Repository Structure

```
.
├── data/
│   ├── download.py          # Price download, log-return computation, caching
│   └── __init__.py
├── exp/
│   ├── exp1_marginal.py     # Univariate NMVM fit (AAPL, AMZN, GOOGL, MSFT)
│   ├── exp2_multivariate.py # 30-D multivariate rolling forecast
│   └── exp3_portfolio.py    # CPT portfolio optimisation with ambiguity sets
├── results/
│   └── RESULTS.md           # Written summary of all results; tracked by git
├── src/
│   ├── diagnostics.py       # Model selection and evaluation utilities
│   ├── distributions/       # Univariate parametric distribution classes
│   ├── nmvm/                # EM/ECM fitting routines (univariate & multivariate)
│   └── portfolio/
│       └── bootstrap.py     # Circular block bootstrap and ambiguity-set builder
└── tests/
```

---

## NMVM Models

- All models follow the **Normal Mean-Variance Mixture** representation:
  `X = mu + beta * W + sqrt(W) * eps`, `eps ~ N(0, Sigma)`.
- Fitting uses **EM or ECM algorithms**; the E-step computes conditional moments
  of the mixing variable `W | X`.
- **Determinant normalisation**: the scale matrix `Sigma` is always constrained
  so that `|Sigma| = |S_n|` (the determinant of the sample covariance matrix).
  This pins the overall scale of `Sigma` and makes `Sigma` identifiable
  separately from the mixing-variable variance.

---

## GIG / Bessel Function Numerics

- The Generalised Inverse Gaussian (GIG) distribution's E-step requires ratios
  of modified Bessel functions of the second kind.
- Use **`scipy.special.kve(nu, x)`** (exponentially scaled) rather than
  `scipy.special.kv` to avoid underflow for large arguments.
- Ratios such as `K_{nu+1}(x) / K_nu(x)` should always be computed as
  `kve(nu+1, x) / kve(nu, x)` to maintain numerical stability.
- `log_kv(nu, x) = log(kve(nu, x)) - x` gives `log K_nu(x)` stably for
  large x (cancels exponential scaling factor).

---

## src/distributions/gig.py

Key functions:
- `log_kve`, `log_kv`, `bessel_ratio` — stable Bessel-K helpers.
- `gig_moments(lam, chi, psi)` — E[Z], E[Z⁻¹], Var[Z] via Bessel ratios.
- `gig_posterior_moments(lam, chi, psi, delta_i, q, d)` — (a_i, b_i, c_i)
  arrays for EM E-step; posterior is GIG(lam−d/2, chi+delta_i, psi+q).
  Uses InvGamma closed-form when `psi_post < 1e-8` to avoid Bessel overflow.
- `log_gig_density` — normalised log-density (integrates to 1).
- M-step optimisers: `fit_gig_mstep`, `fit_inv_gaussian_mstep`,
  `fit_gamma_mstep`, `fit_inv_gamma_mstep`, `fit_lognormal_mstep`.
- `fit_inv_gamma_mstep` has `alpha_max=50.0` to prevent divergence when data
  is misspecified for InvGamma mixing.

---

## src/nmvm/base.py — NMVMBase

- Abstract class with `fit()` and `predict_log_density()` as abstract methods.
- `_structural_update(X, a_i, b_i)` solves the 2×2 linear system for (mu, gamma):
  `B1*mu + n*gamma = T`, `n*mu + A1*gamma = S`, with denom = A1*B1 − n².
- `_determinant_normalize(Sigma_tilde, gamma_tilde, c0)` normalises so
  `det(Sigma) = c0`; returns scale `s` for adjusting mixing parameters.
- `compute_aic()`, `compute_bic()`, `training_log_score()`, `holdout_log_score()`.

---

## src/nmvm/parametric.py — Parametric Models

### ghyp_log_density_nd (key formula)
```
log f(x_i) = −d/2·log(2π) − ½·log|Σ|
             + λ/2·(log ψ − log χ) − log K_λ(√(χψ))   [log_norm, NO −log 2]
             + ν/2·(log(χ+δᵢ) − log(ψ+q))
             + log K_ν(√((χ+δᵢ)(ψ+q)))
             + (xᵢ−μ)ᵀ Σ⁻¹ γ
```
where ν = λ − d/2. The −log(2) from C_GIG cancels the +log(2) from the
integral, so the final formula has no standalone log(2) term.

**InvGamma limit** (ψ ≤ 1e-8, λ = −α < 0):
  - `log_norm = α·log(χ/2) + log(2) − Γ(α)` (stable closed form).
  - When ψ+q ≤ 1e-10, fall back to multivariate-t formula directly.

**Gamma limit** (χ → 0, λ = k > 0): use `chi=1e-10`.
**InvGaussian** (λ = −0.5 fixed): optimise χ, ψ only.

### EM scale adjustment after determinant normalisation
After `_determinant_normalize` returns `s`:
  - `chi /= s`, `psi *= s` (GIG-type models)
  - `a_bar = mean(a_i) / s`, `b_bar = mean(b_i) * s`, `c_bar = mean(c_i) − log(s)`

### n_params convention
  - Structural params: `2d + d(d+1)/2 − 1` (d for μ, d for γ, d(d+1)/2−1 for Σ).
  - GIG: +3; InvGaussian/InvGamma/Gamma/Lognormal: +2; Exponential: +1.

### LognormalNMVMModel
  - Gauss-Hermite quadrature E-step: z_k = exp(η + √(2τ²)·t_k).
  - Density: `log f = −½ log π + logsumexp(log w_k + log φ_d(...))`.
  - E[log² Z] = `d_bar` needed for M-step (tau²= d_bar − c_bar²).

---

## src/nmvm/npmle.py — NPMLE Model

- K=45 support points z_j log-spaced on [0.025, 16].
- **Vectorised E-step**: (n, K) matrix computed as
  `log_phi_ij = C − d/2·log(z_j) − δᵢ/(2·z_j) − q·z_j/2 + dot_i`
  where `δᵢ = (xᵢ−μ)ᵀΣ⁻¹(xᵢ−μ)`, `dot_i = (xᵢ−μ)ᵀΣ⁻¹γ`.
- After determinant normalisation, remap `z_j ← z_j / s`.
- `effective_support(threshold=1e-3)` returns points with p_j > threshold.
- n_params = 2d + d(d+1)/2 − 1 + (K−1).

---

## Data

- **Source**: `yfinance` (`pip install yfinance`).  Adjusted close prices are
  downloaded with `auto_adjust=True`.
- Equity historical data is **not** fetched from the massive API (it does not
  support equity OHLCV well); the `MASSIVE_TOKEN` env var is reserved for
  other potential data sources.
- **Log returns** are computed as `r_t = 100 * [log(P_t) - log(P_{t-1})]`
  (percentage units).
- **Caching**: downloaded returns are saved as Parquet files
  (`data/exp1_returns.parquet`, `data/exp2_returns.parquet`).  Subsequent
  runs load from cache automatically.
- **Train/test split**: 1127 training observations, 483 test observations
  (chronological, no shuffling).

---

## Experiments

| Script | Data | Task |
|---|---|---|
| `exp/exp1_marginal.py` | AAPL, AMZN, GOOGL, MSFT (2020-01-02 – 2026-06-01) | Univariate NMVM fit & diagnostics |
| `exp/exp2_multivariate.py` | 30 DJ-universe stocks (same window) | Multivariate rolling forecast |
| `exp/exp3_portfolio.py` | Same 30 stocks | CPT portfolio + ambiguity sets |

---

## Results

- Plots (`.png`) and tables (`.csv`) are **gitignored**; only `results/RESULTS.md` is tracked.
- All experiment scripts write their outputs to the `results/` directory.

---

## Key Implementation Notes

- `src/nmvm/` contains both univariate and multivariate model classes.
- `src/diagnostics.py` provides `log_score`, `ks_distance`,
  `tail_quantile_errors`, `aic`, `bic`, and `compute_model_diagnostics`.
- `src/portfolio/bootstrap.py` provides `circular_block_bootstrap`,
  `bootstrap_mean_ci`, and `build_ambiguity_set`.
- `src/portfolio/cpt.py` provides CPT portfolio utilities: `w_plus`,
  `w_minus`, `cpt_value(c, scenarios, r_f, r_0, ...)`, `compress_scenarios`,
  and `robust_cpt_value(c, scenarios_list, r_f, r_0, ...)`.
- Run experiments from the **repository root** so that relative paths
  (e.g. `data/exp1_returns.parquet`, `results/`) resolve correctly.

---

## Testing

The `tests/` directory contains five test modules (37 tests total, all passing):

| Module | What it tests |
|---|---|
| `tests/test_distributions.py` | GIG density, Bessel helpers, M-step optimisers |
| `tests/test_nmvm.py` | Gaussian MLE, all parametric/NPMLE NMVM models, structural update |
| `tests/test_diagnostics.py` | log_score, AIC, BIC, tail quantile errors, KS distance |
| `tests/test_bootstrap.py` | Circular bootstrap shape and CI, ambiguity-set inclusion/exclusion |
| `tests/test_portfolio.py` | CPT value, probability weighting, scenario compression, robust CPT |

**Critical gotchas discovered during testing:**

1. **1-D data shape for NMVM models**: `np.atleast_2d(array_of_shape_n)` returns
   shape `(1, n)`, NOT `(n, 1)`. All NMVM models expect `(n, d)` input. When
   testing with 1-D data, pass `X.reshape(-1, 1)` (shape `(n, 1)`).

2. **`np.where` NaN with non-integer powers**: `np.where(cond, a**p, b**p)`
   evaluates *both* branches for all elements before selecting. For `p < 1`
   (e.g. CPT alpha=0.88), raising a negative number to `p` yields NaN even in
   the branch that won't be selected. Fix: use non-negative bases in both
   branches — e.g. `np.where(x >= 0, x, 0.0) ** alpha` for the gains branch.

3. **Floating-point cumsum overflow**: `np.cumsum(np.ones(n)/n)[-1]` can be
   slightly larger than 1.0 (e.g. 1 + 1e-15). When used as a probability input
   to `w_plus`/`w_minus`, `(1 - cumsum[-1]) < 0` causes NaN via `p**delta`.
   Fix: `np.clip(p, 0.0, 1.0)` at the start of `w_plus` and `w_minus`.
