# Custom CPT implementation - Context7 found no library equivalent (paper methodology)
import numpy as np
from scipy.stats import norm
from scipy.stats.qmc import Sobol
from scipy.optimize import brentq
from typing import Tuple, List, Optional, Dict

# CPT parameters from paper
ALPHA_PLUS = 0.88
ALPHA_MINUS = 0.88
LAMBDA_L = 2.25
DELTA_PLUS = 0.61
DELTA_MINUS = 0.69


def w_plus(p: np.ndarray, delta: float = DELTA_PLUS) -> np.ndarray:
    """Prelec probability weighting function for gains."""
    # w+(p) = p^delta / (p^delta + (1-p)^delta)^(1/delta)
    pd = p ** delta
    return pd / (pd + (1 - p) ** delta) ** (1.0 / delta)


def w_minus(p: np.ndarray, delta: float = DELTA_MINUS) -> np.ndarray:
    """Prelec probability weighting function for losses."""
    pd = p ** delta
    return pd / (pd + (1 - p) ** delta) ** (1.0 / delta)


def cpt_value(c: np.ndarray, scenarios: np.ndarray = None,
               r_f: float = 0.0, r_0: float = 0.0,
               alpha_plus: float = ALPHA_PLUS, alpha_minus: float = ALPHA_MINUS,
               lambda_l: float = LAMBDA_L, delta_plus: float = DELTA_PLUS,
               delta_minus: float = DELTA_MINUS) -> float:
    """Compute CPT value of a discrete distribution with equal weights 1/M.

    Two calling conventions:
    1. cpt_value(y_array)             – pass outcomes directly as array y
    2. cpt_value(c, scenarios, r_f, r_0)  – compute y = (r_f - r_0) + c * scenarios

    Returns CPT value (scalar float).
    """
    if scenarios is not None:
        c_scalar = float(c)
        y = (r_f - r_0) + c_scalar * np.asarray(scenarios, dtype=float)
    else:
        y = np.asarray(c, dtype=float)

    M = len(y)
    y_sorted = np.sort(y)
    # k0_idx = number of loss outcomes (y < 0)
    k0_idx = int(np.searchsorted(y_sorted, 0.0, side='left'))

    val = 0.0

    # Gains contribution
    gains = y_sorted[k0_idx:]
    if len(gains) > 0:
        i_vals = np.arange(k0_idx + 1, M + 1)  # 1-indexed positions
        p_high = np.clip((M - i_vals + 1) / M, 0.0, 1.0)
        p_low = np.clip((M - i_vals) / M, 0.0, 1.0)
        pi_plus = w_plus(p_high, delta_plus) - np.where(p_low > 0, w_plus(p_low, delta_plus), 0.0)
        pi_plus = np.maximum(pi_plus, 0.0)
        val += float(np.sum(pi_plus * np.abs(gains) ** alpha_plus))

    # Losses contribution
    losses = y_sorted[:k0_idx]
    if len(losses) > 0:
        i_vals = np.arange(1, k0_idx + 1)  # 1-indexed
        p_high = np.clip(i_vals / M, 0.0, 1.0)
        p_low = np.clip((i_vals - 1) / M, 0.0, 1.0)
        pi_minus = w_minus(p_high, delta_minus) - np.where(p_low > 0, w_minus(p_low, delta_minus), 0.0)
        pi_minus = np.maximum(pi_minus, 0.0)
        neg_y = np.abs(losses)
        val -= float(lambda_l * np.sum(pi_minus * neg_y ** alpha_minus))

    return val


def robust_cpt_value(c: float, scenarios_list: list, r_f: float = 0.0,
                      r_0: float = 0.0) -> float:
    """Compute robust (min over models) CPT value at exposure c.

    scenarios_list: list of scenario arrays (one per model)
    Returns min over models of cpt_value.
    """
    vals = [cpt_value(c, sc, r_f=r_f, r_0=r_0) for sc in scenarios_list]
    return float(np.min(vals))


def cpt_derivative(c: float, scenarios: np.ndarray, r0: float,
                    alpha_plus: float = ALPHA_PLUS, alpha_minus: float = ALPHA_MINUS,
                    lambda_l: float = LAMBDA_L, delta_plus: float = DELTA_PLUS,
                    delta_minus: float = DELTA_MINUS) -> float:
    """Derivative of CPT value w.r.t. scalar exposure c.

    scenarios: array of M compressed projected excess return scenarios eta_s
    r0: daily reference-adjusted offset (r_f - r_0)
    Returns d/dc Gamma(c).
    """
    M = len(scenarios)
    y_s = r0 + c * scenarios
    y_sorted_idx = np.argsort(y_s)
    y_sorted = y_s[y_sorted_idx]
    eta_sorted = scenarios[y_sorted_idx]
    k0_idx = np.searchsorted(y_sorted, 0.0, side='left')

    deriv = 0.0

    # Gains derivative: d/dc [sum pi+ * y^alpha+] = sum pi+ * alpha+ * eta * y^(alpha+-1)
    gains_idx = np.arange(k0_idx, M)
    if len(gains_idx) > 0:
        i_vals = gains_idx + 1
        p_high = (M - i_vals + 1) / M
        p_low = np.maximum((M - i_vals) / M, 0.0)
        pi_plus = w_plus(np.maximum(p_high, 1e-15), delta_plus) - w_plus(np.maximum(p_low, 1e-15), delta_plus)
        pi_plus = np.maximum(pi_plus, 0.0)
        y_gains = y_sorted[k0_idx:]
        eta_gains = eta_sorted[k0_idx:]
        pos_mask = y_gains > 0
        if np.any(pos_mask):
            deriv += alpha_plus * np.sum(
                pi_plus[pos_mask] * eta_gains[pos_mask] * y_gains[pos_mask] ** (alpha_plus - 1)
            )

    # Losses derivative:
    #   d/dc [-lambda * pi^- * (-y)^alpha_-]
    #   = -lambda * pi^- * alpha_- * (-y)^(alpha_--1) * d(-y)/dc
    #   = -lambda * pi^- * alpha_- * (-y)^(alpha_--1) * (-eta)
    #   = lambda * pi^- * alpha_- * (-y)^(alpha_--1) * eta
    loss_idx = np.arange(0, k0_idx)
    if len(loss_idx) > 0:
        i_vals = loss_idx + 1
        p_high = i_vals / M
        p_low = (i_vals - 1) / M
        pi_minus = w_minus(p_high, delta_minus) - w_minus(np.maximum(p_low, 1e-15), delta_minus)
        pi_minus = np.maximum(pi_minus, 0.0)
        y_losses = y_sorted[:k0_idx]
        eta_losses = eta_sorted[:k0_idx]
        neg_y = -y_losses
        neg_mask = y_losses < 0
        if np.any(neg_mask):
            deriv += lambda_l * alpha_minus * np.sum(
                pi_minus[neg_mask] * eta_losses[neg_mask] * neg_y[neg_mask] ** (alpha_minus - 1)
            )

    return deriv


def compress_scenarios(scenarios: np.ndarray, M: int = 1024) -> np.ndarray:
    """Compress N scenarios to M equally-weighted scenarios by quantile averaging."""
    N = len(scenarios)
    sorted_s = np.sort(scenarios)
    block_size = N // M
    compressed = np.array([sorted_s[i * block_size:(i + 1) * block_size].mean()
                            for i in range(M)])
    return compressed


def generate_sobol_scenarios(n_sobol: int = 131072, seed: int = 42) -> np.ndarray:
    """Generate 2D scrambled Sobol sequence of size n_sobol x 2."""
    sobol = Sobol(d=2, scramble=True, seed=seed)
    m = int(np.log2(n_sobol))
    U = sobol.random_base2(m=m)  # shape (2^m, 2)
    return U


def _gig_ppf_fast(u: np.ndarray, lam: float, chi: float, psi: float,
                   n_grid: int = 8000) -> np.ndarray:
    """Fast GIG inverse-CDF via precomputed CDF grid + linear interpolation.

    Avoids the per-point numerical root-finding in scipy.stats.geninvgauss.ppf,
    which is prohibitively slow for N=131072 draws.

    Parameterisation: GIG(lambda, chi, psi) with density proportional to
        z^(lambda-1) exp(-0.5*(chi/z + psi*z)).
    scipy geninvgauss uses: p=lambda, b=sqrt(chi*psi), scale=sqrt(chi/psi).
    """
    from scipy.stats import geninvgauss
    b_gig = float(np.sqrt(max(chi * psi, 1e-30)))
    scale_gig = float(np.sqrt(max(chi / max(psi, 1e-30), 1e-30)))
    dist = geninvgauss(p=lam, b=b_gig, scale=scale_gig)

    # Build a z grid covering [1e-6, 99.999th percentile]
    z_lo = max(dist.ppf(1e-6), 1e-8)
    z_hi = dist.ppf(0.99999)
    z_grid = np.linspace(z_lo, z_hi, n_grid)
    cdf_grid = dist.cdf(z_grid)
    # Clamp u to safe range to avoid extrapolation artefacts
    u_safe = np.clip(u, cdf_grid[0], cdf_grid[-1])
    return np.interp(u_safe, cdf_grid, z_grid)


def model_scenarios(U: np.ndarray, model_params: dict, model_name: str,
                     a_k: float, b_k: float, s_k: float) -> np.ndarray:
    """Map Sobol uniform draws to model projected excess return scenarios eta_{k,s}.

    U: (N, 2) uniform draws
    model_params: dict with mixing law parameters
    Returns eta array of shape (N,).
    """
    from scipy.stats import norm, gamma as sp_gamma, invgamma, lognorm, invgauss

    U_z, U_n = U[:, 0], U[:, 1]
    N_draws = norm.ppf(U_n)  # standard normal

    name = model_name.lower()

    # Check invgaussian/inv_gaussian BEFORE gaussian to avoid 'gaussian' substring match
    if 'inv_gaussian' in name or 'invgaussian' in name:
        kappa = model_params.get('kappa', model_params.get('chi', 1.0))
        psi_p = model_params.get('psi', 1.0)
        m_ig = np.sqrt(kappa / psi_p)
        lam_ig = kappa
        Z = invgauss.ppf(U_z, mu=m_ig / lam_ig, scale=lam_ig)
    elif 'inv_gamma' in name or 'invgamma' in name:
        alpha = model_params['alpha']
        beta = model_params['beta']
        Z = invgamma.ppf(U_z, a=alpha, scale=beta)
    elif 'gaussian' in name:
        # For Gaussian: no Z mixing, Z=1
        Z = np.ones(len(U_z))
    elif 'gig' in name:
        lam = model_params['lam']
        chi = model_params['chi']
        psi = model_params['psi']
        # Fast grid-interpolation PPF (avoids per-point numerical root-finding)
        Z = _gig_ppf_fast(U_z, lam, chi, psi)
    elif 'gamma' in name and 'log' not in name:
        k = model_params['k']
        beta_p = model_params['beta']
        Z = sp_gamma.ppf(U_z, a=k, scale=1.0 / beta_p)
    elif 'exp' in name:
        beta_p = model_params['beta']
        Z = sp_gamma.ppf(U_z, a=1.0, scale=1.0 / beta_p)
    elif 'lognorm' in name or 'lognormal' in name:
        eta = model_params['eta']
        tau = model_params['tau']
        Z = lognorm.ppf(U_z, s=tau, scale=np.exp(eta))
    elif 'npmle' in name:
        # Discrete mixing: use empirical PPF from support points
        z_pts = model_params['z_pts']
        p_pts = model_params['p_pts']
        cdf_pts = np.concatenate([[0], np.cumsum(p_pts)])
        z_ext = np.concatenate([[z_pts[0]], z_pts])
        Z = np.interp(U_z, cdf_pts, z_ext)
    else:
        Z = np.ones(len(U_z))

    Z = np.maximum(Z, 1e-10)
    eta = a_k + b_k * Z + s_k * np.sqrt(Z) * N_draws
    return eta
