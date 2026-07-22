"""Generalized Inverse Gaussian (GIG) distribution utilities.

GIG(lam, chi, psi): density proportional to z^{lam-1} * exp(-0.5*(chi/z + psi*z)).
Normalizing constant: 2 * (chi/psi)^{lam/2} * K_lam(sqrt(chi*psi)).
"""

import numpy as np
from scipy.special import kv, kve, digamma
import scipy.optimize


# ---------------------------------------------------------------------------
# Bessel function helpers
# ---------------------------------------------------------------------------

def log_kve(nu: float, x: float) -> float:
    """log|K_nu(x)| computed stably via kve(nu,x) = K_nu(x)*exp(x).

    log_kve(nu, x) = log(kve(nu, x)) - x  =  log(K_nu(x)).
    """
    val = kve(nu, x)
    if val <= 0.0:
        return -np.inf
    return np.log(val) - x


def log_kv(nu: float, x: float) -> float:
    """log(K_nu(x)) computed stably via kve for large x."""
    return log_kve(nu, x)


def bessel_ratio(nu1: float, nu2: float, sqrt_uv: float) -> float:
    """K_{nu1}(sqrt_uv) / K_{nu2}(sqrt_uv) computed in log-space."""
    return np.exp(log_kve(nu1, sqrt_uv) - log_kve(nu2, sqrt_uv))


# ---------------------------------------------------------------------------
# GIG moment computation
# ---------------------------------------------------------------------------

def gig_moments(lam: float, chi: float, psi: float) -> dict:
    """Compute E[Z], E[Z^{-1}], Var[Z] for Z ~ GIG(lam, chi, psi).

    Uses stable Bessel ratio evaluation in log-space.
    """
    sqrt_cp = np.sqrt(chi * psi)
    ez = np.sqrt(chi / psi) * bessel_ratio(lam + 1, lam, sqrt_cp)
    ez_inv = np.sqrt(psi / chi) * bessel_ratio(np.abs(lam - 1), lam, sqrt_cp)
    ez2 = (chi / psi) * bessel_ratio(lam + 2, lam, sqrt_cp)
    var_z = ez2 - ez ** 2
    return {"E[Z]": ez, "E[Z^-1]": ez_inv, "Var[Z]": var_z}


# ---------------------------------------------------------------------------
# Posterior moments
# ---------------------------------------------------------------------------

def gig_posterior_moments(
    lam: float,
    chi: float,
    psi: float,
    delta_i: np.ndarray,
    q: float,
    d: int,
) -> tuple:
    """Compute posterior moments E[Z_i|x_i], E[Z_i^{-1}|x_i], E[log Z_i|x_i].

    The posterior Z_i | x_i ~ GIG(lam - d/2, chi + delta_i, psi + q).

    Parameters
    ----------
    lam, chi, psi : GIG prior parameters.
    delta_i       : (n,) Mahalanobis squared distances.
    q             : gamma^T Sigma^{-1} gamma (scalar).
    d             : observation dimension.

    Returns
    -------
    a_i : E[Z_i | x_i]  (n,)
    b_i : E[Z_i^{-1} | x_i]  (n,)
    c_i : E[log Z_i | x_i]  (n,)
    """
    lam_post = lam - d / 2.0
    psi_post = psi + q
    chi_post = chi + delta_i  # shape (n,)

    n = len(delta_i)
    a_i = np.empty(n)
    b_i = np.empty(n)
    c_i = np.empty(n)

    eps = 1e-5  # finite-difference step for d/dnu log K_nu

    for k in range(n):
        chi_k = float(chi_post[k])
        sqrt_cp = np.sqrt(chi_k * psi_post)

        # When psi_post is near zero the posterior is InvGamma(-lam_post, chi_k/2)
        # Use closed-form InvGamma moments to avoid Bessel overflow.
        if psi_post < 1e-8 or sqrt_cp < 1e-10:
            alpha_ig = -lam_post  # must be > 0
            beta_ig = chi_k / 2.0
            if alpha_ig > 1.0:
                a_i[k] = beta_ig / (alpha_ig - 1.0)
            else:
                a_i[k] = float("inf")
            b_i[k] = alpha_ig / beta_ig
            c_i[k] = np.log(beta_ig) - digamma(alpha_ig)
            continue

        moments = gig_moments(lam_post, chi_k, psi_post)
        a_i[k] = moments["E[Z]"]
        b_i[k] = moments["E[Z^-1]"]

        # E[log Z] = 0.5*log(chi/psi) + d/dnu log K_nu(sqrt_cp) at nu=lam_post
        dlog_K = (log_kv(lam_post + eps, sqrt_cp) - log_kv(lam_post - eps, sqrt_cp)) / (2.0 * eps)
        c_i[k] = 0.5 * np.log(chi_k / psi_post) + dlog_K

        if not np.isfinite(a_i[k]) or not np.isfinite(b_i[k]) or not np.isfinite(c_i[k]):
            alpha_ig = -lam_post
            beta_ig = chi_k / 2.0
            a_i[k] = beta_ig / (alpha_ig - 1.0) if alpha_ig > 1.0 else 1.0
            b_i[k] = alpha_ig / beta_ig
            c_i[k] = np.log(beta_ig) - digamma(alpha_ig)

    return a_i, b_i, c_i


# ---------------------------------------------------------------------------
# GIG log density
# ---------------------------------------------------------------------------

def log_gig_density(z: float, lam: float, chi: float, psi: float) -> float:
    """Log density of GIG(lam, chi, psi) at z > 0.

    f(z) = (psi/chi)^{lam/2} / (2 K_lam(sqrt(chi*psi))) * z^{lam-1} * exp(-0.5*(chi/z + psi*z))
    """
    if z <= 0:
        return -np.inf
    sqrt_cp = np.sqrt(chi * psi)
    log_norm = log_kv(lam, sqrt_cp)
    return (
        0.5 * lam * (np.log(psi) - np.log(chi))
        - np.log(2.0)
        - log_norm
        + (lam - 1.0) * np.log(z)
        - 0.5 * (chi / z + psi * z)
    )


# ---------------------------------------------------------------------------
# M-step optimizers
# ---------------------------------------------------------------------------

def fit_gig_mstep(
    a_bar: float,
    b_bar: float,
    c_bar: float,
    lam_init: float = 1.0,
    chi_init: float = 1.0,
    psi_init: float = 1.0,
) -> tuple:
    """Maximize expected complete-data GIG log-likelihood w.r.t. (lam, chi, psi).

    Optimizes (up to additive constants in n):
        0.5*lam*log(psi/chi) - log(2*K_lam(sqrt(chi*psi))) + (lam-1)*c_bar
        - 0.5*chi*b_bar - 0.5*psi*a_bar

    Parameters
    ----------
    a_bar : mean E[Z].
    b_bar : mean E[Z^{-1}].
    c_bar : mean E[log Z].

    Returns
    -------
    (lam, chi, psi)
    """
    def neg_obj(params):
        lam = params[0]
        chi = np.exp(params[1])
        psi = np.exp(params[2])
        sqrt_cp = np.sqrt(chi * psi)
        lkv = log_kv(lam, sqrt_cp)
        if not np.isfinite(lkv):
            return 1e10
        val = (
            0.5 * lam * (np.log(psi) - np.log(chi))
            - np.log(2.0) - lkv
            + (lam - 1.0) * c_bar
            - 0.5 * chi * b_bar
            - 0.5 * psi * a_bar
        )
        return -val

    x0 = np.array([lam_init, np.log(chi_init), np.log(psi_init)])
    bounds = [(-5.0, 5.0), (-10.0, 10.0), (-10.0, 10.0)]
    res = scipy.optimize.minimize(neg_obj, x0, method="L-BFGS-B", bounds=bounds,
                                  options={"maxiter": 500, "ftol": 1e-12})
    lam_opt = float(res.x[0])
    chi_opt = float(np.exp(res.x[1]))
    psi_opt = float(np.exp(res.x[2]))
    return lam_opt, chi_opt, psi_opt


def fit_inv_gaussian_mstep(a_bar: float, b_bar: float) -> tuple:
    """M-step for Inverse Gaussian mixing (GIG with lam=-0.5).

    Optimizes chi and psi with lam fixed at -0.5.

    Returns
    -------
    (chi, psi)
    """
    def neg_obj(params):
        chi = np.exp(params[0])
        psi = np.exp(params[1])
        lam = -0.5
        sqrt_cp = np.sqrt(chi * psi)
        lkv = log_kv(lam, sqrt_cp)
        if not np.isfinite(lkv):
            return 1e10
        val = (
            0.5 * lam * (np.log(psi) - np.log(chi))
            - np.log(2.0) - lkv
            - 0.5 * chi * b_bar
            - 0.5 * psi * a_bar
        )
        return -val

    x0 = np.array([0.0, 0.0])
    bounds = [(-10.0, 10.0), (-10.0, 10.0)]
    res = scipy.optimize.minimize(neg_obj, x0, method="L-BFGS-B", bounds=bounds,
                                  options={"maxiter": 500, "ftol": 1e-12})
    chi_opt = float(np.exp(res.x[0]))
    psi_opt = float(np.exp(res.x[1]))
    return chi_opt, psi_opt


def fit_gamma_mstep(a_bar: float, c_bar: float) -> tuple:
    """M-step for Gamma(k, beta) mixing.

    Solves digamma(k) - log(k) = c_bar - log(a_bar) for k, then beta = k/a_bar.

    Returns
    -------
    (k, beta)
    """
    rhs = c_bar - np.log(a_bar)

    def eq(log_k):
        k = np.exp(log_k)
        return digamma(k) - log_k - rhs

    # digamma(k) - log(k) is monotone increasing, bounded in (-inf, 0)
    try:
        log_k_opt = scipy.optimize.brentq(eq, -10.0, 10.0, xtol=1e-10)
    except ValueError:
        log_k_opt = 0.0  # fallback to k=1

    k_opt = float(np.exp(log_k_opt))
    beta_opt = k_opt / a_bar
    return k_opt, beta_opt


def fit_inv_gamma_mstep(
    b_bar: float,
    c_bar: float,
    alpha_min: float = 2.05,
    alpha_max: float = 50.0,
) -> tuple:
    """M-step for InvGamma(alpha, beta) mixing.

    Solves log(alpha/b_bar) - digamma(alpha) = -c_bar for alpha in
    [alpha_min, alpha_max], then beta = alpha/b_bar.

    Returns
    -------
    (alpha, beta)
    """
    def eq(alpha):
        return np.log(alpha / b_bar) - digamma(alpha) + c_bar

    lo = alpha_min
    hi = alpha_max
    try:
        f_lo = eq(lo)
        f_hi = eq(hi)
        if f_lo * f_hi > 0:
            # No bracketed root; choose boundary closest to satisfying eq
            alpha_opt = lo if abs(f_lo) <= abs(f_hi) else hi
        else:
            alpha_opt = scipy.optimize.brentq(eq, lo, hi, xtol=1e-10)
    except Exception:
        alpha_opt = lo

    alpha_opt = float(np.clip(alpha_opt, alpha_min, alpha_max))
    beta_opt = alpha_opt / b_bar
    return alpha_opt, beta_opt


def fit_lognormal_mstep(c_bar: float, d_bar: float) -> tuple:
    """M-step for LogNormal(eta, tau2) mixing.

    eta  = c_bar  (= E[log Z])
    tau2 = d_bar - c_bar^2  (= Var[log Z])

    Returns
    -------
    (eta, tau2)
    """
    eta = c_bar
    tau2 = max(d_bar - c_bar ** 2, 1e-10)
    return eta, tau2
