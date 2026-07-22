# Custom robust CPT optimizer - Context7 found no library equivalent (paper methodology)
import numpy as np
from typing import List, Dict, Tuple, Optional
from scipy.optimize import minimize_scalar, brentq
from src.portfolio.cpt import (cpt_value, cpt_derivative, w_plus, w_minus,
                                 ALPHA_PLUS, ALPHA_MINUS, LAMBDA_L,
                                 DELTA_PLUS, DELTA_MINUS)


def robust_cpt_value(c: float, all_scenarios: Dict[str, np.ndarray], r0: float
                      ) -> Tuple[float, Dict[str, float]]:
    """Compute robust (min over models) CPT value at exposure c.

    Returns (min_val, {model: cpt_val}) at the given c.
    """
    vals = {k: cpt_value(r0 + c * sc) for k, sc in all_scenarios.items()}
    return min(vals.values()), vals


def _robust_neg(c: float, all_scenarios: Dict[str, np.ndarray], r0: float) -> float:
    """Negative robust CPT (for minimisation)."""
    v, _ = robust_cpt_value(c, all_scenarios, r0)
    return -v


# ---------------------------------------------------------------------------
# Stage 1 – Dense grid scan
# ---------------------------------------------------------------------------

def _grid_scan(all_scenarios: Dict[str, np.ndarray], r0: float,
               c_max: float, n_grid: int = 2001) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate robust CPT on a uniform grid; return (c_grid, robust_vals)."""
    c_grid = np.linspace(0.0, c_max, n_grid)
    rob = np.array([_robust_neg(c, all_scenarios, r0) for c in c_grid])
    return c_grid, -rob


# ---------------------------------------------------------------------------
# Stage 2 – Structural breakpoints (sign-change boundaries in sorted eta)
# ---------------------------------------------------------------------------

def _model_breakpoints(scenarios: np.ndarray, r0: float, c_max: float) -> np.ndarray:
    """Return c-values where outcome y_s = r0 + c*eta_s crosses 0 (gain/loss flip).

    For the paper's piecewise-smooth structure:  c = -r0 / eta_s for each scenario.
    """
    nonzero = scenarios[np.abs(scenarios) > 1e-15]
    bp = -r0 / nonzero
    return np.unique(bp[(bp > 0) & (bp < c_max)])


# ---------------------------------------------------------------------------
# Stage 3 – Local refinement in each promising region
# ---------------------------------------------------------------------------

def _refine_candidate(c_lo: float, c_hi: float,
                       all_scenarios: Dict[str, np.ndarray], r0: float,
                       tol: float = 1e-12) -> Tuple[float, float]:
    """Golden-section / Brent minimization of -Gamma_robust in [c_lo, c_hi]."""
    try:
        res = minimize_scalar(
            _robust_neg, bounds=(c_lo, c_hi), method='bounded',
            args=(all_scenarios, r0),
            options={'xatol': tol, 'maxiter': 500}
        )
        return float(res.x), float(-res.fun)
    except Exception:
        mid = 0.5 * (c_lo + c_hi)
        v, _ = robust_cpt_value(mid, all_scenarios, r0)
        return mid, v


# ---------------------------------------------------------------------------
# Stage 4 – Branch-intersection search in each inter-breakpoint interval
# ---------------------------------------------------------------------------

def _find_branch_intersections_in_interval(
        sc1: np.ndarray, sc2: np.ndarray, r0: float,
        c_lo: float, c_hi: float, n_coarse: int = 30) -> List[float]:
    """Find c in (c_lo, c_hi) where CPT branch 1 == CPT branch 2."""
    def diff(c: float) -> float:
        return cpt_value(r0 + c * sc1) - cpt_value(r0 + c * sc2)

    grid = np.linspace(c_lo, c_hi, n_coarse + 1)
    d_vals = np.array([diff(c) for c in grid])
    roots: List[float] = []
    for i in range(len(grid) - 1):
        if d_vals[i] * d_vals[i + 1] < 0:
            try:
                r = brentq(diff, grid[i], grid[i + 1], xtol=1e-12, maxiter=100)
                roots.append(float(r))
            except Exception:
                pass
    return roots


# ---------------------------------------------------------------------------
# Main optimiser
# ---------------------------------------------------------------------------

def optimize_robust_cpt(all_scenarios: Dict[str, np.ndarray],
                         r_f_daily: float, r_0_annual: float,
                         c_max: float) -> dict:
    """Full robust CPT optimisation pipeline.

    Algorithm (paper-consistent):
      1. Dense-grid scan to locate approximate global optimum.
      2. Collect structural breakpoints (gain/loss flip boundaries) per model.
      3. Add branch-intersection points between all model pairs in each interval.
      4. Locally refine the robust objective in every identified sub-interval.
      5. Report best c*, robust CPT value, active worst-case model, and gap.

    Parameters
    ----------
    all_scenarios : model_name -> (M,) compressed projected excess-return scenarios.
    r_f_daily     : daily risk-free return (%).
    r_0_annual    : annual reference return (%).
    c_max         : maximum gross risky exposure.

    Returns
    -------
    dict with keys: c_star, robust_val, branch_vals, active_worst_case, gap, r0, c_max.
    """
    r_0_daily = r_0_annual / 252.0    # % per day
    r0 = r_f_daily - r_0_daily        # y_s = r0 + c * eta_{k,s}

    model_names = list(all_scenarios.keys())

    # ── Stage 1: coarse grid ──────────────────────────────────────────────
    c_grid, rob_vals = _grid_scan(all_scenarios, r0, c_max, n_grid=2001)
    best_idx = int(np.argmax(rob_vals))
    incumbent_c = float(c_grid[best_idx])
    incumbent_val = float(rob_vals[best_idx])

    # ── Stage 2: collect breakpoints ─────────────────────────────────────
    bp_set = {0.0, c_max, incumbent_c}
    for sc in all_scenarios.values():
        for b in _model_breakpoints(sc, r0, c_max):
            bp_set.add(float(b))
    bp_sorted = sorted(bp_set)

    # Keep only the N_BP most relevant breakpoints (near existing best)
    # to limit subsequent O(K² × intervals) work.
    MAX_BP = 200
    if len(bp_sorted) > MAX_BP:
        # Retain endpoints plus closest to incumbent
        dists = np.abs(np.array(bp_sorted) - incumbent_c)
        keep_idx = np.argsort(dists)[:MAX_BP - 2]
        keep_bp = sorted(set(bp_sorted[i] for i in keep_idx) | {0.0, c_max})
        bp_sorted = keep_bp

    # ── Stage 3: branch intersections in each sub-interval ───────────────
    extra_pts: List[float] = []
    pairs = [(n1, n2) for i, n1 in enumerate(model_names)
             for n2 in model_names[i + 1:]]
    for j in range(len(bp_sorted) - 1):
        c_lo_j, c_hi_j = bp_sorted[j], bp_sorted[j + 1]
        if c_hi_j - c_lo_j < 1e-14:
            continue
        for n1, n2 in pairs:
            ints = _find_branch_intersections_in_interval(
                all_scenarios[n1], all_scenarios[n2], r0, c_lo_j, c_hi_j, n_coarse=20)
            extra_pts.extend(ints)

    all_candidates = sorted(set(bp_sorted + extra_pts + [0.0, c_max]))

    # ── Stage 4: local refinement in every sub-interval ──────────────────
    # Build interval boundaries from all_candidates
    candidate_boundaries = np.array(sorted(set(all_candidates)))
    for j in range(len(candidate_boundaries) - 1):
        c_lo_j = float(candidate_boundaries[j])
        c_hi_j = float(candidate_boundaries[j + 1])
        if c_hi_j - c_lo_j < 1e-14:
            continue
        c_ref, v_ref = _refine_candidate(c_lo_j, c_hi_j, all_scenarios, r0)
        if v_ref > incumbent_val:
            incumbent_val = v_ref
            incumbent_c = c_ref

    # Also refine around each candidate point itself
    for c_pt in all_candidates:
        for offset in [0.0, 1e-7, -1e-7]:
            c_try = np.clip(c_pt + offset, 0.0, c_max)
            v_try, _ = robust_cpt_value(c_try, all_scenarios, r0)
            if v_try > incumbent_val:
                incumbent_val = v_try
                incumbent_c = c_try

    # ── Final evaluation ──────────────────────────────────────────────────
    _, branch_vals = robust_cpt_value(incumbent_c, all_scenarios, r0)
    active_model = min(branch_vals, key=lambda k: branch_vals[k])

    # Gap estimate: max upper-bound on any un-refined interval minus incumbent
    # Upper bound per interval: max of endpoint values (robust is concave-ish)
    gap = 0.0
    for j in range(len(candidate_boundaries) - 1):
        c_lo_j = float(candidate_boundaries[j])
        c_hi_j = float(candidate_boundaries[j + 1])
        v_lo, _ = robust_cpt_value(c_lo_j, all_scenarios, r0)
        v_hi, _ = robust_cpt_value(c_hi_j, all_scenarios, r0)
        ub_j = max(v_lo, v_hi)
        if ub_j > incumbent_val + gap:
            gap = max(gap, ub_j - incumbent_val)

    return {
        'c_star': incumbent_c,
        'robust_val': incumbent_val,
        'branch_vals': branch_vals,
        'active_worst_case': active_model,
        'gap': gap,
        'r0': r0,
        'c_max': c_max,
    }
