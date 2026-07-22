"""Experiment 3: Robust CPT Portfolio Optimisation with NMVM Ambiguity Set.

Loads the 30D return models from Experiment 2 (or fits a simplified subset),
generates Sobol quasi-Monte Carlo scenarios (2^17 per model), compresses to
M=1024 equally-weighted representative scenarios, and solves the distributionally
robust CPT optimisation problem for annual reference returns of 0%, 5%, and 10%.

CPT parameters (Tversky-Kahneman):
    alpha+ = alpha- = 0.88,  lambda = 2.25,  delta+ = 0.61,  delta- = 0.69

Annual parameters:
    Risk-free rate r_f = 1.25%,  Reference rates r_0 in {0%, 5%, 10%}

Portfolio direction: q0 = S_tr^{-1} v̄ / (v̄^T S_tr^{-1} v̄)   (Markowitz tangency)
    where v̄ = mean(X_tr) - r_f * 1,  c_max = 1 / ||q0||_1  (≈ 0.0455 per paper).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import sys
import time
import pickle
import warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.download import load_exp2_data
from src.nmvm.parametric import (GIGNMVMModel, InvGaussianNMVMModel, InvGammaNMVMModel,
                                   GammaNMVMModel, ExponentialNMVMModel, LognormalNMVMModel)
from src.nmvm.npmle import NPMLENMVMModel
from src.portfolio.cpt import (cpt_value, compress_scenarios,
                                generate_sobol_scenarios, model_scenarios,
                                ALPHA_PLUS, ALPHA_MINUS, LAMBDA_L, DELTA_PLUS, DELTA_MINUS)
from src.portfolio.robust import optimize_robust_cpt, robust_cpt_value

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

# Hardcoded ambiguity set used when Experiment 2 has not been run
HARDCODED_AMBIGUITY_SET = ['GIG', 'InvGaussian', 'InvGamma', 'Lognormal', 'NPMLE']

# Annual parameters (percentage units, matching daily log-return scale)
R_F_ANNUAL = 1.25        # % per year
R_0_ANNUAL_VALUES = [0.0, 5.0, 10.0]   # % per year
N_TRADING_DAYS = 252

R_F_DAILY = R_F_ANNUAL / N_TRADING_DAYS  # % per day

# Scenario generation parameters
N_SOBOL = 131072   # 2^17
M_COMPRESSED = 1024
SOBOL_SEED = 42


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_model_params(model, model_name: str) -> dict:
    """Build the model_params dict expected by cpt.model_scenarios()."""
    name = model_name.lower()
    # Check most specific first to avoid substring collisions
    if 'inv_gaussian' in name or 'invgaussian' in name:
        return {'chi': model.chi, 'psi': model.psi}
    elif 'inv_gamma' in name or 'invgamma' in name:
        return {'alpha': model.alpha, 'beta': model.beta}
    elif 'gig' in name:
        return {'lam': model.lam, 'chi': model.chi, 'psi': model.psi}
    elif 'gamma' in name and 'inv' not in name and 'log' not in name:
        return {'k': model.k, 'beta': model.beta}
    elif 'exp' in name:
        return {'beta': model.beta}
    elif 'lognorm' in name or 'lognormal' in name:
        return {'eta': model.eta, 'tau': float(np.sqrt(model.tau2))}
    elif 'npmle' in name:
        return {'z_pts': model.z_j, 'p_pts': model.p_j}
    return {}


def extract_projection_params(model, q0: np.ndarray) -> tuple:
    """Compute projected NMVM parameters for portfolio direction q0.

    For X | Z ~ N(mu + Z*gamma, Z*Sigma), the projected return q0^T X satisfies:
        q0^T X | Z ~ N(q0^T mu + Z*(q0^T gamma), Z*(q0^T Sigma q0))

    The projected excess-over-risk-free return eta = q0^T X - r_f has:
        a_k = q0^T mu - r_f_daily
        b_k = q0^T gamma
        s_k = sqrt(q0^T Sigma q0)

    Returns (a_k, b_k, s_k).
    """
    a_k = float(q0 @ model.mu) - R_F_DAILY
    b_k = float(q0 @ model.gamma)
    s_k = float(np.sqrt(q0 @ model.Sigma @ q0))
    return a_k, b_k, s_k


# ---------------------------------------------------------------------------
# Model loading / fitting
# ---------------------------------------------------------------------------

def load_exp2_models() -> tuple:
    """Try to load fitted models from exp2_models.pkl.

    Returns (results_dict, ambiguity_set) or (None, None) if unavailable.
    """
    pkl_path = os.path.join(RESULTS_DIR, 'exp2_models.pkl')
    if not os.path.exists(pkl_path):
        return None, None
    try:
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
        print(f'  Loaded fitted models from {pkl_path}')
        return data['results'], data['ambiguity_set']
    except Exception as e:
        print(f'  Warning: could not load exp2 models: {e}')
        return None, None


def fit_simplified_models(X_train: np.ndarray, ambiguity_set: list,
                           max_iter: int = 100) -> dict:
    """Fit only the ambiguity-set models with reduced EM iterations.

    Parameters
    ----------
    X_train      : (n, d) training data.
    ambiguity_set: list of model names to fit.
    max_iter     : maximum EM iterations (reduced for speed).

    Returns
    -------
    dict mapping model_name -> {'model': fitted, 'type': 'nmvm'}.
    """
    n, d = X_train.shape
    S_n = np.cov(X_train.T, bias=True)
    _, log_det = np.linalg.slogdet(S_n)
    c0 = float(np.exp(log_det))

    model_map = {
        'GIG': GIGNMVMModel,
        'InvGaussian': InvGaussianNMVMModel,
        'InvGamma': InvGammaNMVMModel,
        'Gamma': GammaNMVMModel,
        'Exponential': ExponentialNMVMModel,
        'Lognormal': LognormalNMVMModel,
        'NPMLE': NPMLENMVMModel,
    }

    results = {}
    for name in ambiguity_set:
        if name not in model_map:
            print(f'  Unknown model: {name}, skipping.')
            continue
        t0 = time.time()
        model = model_map[name]()
        try:
            print(f'  Fitting {name} (max_iter={max_iter})...')
            model.fit(X_train, c0=c0, max_iter=max_iter, tol=1e-5)
            print(f'  {name}: loglik={model.train_loglik:.4f}, m={model.m:.4f} '
                  f'[{time.time() - t0:.1f}s]')
            results[name] = {'model': model, 'type': 'nmvm'}
        except Exception as e:
            print(f'  {name} FAILED: {e}')
            results[name] = {'model': None, 'type': 'nmvm', 'error': str(e)}
    return results


# ---------------------------------------------------------------------------
# Scenario generation
# ---------------------------------------------------------------------------

def build_model_scenarios(results: dict, ambiguity_set: list,
                           q0: np.ndarray) -> dict:
    """Generate, map, and compress Sobol scenarios for each model.

    For each model k in ambiguity_set:
      1. Draw N_SOBOL quasi-random uniform pairs U ~ Sobol(2).
      2. Map U to projected excess-return scenarios eta_{k,s} via model_scenarios().
      3. Compress to M_COMPRESSED equally-weighted representative scenarios.

    Returns
    -------
    dict mapping model_name -> (M_COMPRESSED,) compressed scenario array.
    """
    print(f'  Generating {N_SOBOL} Sobol draws (seed={SOBOL_SEED})...')
    U = generate_sobol_scenarios(n_sobol=N_SOBOL, seed=SOBOL_SEED)

    all_compressed = {}
    for name in ambiguity_set:
        res = results.get(name)
        if res is None or res.get('error') or res['model'] is None:
            print(f'  {name}: skipped (no fitted model)')
            continue

        model = res['model']
        a_k, b_k, s_k = extract_projection_params(model, q0)
        mp = get_model_params(model, name)

        print(f'  {name}: a_k={a_k:.5f}, b_k={b_k:.5f}, s_k={s_k:.5f}')

        try:
            eta = model_scenarios(U, mp, name, a_k, b_k, s_k)
            # Guard against non-finite values
            eta = eta[np.isfinite(eta)]
            if len(eta) < M_COMPRESSED:
                print(f'  Warning: {name} produced only {len(eta)} finite scenarios.')
                continue
            sc = compress_scenarios(eta, M=M_COMPRESSED)
            all_compressed[name] = sc
            print(f'  {name}: compressed scenarios  '
                  f'mean={sc.mean():.4f}  std={sc.std():.4f}  '
                  f'p5={np.percentile(sc, 5):.4f}  p95={np.percentile(sc, 95):.4f}')
        except Exception as e:
            print(f'  {name}: scenario generation failed: {e}')

    return all_compressed


# ---------------------------------------------------------------------------
# CPT optimisation
# ---------------------------------------------------------------------------

def run_cpt_optimisation(all_scenarios: dict, c_max: float) -> pd.DataFrame:
    """Run robust CPT optimisation for each reference return.

    Parameters
    ----------
    all_scenarios : model_name -> (M,) compressed scenario array.
    c_max         : maximum exposure.

    Returns
    -------
    pd.DataFrame with columns [r_0_annual, c_star, robust_val, active_model, gap].
    """
    rows = []
    for r_0 in R_0_ANNUAL_VALUES:
        print(f'\n  r_0={r_0:.1f}% p.a. ...')
        t0 = time.time()
        res = optimize_robust_cpt(all_scenarios, R_F_DAILY, r_0, c_max)
        elapsed = time.time() - t0
        row = {
            'r_0_annual (%)': r_0,
            'c_star': res['c_star'],
            'robust_CPT_val': res['robust_val'],
            'active_worst_case': res['active_worst_case'],
            'gap': res['gap'],
            'r0_daily': res['r0'],
        }
        for mname, mval in res['branch_vals'].items():
            row[f'CPT_{mname}'] = mval
        rows.append(row)
        print(f'    c_star={res["c_star"]:.6f}  '
              f'robust_val={res["robust_val"]:.6f}  '
              f'worst_case={res["active_worst_case"]}  '
              f'gap={res["gap"]:.2e}  [{elapsed:.1f}s]')

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_cpt_branches(all_scenarios: dict, opt_table: pd.DataFrame, c_max: float):
    """Plot CPT branch functions Gamma_k(c) vs c for each reference return.

    Saves to results/exp3_cpt_branches.png.
    """
    c_grid = np.linspace(0, c_max, 300)
    n_refs = len(R_0_ANNUAL_VALUES)

    fig, axes = plt.subplots(1, n_refs, figsize=(6 * n_refs, 5), sharey=False)
    if n_refs == 1:
        axes = [axes]

    cmap = plt.cm.get_cmap('tab10', len(all_scenarios))
    model_colors = {name: cmap(i) for i, name in enumerate(all_scenarios)}

    for ax_idx, r_0 in enumerate(R_0_ANNUAL_VALUES):
        ax = axes[ax_idx]
        r_0_daily = r_0 / N_TRADING_DAYS
        r0 = R_F_DAILY - r_0_daily

        # Branch curves per model
        for mname, sc in all_scenarios.items():
            cpt_vals = np.array([cpt_value(r0 + c * sc) for c in c_grid])
            ax.plot(c_grid, cpt_vals, color=model_colors[mname],
                    linewidth=1.4, label=mname, alpha=0.85)

        # Robust (min) envelope
        robust_vals = np.array([
            min(cpt_value(r0 + c * sc) for sc in all_scenarios.values())
            for c in c_grid
        ])
        ax.plot(c_grid, robust_vals, 'k--', linewidth=2.2,
                label='Robust (min)', zorder=5)

        # Mark c_star
        row = opt_table[opt_table['r_0_annual (%)'] == r_0]
        if not row.empty:
            c_star = float(row['c_star'].iloc[0])
            v_star = float(row['robust_CPT_val'].iloc[0])
            ax.axvline(x=c_star, color='red', linestyle=':', linewidth=1.5,
                       label=f'c*={c_star:.3f}')
            ax.scatter([c_star], [v_star], color='red', zorder=6, s=60)

        ax.set_xlabel('Exposure c')
        ax.set_ylabel('CPT value Γ(c)')
        ax.set_title(f'r₀ = {r_0:.0f}% p.a.')
        ax.legend(fontsize=7, loc='best')
        ax.grid(True, alpha=0.3)

    fig.suptitle('Robust CPT Branch Functions by Reference Return', fontsize=13)
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, 'exp3_cpt_branches.png')
    plt.savefig(out_path, dpi=100)
    plt.close()
    print(f'  Branch plot saved to {out_path}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_exp3() -> dict:
    """Run experiment 3: robust CPT portfolio optimisation.

    Returns
    -------
    dict with keys:
        'all_scenarios' : dict model_name -> compressed scenarios
        'opt_table'     : pd.DataFrame optimisation results
        'q0'            : portfolio direction array
        'c_max'         : maximum exposure
    """
    print('=' * 60)
    print('Experiment 3: Robust CPT Portfolio Optimisation')
    print('=' * 60)

    # Load data
    print('\n[1] Loading 30D data...')
    data = load_exp2_data()
    X_train = data['train']
    print(f'    X_train: {X_train.shape}')

    # Portfolio direction: Markowitz tangency on training data only.
    # q0 = S_tr^{-1} v̄ / (v̄^T S_tr^{-1} v̄)
    # where v̄ = mean(X_tr) - r_f * 1  (daily excess mean, % units)
    # c_max = L / ||q0||_1,  with L = 1  (gross risky exposure bound)
    d = X_train.shape[1]
    S_tr = np.cov(X_train.T, bias=False)    # (d,d) sample covariance from training data
    vbar_tr = X_train.mean(axis=0) - R_F_DAILY  # (d,) daily excess mean vector

    # Solve S_tr @ w = vbar_tr  (numerically stable via lstsq)
    w, _, _, _ = np.linalg.lstsq(S_tr, vbar_tr, rcond=None)   # S_tr^{-1} vbar_tr
    denom = float(vbar_tr @ w)   # vbar_tr^T S_tr^{-1} vbar_tr (scalar > 0)
    q0 = w / denom               # normalised so that vbar_tr^T q0 = 1

    c_max = 1.0 / np.sum(np.abs(q0))   # L=1 gross exposure bound
    print(f'\n[2] Portfolio direction: q0 = S_tr^{{-1}} v̄ / (v̄^T S_tr^{{-1}} v̄)')
    print(f'    ||q0||_1 = {np.sum(np.abs(q0)):.6f},  c_max = {c_max:.6f}')
    print(f'    q0 min={q0.min():.4f}  q0 max={q0.max():.4f}  '
          f'mean(abs)={np.abs(q0).mean():.4f}')

    # Load or fit models
    print('\n[3] Loading / fitting models...')
    results, ambiguity_set = load_exp2_models()

    if results is None:
        print('  exp2_models.pkl not found; fitting simplified models.')
        ambiguity_set = HARDCODED_AMBIGUITY_SET
        results = fit_simplified_models(X_train, ambiguity_set, max_iter=100)
    else:
        # Only keep models that are in the ambiguity set and successfully fitted
        print(f'  Exp2 ambiguity set: {ambiguity_set}')
        # Filter to only retain models with fitted objects
        retained = [n for n in ambiguity_set
                    if n in results and results[n]['model'] is not None
                    and results[n].get('type') == 'nmvm']
        if not retained:
            print('  Warning: no valid NMVM models in exp2 ambiguity set; '
                  'using hardcoded set.')
            ambiguity_set = HARDCODED_AMBIGUITY_SET
            results = fit_simplified_models(X_train, ambiguity_set, max_iter=100)
        else:
            ambiguity_set = retained

    print(f'\n  Using ambiguity set: {ambiguity_set}')

    # Generate compressed scenarios
    print('\n[4] Generating Sobol scenarios and compressing...')
    all_scenarios = build_model_scenarios(results, ambiguity_set, q0)

    if not all_scenarios:
        raise RuntimeError('No valid scenarios generated for any model.')

    print(f'\n  Models with scenarios: {list(all_scenarios.keys())}')

    # CPT optimisation
    print('\n[5] Running robust CPT optimisation...')
    print(f'    r_f = {R_F_ANNUAL}% p.a.  ({R_F_DAILY:.6f}% daily)')
    print(f'    Reference returns: {R_0_ANNUAL_VALUES}% p.a.')
    print(f'    c_max = {c_max:.6f}')

    opt_table = run_cpt_optimisation(all_scenarios, c_max)

    # Nominal branch optima per model (maximize each branch independently)
    print('\n[5b] Nominal branch optima per model ...')
    nominal_rows = []
    for r_0 in R_0_ANNUAL_VALUES:
        r_0_daily = r_0 / N_TRADING_DAYS
        r0 = R_F_DAILY - r_0_daily
        row_r0 = {'r_0_annual (%)': r_0}
        for mname, sc in all_scenarios.items():
            from scipy.optimize import minimize_scalar
            res_n = minimize_scalar(
                lambda c, _sc=sc, _r0=r0: -cpt_value(_r0 + c * _sc),
                bounds=(0.0, c_max), method='bounded',
                options={'xatol': 1e-10, 'maxiter': 500})
            row_r0[f'c_nom_{mname}'] = float(res_n.x)
            row_r0[f'CPT_nom_{mname}'] = float(-res_n.fun)
        nominal_rows.append(row_r0)
    nominal_table = pd.DataFrame(nominal_rows)
    print(nominal_table.to_string(index=False))

    # Holdout descriptive CPT evaluation
    X_te = data.get('test')
    holdout_rows = []
    if X_te is not None and len(X_te) > 0:
        print('\n[5c] Holdout descriptive CPT evaluation ...')
        for r_0 in R_0_ANNUAL_VALUES:
            r_0_daily = r_0 / N_TRADING_DAYS
            r0_te = R_F_DAILY - r_0_daily
            # Get robust c_star for this reference return
            row_opt = opt_table[opt_table['r_0_annual (%)'] == r_0]
            if row_opt.empty:
                continue
            c_star_rob = float(row_opt['c_star'].iloc[0])
            # Portfolio weights x* = c_star * q0
            x_star = c_star_rob * q0
            # Holdout portfolio returns relative to reference
            pf_te = X_te @ x_star   # (n_te,) daily total portfolio return
            y_te = r0_te + pf_te    # excess over (r_f - r_0) == daily CPT input
            cpt_te = cpt_value(y_te)
            holdout_rows.append({
                'r_0_annual (%)': r_0, 'c_star_robust': c_star_rob,
                'holdout_CPT_val': cpt_te, 'n_holdout': len(y_te)
            })
            print(f'    r_0={r_0:.0f}%: c*={c_star_rob:.6f}  '
                  f'holdout CPT={cpt_te:.5f}  n={len(y_te)}')
        holdout_table = pd.DataFrame(holdout_rows)
        holdout_path = os.path.join(RESULTS_DIR, 'exp3_holdout_cpt.csv')
        holdout_table.to_csv(holdout_path, index=False)
        print(f'    Holdout CPT table -> {holdout_path}')
    else:
        holdout_table = pd.DataFrame()
        print('  No holdout data available; skipping holdout CPT.')

    # Print summary
    print('\n[6] Results summary:')
    display_cols = ['r_0_annual (%)', 'c_star', 'robust_CPT_val',
                    'active_worst_case', 'gap']
    print(opt_table[display_cols].to_string(index=False))

    # Save results
    print('\n[7] Saving results...')
    csv_path = os.path.join(RESULTS_DIR, 'exp3_cpt_results.csv')
    opt_table.to_csv(csv_path, index=False)
    print(f'    Results table -> {csv_path}')
    nom_path = os.path.join(RESULTS_DIR, 'exp3_nominal_branches.csv')
    nominal_table.to_csv(nom_path, index=False)
    print(f'    Nominal branch table -> {nom_path}')

    # Plot
    plot_cpt_branches(all_scenarios, opt_table, c_max)

    print('\nExp 3 complete.')

    return {
        'all_scenarios': all_scenarios,
        'opt_table': opt_table,
        'nominal_table': nominal_table,
        'holdout_table': holdout_table,
        'q0': q0,
        'c_max': c_max,
    }


if __name__ == '__main__':
    run_exp3()
