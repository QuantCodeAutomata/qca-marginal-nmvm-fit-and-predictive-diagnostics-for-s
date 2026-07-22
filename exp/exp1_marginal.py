"""Experiment 1: Marginal NMVM Fit and Predictive Diagnostics for Single-Asset Daily Returns."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
import warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.download import load_exp1_data
from src.nmvm.gaussian import fit_gaussian, gaussian_log_density, gaussian_cdf_1d
from src.nmvm.parametric import (GIGNMVMModel, InvGaussianNMVMModel, InvGammaNMVMModel,
                                   GammaNMVMModel, ExponentialNMVMModel, LognormalNMVMModel)
from src.nmvm.npmle import NPMLENMVMModel
from src.diagnostics import (log_score, ks_distance, tail_quantile_errors, aic, bic,
                               compute_model_diagnostics)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)


def fit_all_models_1d(X_train: np.ndarray, tol: float = 1e-8, max_iter: int = 300) -> dict:
    """Fit all models to 1D training data."""
    X = X_train.reshape(-1, 1)  # (n, 1)
    c0 = float(np.var(X_train, ddof=1))  # det(S_n) = S_n in 1D

    models = {
        'Gaussian': None,  # handled separately
        'GIG': GIGNMVMModel(),
        'InvGaussian': InvGaussianNMVMModel(),
        'InvGamma': InvGammaNMVMModel(),
        'Gamma': GammaNMVMModel(),
        'Exponential': ExponentialNMVMModel(),
        'Lognormal': LognormalNMVMModel(),
        'NPMLE': NPMLENMVMModel(),
    }

    results = {}

    # Gaussian
    gauss = fit_gaussian(X_train)
    results['Gaussian'] = {'model': gauss, 'type': 'gaussian'}

    # Parametric NMVM models
    for name, model in models.items():
        if name == 'Gaussian':
            continue
        try:
            print(f'  Fitting {name}...')
            model.fit(X, c0=c0, max_iter=max_iter, tol=tol)
            results[name] = {'model': model, 'type': 'nmvm'}
            print(f'  {name}: loglik={model.train_loglik:.4f}, m={model.m:.4f}')
        except Exception as e:
            print(f'  {name} failed: {e}')
            results[name] = {'model': None, 'type': 'nmvm', 'error': str(e)}

    return results


def compute_diagnostics_1d(results: dict, X_train: np.ndarray, X_test: np.ndarray) -> pd.DataFrame:
    """Compute all diagnostics for 1D models."""
    rows = []
    n_train = len(X_train)
    X_test_2d = X_test.reshape(-1, 1)

    for name, res in results.items():
        row = {'Model': name}

        if res.get('error'):
            for k in ['Train LogScore', 'Holdout LogScore', 'AIC', 'BIC', 'KS']:
                row[k] = np.nan
            rows.append(row)
            continue

        if res['type'] == 'gaussian':
            g = res['model']
            mu_g, sig2 = float(g['mu']), float(g['Sigma'])
            train_ld = gaussian_log_density(X_train.reshape(-1, 1), g['mu'], g['Sigma'])
            test_ld = gaussian_log_density(X_test.reshape(-1, 1), g['mu'], g['Sigma'])
            n_params_g = 2  # mu + sigma2 for 1D
            row['Train LogScore'] = float(np.mean(train_ld))
            row['Holdout LogScore'] = float(np.mean(test_ld))
            train_ll = float(np.sum(train_ld))
            row['AIC'] = -2 * train_ll + 2 * n_params_g
            row['BIC'] = -2 * train_ll + n_params_g * np.log(n_train)
            cdf_func = lambda x: gaussian_cdf_1d(x, mu_g, sig2)
            row['KS'] = ks_distance(X_test, cdf_func)
            row['m'] = 1.0
            row['var_Z'] = np.nan
        else:
            model = res['model']
            if model is None:
                for k in ['Train LogScore', 'Holdout LogScore', 'AIC', 'BIC', 'KS', 'm', 'var_Z']:
                    row[k] = np.nan
                rows.append(row)
                continue
            train_ld = model.predict_log_density(X_train.reshape(-1, 1))
            test_ld = model.predict_log_density(X_test.reshape(-1, 1))
            row['Train LogScore'] = float(np.mean(train_ld))
            row['Holdout LogScore'] = float(np.mean(test_ld))
            train_ll = float(np.sum(train_ld))
            row['AIC'] = -2 * train_ll + 2 * model.n_params
            row['BIC'] = -2 * train_ll + model.n_params * np.log(n_train)
            # KS: sample from fitted model for CDF comparison (Monte Carlo CDF)
            try:
                mc_samples = generate_mc_samples(model, n=50000)
                from scipy.stats import ks_2samp
                ks_stat, _ = ks_2samp(X_test, mc_samples)
                row['KS'] = ks_stat
            except Exception:
                row['KS'] = np.nan
            row['m'] = model.m
            row['var_Z'] = model.var_Z

        rows.append(row)

    return pd.DataFrame(rows)


def generate_mc_samples(model, n: int = 50000) -> np.ndarray:
    """Generate Monte Carlo samples from fitted NMVM model."""
    import scipy.stats as spst
    # For 1D models, mu/gamma/Sigma are (1,)/(1,)/(1,1) arrays
    mu = float(model.mu)
    gamma = float(model.gamma)
    Sigma = float(model.Sigma)
    s_k = np.sqrt(Sigma)

    name = model.name.lower()

    # Check invgaussian before gaussian to avoid substring match
    if 'inv_gaussian' in name or 'invgaussian' in name:
        m_ig = np.sqrt(model.chi / model.psi)
        lam_ig = model.chi
        Z = spst.invgauss.rvs(mu=m_ig / lam_ig, scale=lam_ig, size=n)
    elif 'inv_gamma' in name or 'invgamma' in name:
        Z = spst.invgamma.rvs(a=model.alpha, scale=model.beta, size=n)
    elif 'gig' in name:
        from scipy.stats import geninvgauss
        b_g = np.sqrt(model.chi * model.psi)
        sc_g = np.sqrt(model.chi / model.psi)
        Z = geninvgauss.rvs(p=model.lam, b=b_g, scale=sc_g, size=n)
    elif 'gamma' in name and 'inv' not in name and 'log' not in name:
        Z = spst.gamma.rvs(a=model.k, scale=1.0 / model.beta, size=n)
    elif 'exp' in name:
        Z = spst.expon.rvs(scale=1.0 / model.beta, size=n)
    elif 'lognorm' in name or 'lognormal' in name:
        Z = spst.lognorm.rvs(s=np.sqrt(model.tau2), scale=np.exp(model.eta), size=n)
    elif 'npmle' in name:
        Z = np.random.choice(model.z_j, size=n, p=model.p_j)
    else:
        Z = np.ones(n)

    N = np.random.standard_normal(n)
    samples = mu + gamma * Z + s_k * np.sqrt(Z) * N
    return samples


def plot_results(asset: str, diag_df: pd.DataFrame, results: dict,
                 X_train: np.ndarray, X_test: np.ndarray):
    """Save diagnostic plots for an asset."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f'{asset} - NMVM Model Comparison')

    # Plot 1: holdout log scores
    ax = axes[0]
    scores = diag_df[['Model', 'Holdout LogScore']].dropna()
    ax.barh(scores['Model'], scores['Holdout LogScore'])
    ax.set_xlabel('Holdout Mean Log Score')
    ax.set_title('Holdout Log Score by Model')
    ax.axvline(x=scores['Holdout LogScore'].max(), color='red', linestyle='--', alpha=0.5)

    # Plot 2: Return histogram with fitted densities
    ax = axes[1]
    ax.hist(X_test, bins=40, density=True, alpha=0.5, color='gray', label='Holdout data')
    x_grid = np.linspace(X_test.min(), X_test.max(), 200)

    # Gaussian
    g = results['Gaussian']['model']
    from scipy.stats import norm
    y_g = norm.pdf(x_grid, loc=float(g['mu']), scale=np.sqrt(float(g['Sigma'])))
    ax.plot(x_grid, y_g, 'k--', label='Gaussian', linewidth=2)

    # Best NMVM
    best_nmvm = diag_df[diag_df['Model'] != 'Gaussian'].nlargest(1, 'Holdout LogScore')['Model'].values
    if len(best_nmvm) > 0:
        bn = best_nmvm[0]
        if results[bn]['model'] is not None:
            ld = results[bn]['model'].predict_log_density(x_grid.reshape(-1, 1))
            ax.plot(x_grid, np.exp(ld), 'r-', label=f'Best NMVM ({bn})', linewidth=2)
    ax.legend(fontsize=8)
    ax.set_title('Density Comparison')
    ax.set_xlabel('Return (%)')

    # Plot 3: KS distance
    ax = axes[2]
    ks_data = diag_df[['Model', 'KS']].dropna()
    ax.barh(ks_data['Model'], ks_data['KS'])
    ax.set_xlabel('KS Distance')
    ax.set_title('KS Distance (lower is better)')

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f'exp1_{asset}_comparison.png'), dpi=100)
    plt.close()


def run_exp1():
    """Run experiment 1: Marginal NMVM fit for AAPL, AMZN, GOOGL, MSFT."""
    print('Loading data...')
    data = load_exp1_data()
    train_df = data['train']
    test_df = data['test']

    print(f'Train shape: {train_df.shape}, Test shape: {test_df.shape}')

    all_diag = {}
    all_results_text = []

    for asset in train_df.columns:
        print(f'\n=== {asset} ===')
        X_train = train_df[asset].values
        X_test = test_df[asset].values

        results = fit_all_models_1d(X_train)
        diag_df = compute_diagnostics_1d(results, X_train, X_test)
        all_diag[asset] = diag_df

        # Sort by Holdout LogScore
        diag_sorted = diag_df.sort_values('Holdout LogScore', ascending=False)
        print(f'\n{asset} Diagnostics:')
        print(diag_sorted.to_string(index=False))

        plot_results(asset, diag_df, results, X_train, X_test)
        all_results_text.append(f'\n### {asset}\n' + diag_sorted.to_string(index=False))

    # Save results
    combined = pd.concat(all_diag, names=['Asset'])
    combined.to_csv(os.path.join(RESULTS_DIR, 'exp1_diagnostics.csv'))

    return all_diag, all_results_text


if __name__ == '__main__':
    all_diag, text = run_exp1()
    print('\nExp 1 complete. Results saved to results/')
