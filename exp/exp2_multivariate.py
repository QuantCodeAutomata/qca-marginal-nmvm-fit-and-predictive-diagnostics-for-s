"""Experiment 2: Multivariate NMVM Fit for 30-D Daily Returns.

Fits all 8 models (Gaussian, GIG, InvGaussian, InvGamma, Gamma, Exponential,
Lognormal, NPMLE) on 1127x30 training data, evaluates per-date holdout log
scores on 483-day test set, builds a bootstrap ambiguity set, and saves results.

Note: 30D fitting is slow (especially Lognormal). Timing is reported per model.
n_params convention (structural): 2*30 + 30*31//2 - 1 = 524, plus mixing params
(3 for GIG, 2 for InvGaussian/InvGamma/Gamma/Lognormal, 1 for Exponential,
K-1=44 for NPMLE).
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
from src.nmvm.gaussian import fit_gaussian, gaussian_log_density
from src.nmvm.parametric import (GIGNMVMModel, InvGaussianNMVMModel, InvGammaNMVMModel,
                                   GammaNMVMModel, ExponentialNMVMModel, LognormalNMVMModel)
from src.nmvm.npmle import NPMLENMVMModel
from src.portfolio.bootstrap import build_ambiguity_set

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)


def fit_all_models_30d(X_train: np.ndarray, tol: float = 1e-6, max_iter: int = 200) -> dict:
    """Fit all 8 models to 30D training data.

    Parameters
    ----------
    X_train : (n, 30) array of daily log returns.
    tol     : EM convergence tolerance.
    max_iter: maximum EM iterations.

    Returns
    -------
    dict mapping model name -> {'model': fitted object or dict, 'type': str}.
    """
    n, d = X_train.shape
    S_n = np.cov(X_train.T, bias=True)  # (d, d) MLE covariance
    sign, log_det = np.linalg.slogdet(S_n)
    c0 = float(np.exp(log_det))

    print(f'  Training set: n={n}, d={d}, det(S_n) exp={log_det:.4f}')

    model_classes = {
        'GIG': GIGNMVMModel,
        'InvGaussian': InvGaussianNMVMModel,
        'InvGamma': InvGammaNMVMModel,
        'Gamma': GammaNMVMModel,
        'Exponential': ExponentialNMVMModel,
        'Lognormal': LognormalNMVMModel,
        'NPMLE': NPMLENMVMModel,
    }

    results = {}

    # Gaussian
    t0 = time.time()
    gauss = fit_gaussian(X_train)
    elapsed = time.time() - t0
    print(f'  Gaussian: train_loglik={gauss["log_likelihood"]:.4f}, '
          f'n_params={gauss["n_params"]} [{elapsed:.2f}s]')
    results['Gaussian'] = {'model': gauss, 'type': 'gaussian'}

    # NMVM models
    for name, ModelClass in model_classes.items():
        t0 = time.time()
        model = ModelClass()
        try:
            print(f'  Fitting {name}...')
            model.fit(X_train, c0=c0, max_iter=max_iter, tol=tol)
            elapsed = time.time() - t0
            print(f'  {name}: train_loglik={model.train_loglik:.4f}, '
                  f'm={model.m:.4f}, n_params={model.n_params} [{elapsed:.2f}s]')
            results[name] = {'model': model, 'type': 'nmvm'}
        except Exception as e:
            elapsed = time.time() - t0
            print(f'  {name} FAILED after {elapsed:.2f}s: {e}')
            results[name] = {'model': None, 'type': 'nmvm', 'error': str(e)}

    return results


def compute_holdout_log_scores(results: dict, X_test: np.ndarray) -> dict:
    """Compute per-date holdout log scores for each model.

    Parameters
    ----------
    results : output of fit_all_models_30d.
    X_test  : (n_test, 30) array.

    Returns
    -------
    dict mapping model name -> (n_test,) array of per-date log scores,
    or None if the model failed.
    """
    log_scores = {}
    for name, res in results.items():
        if res.get('error') or res['model'] is None:
            log_scores[name] = None
            continue
        try:
            if res['type'] == 'gaussian':
                g = res['model']
                ld = gaussian_log_density(X_test, g['mu'], g['Sigma'])
            else:
                ld = res['model'].predict_log_density(X_test)
            log_scores[name] = ld
        except Exception as e:
            print(f'  Warning: log score computation failed for {name}: {e}')
            log_scores[name] = None
    return log_scores


def build_comparison_table(results: dict, log_scores: dict, ambiguity_set: list,
                            n_train: int) -> pd.DataFrame:
    """Build model comparison DataFrame."""
    rows = []
    for name, res in results.items():
        ls = log_scores.get(name)
        row = {'Model': name, 'In Ambiguity Set': name in ambiguity_set}

        if ls is not None:
            row['Holdout LogScore'] = float(np.mean(ls))
        else:
            row['Holdout LogScore'] = np.nan

        if res.get('error') or res['model'] is None:
            row['Train LogScore'] = np.nan
            row['AIC'] = np.nan
            row['BIC'] = np.nan
            row['n_params'] = np.nan
            row['m'] = np.nan
        elif res['type'] == 'gaussian':
            g = res['model']
            row['Train LogScore'] = g['log_likelihood'] / n_train
            row['AIC'] = -2 * g['log_likelihood'] + 2 * g['n_params']
            row['BIC'] = -2 * g['log_likelihood'] + g['n_params'] * np.log(n_train)
            row['n_params'] = g['n_params']
            row['m'] = 1.0
        else:
            model = res['model']
            row['Train LogScore'] = model.train_loglik / n_train
            row['AIC'] = model.compute_aic()
            row['BIC'] = model.compute_bic()
            row['n_params'] = model.n_params
            row['m'] = model.m

        rows.append(row)

    df = pd.DataFrame(rows)
    df = df.sort_values('Holdout LogScore', ascending=False).reset_index(drop=True)
    return df


def plot_holdout_scores(mean_scores: dict, ambiguity_set: list):
    """Bar chart of holdout log scores, coloured by ambiguity set membership."""
    names = list(mean_scores.keys())
    scores = [mean_scores[n] for n in names]
    colors = ['#2ca02c' if n in ambiguity_set else '#aec7e8' for n in names]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(names, scores, color=colors)
    ax.set_xlabel('Model')
    ax.set_ylabel('Holdout Mean Log Score')
    ax.set_title('30D NMVM Model Comparison — Holdout Log Scores\n'
                 '(green = retained in ambiguity set)')
    ax.tick_params(axis='x', rotation=40)
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#2ca02c', label='In ambiguity set'),
                       Patch(facecolor='#aec7e8', label='Not retained')]
    ax.legend(handles=legend_elements)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'exp2_holdout_scores.png'), dpi=100)
    plt.close()
    print(f'  Plot saved to {RESULTS_DIR}/exp2_holdout_scores.png')


def run_exp2() -> dict:
    """Run experiment 2: 30D NMVM fit, holdout evaluation, and ambiguity set construction.

    Returns
    -------
    dict with keys:
        'results'       : fitted model objects
        'log_scores'    : per-date holdout log score arrays
        'ambiguity_set' : list of retained model names
        'mean_scores'   : dict model -> mean holdout log score
        'table'         : pd.DataFrame model comparison
    """
    print('=' * 60)
    print('Experiment 2: 30D Multivariate NMVM Fit')
    print('=' * 60)

    # Load data
    print('\n[1] Loading 30D data...')
    t_start = time.time()
    data = load_exp2_data()
    X_train = data['train']
    X_test = data['test']
    tickers = data['tickers']
    print(f'    Train: {X_train.shape}  Test: {X_test.shape}')
    print(f'    Tickers: {tickers}')

    # Fit models
    print('\n[2] Fitting all models...')
    results = fit_all_models_30d(X_train)

    # Holdout log scores
    print('\n[3] Computing holdout log scores...')
    log_scores = compute_holdout_log_scores(results, X_test)

    valid_log_scores = {k: v for k, v in log_scores.items() if v is not None}
    mean_scores = {k: float(np.mean(v)) for k, v in valid_log_scores.items()}

    # Best model
    best_model = max(mean_scores, key=mean_scores.__getitem__)
    print(f'\n    Best model: {best_model}  '
          f'(holdout log score = {mean_scores[best_model]:.6f})')

    # All model scores
    for name in sorted(mean_scores, key=mean_scores.__getitem__, reverse=True):
        print(f'    {name:20s}: {mean_scores[name]:.6f}')

    # Build ambiguity set
    print('\n[4] Building bootstrap ambiguity set (block_length=5, n_bootstrap=4000)...')
    ambiguity_set = build_ambiguity_set(
        best_model, valid_log_scores, block_length=5, n_bootstrap=4000, alpha=0.05
    )
    print(f'    Ambiguity set ({len(ambiguity_set)} models): {ambiguity_set}')

    # Build and print comparison table
    table = build_comparison_table(results, log_scores, ambiguity_set, len(X_train))
    print('\n[5] Model Comparison Table:')
    print(table.to_string(index=False))

    # Save results
    print('\n[6] Saving results...')
    table.to_csv(os.path.join(RESULTS_DIR, 'exp2_model_comparison.csv'), index=False)
    print(f'    Comparison table -> results/exp2_model_comparison.csv')

    amb_path = os.path.join(RESULTS_DIR, 'exp2_ambiguity_set.txt')
    with open(amb_path, 'w') as f:
        f.write(f'Best model: {best_model}\n')
        f.write(f'Ambiguity set ({len(ambiguity_set)} models):\n')
        for name in ambiguity_set:
            score = mean_scores.get(name, float('nan'))
            f.write(f'  {name}: holdout log score = {score:.6f}\n')
        f.write(f'\nNot retained:\n')
        for name in mean_scores:
            if name not in ambiguity_set:
                f.write(f'  {name}: holdout log score = {mean_scores[name]:.6f}\n')
    print(f'    Ambiguity set -> results/exp2_ambiguity_set.txt')

    # Plot
    plot_holdout_scores(mean_scores, ambiguity_set)

    # Save model objects for exp3
    pkl_path = os.path.join(RESULTS_DIR, 'exp2_models.pkl')
    try:
        with open(pkl_path, 'wb') as f:
            pickle.dump({
                'results': results,
                'ambiguity_set': ambiguity_set,
                'mean_scores': mean_scores,
                'tickers': tickers,
            }, f)
        print(f'    Fitted models -> results/exp2_models.pkl')
    except Exception as e:
        print(f'    Warning: could not pickle models: {e}')

    elapsed_total = time.time() - t_start
    print(f'\nExp 2 complete in {elapsed_total:.1f}s.')

    return {
        'results': results,
        'log_scores': log_scores,
        'ambiguity_set': ambiguity_set,
        'mean_scores': mean_scores,
        'table': table,
    }


if __name__ == '__main__':
    run_exp2()
