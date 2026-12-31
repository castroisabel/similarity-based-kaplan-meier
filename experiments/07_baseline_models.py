"""
Baseline models (Tables `metricasmodelos` and `metricasmodelos250` of the
paper): the SBKM is compared with the Kaplan-Meier estimator and with
models from scikit-survival and lifelines fitted on the same covariates
and splits. Hyperparameters are the ones selected by grid search on the
validation set in the original notebooks; pass --grid to run the grid
search again.

With --n 250 the models are fitted on the training subsample of size 250
used in the sampling experiment (seed 2).

With --extra the script also runs two models that are not in the paper:
extra survival trees (EST) and the conditional Kaplan-Meier estimator of
Beran (1981) with an isotropic Gaussian kernel (BERAN), that is, a single
bandwidth for all covariates, selected on the validation set. The Beran
estimator is the SBKM with the EX function and equal weights
w_l = 1 / (2 h^2), so the comparison with the SBKM isolates the effect of
estimating one weight per covariate by maximum likelihood.
"""
import itertools
import os
import warnings

import numpy as np
import pandas as pd
from lifelines import WeibullAFTFitter
from lifelines.utils import concordance_index
from sksurv.ensemble import ExtraSurvivalTrees, GradientBoostingSurvivalAnalysis, RandomSurvivalForest
from sksurv.functions import StepFunction
from sksurv.linear_model import CoxnetSurvivalAnalysis, CoxPHSurvivalAnalysis
from sksurv.metrics import integrated_brier_score
from sksurv.tree import SurvivalTree

from common import (parse_args, results_dir, load_split, prepare, fit_sbkm, evaluate, describe, interval,
                    save_summary, TIME, EVENT, SEED)

warnings.filterwarnings('ignore')

args = parse_args(__doc__,
                  n={'type': int, 'default': None, 'help': 'training subsample size (default: complete training set)'},
                  sample_seed={'type': int, 'default': 2, 'help': 'seed of the training subsample'},
                  grid={'action': 'store_true', 'help': 'run the grid search of the original notebooks'},
                  extra={'action': 'store_true', 'help': 'also run the models that are not in the paper (BERAN and EST)'},
                  beran_criterion={'choices': ['ibs', 'ci'], 'default': 'ibs',
                                   'help': 'validation metric used to select the bandwidth of the Beran estimator'})
# The results with the extra models go to a separate folder, so that the
# folders read by make_tables.py only hold the models of the paper
output = results_dir(args, ('models' if args.n is None else f'models_{args.n}') + ('_extra' if args.extra else ''))

train, valid, test = load_split()
if args.n is not None:
    train = train.sample(n=args.n, replace=False, random_state=args.sample_seed)
    print(f'Training subsample: {train.shape}')
X_train, y_train, X_valid, y_valid, X_test, y_test = prepare(train, valid, test)


def records(y):
    return y[[EVENT, TIME]].to_records(index=False)


def sksurv_summary(model, X_train, y_train, X_test, y_test):
    """
    Metrics of a scikit-survival model, as computed in the original notebooks.
    """
    train_survs = model.predict_survival_function(X_train)
    train_times = np.arange(y_train[TIME].min(), y_train[TIME].max())
    train_preds = np.asarray([fn(train_times) for fn in train_survs])
    test_survs = model.predict_survival_function(X_test)
    test_times = np.arange(max(y_train[TIME].min(), y_test[TIME].min()), min(y_train[TIME].max(), y_test[TIME].max()))
    test_preds = np.asarray([fn(test_times) for fn in test_survs])

    return pd.DataFrame({
        'Train CI': model.score(X_train, records(y_train)),
        'Test CI': model.score(X_test, records(y_test)),
        'Train BS': integrated_brier_score(records(y_train), records(y_train), train_preds, train_times),
        'Test BS': integrated_brier_score(records(y_train), records(y_test), test_preds, test_times)
    }, index=[0])


def lifelines_summary(model, train, test):
    """
    Metrics of a lifelines model, as computed in the original notebooks.
    """
    timeline = np.asarray(model.predict_survival_function(train).index)

    train_survs = np.asarray(model.predict_survival_function(train).values.T)
    train_t = np.arange(timeline.min(), timeline.max())
    train_preds = np.asarray([StepFunction(timeline, surv)(train_t) for surv in train_survs])

    survs = np.asarray(model.predict_survival_function(test).values.T)
    t = np.arange(max(timeline.min(), test[TIME].min()), min(timeline.max(), test[TIME].max()))
    preds = np.asarray([StepFunction(timeline, surv)(t) for surv in survs])

    y_train = pd.DataFrame({'event': train[EVENT].values, 'time': train[TIME].values}).to_records(index=False)
    y_test = pd.DataFrame({'event': test[EVENT].values, 'time': test[TIME].values}).to_records(index=False)

    return pd.DataFrame({
        'Train CI': model.concordance_index_,
        'Test CI': concordance_index(test[TIME], model.predict_expectation(test), test[EVENT]),
        'Train BS': integrated_brier_score(y_train, y_train, train_preds, train_t),
        'Test BS': integrated_brier_score(y_train, y_test, preds, t)
    }, index=[0])


def bootstrap_test(summary_fn):
    """
    summary_fn(indices) -> one-row DataFrame with the test metrics on the
    test resample given by indices. Returns the summary row with the
    bootstrap intervals and the bootstrap rows.
    """
    rng = np.random.RandomState(seed=SEED)
    results = []
    for bootstrap_idx in range(args.n_bootstrap):
        indices = rng.choice(X_test.shape[0], size=X_test.shape[0], replace=True)
        results.append(summary_fn(indices))
    results = pd.concat(results, ignore_index=True)
    stats = describe(results, ['Test CI', 'Test BS'])
    row = {}
    for column in ['Test CI', 'Test BS']:
        row[column], row[column + ' low'], row[column + ' high'] = interval(stats, column)
    return row, results


def frame(X, y):
    data = X.copy()
    data[TIME] = y[TIME].values
    data[EVENT] = y[EVENT].values
    return data


# Hyperparameters selected on the validation set in the original notebooks
SKSURV_MODELS = {
    'COX': lambda: CoxPHSurvivalAnalysis(ties='efron'),
    'EN-COX': lambda: CoxnetSurvivalAnalysis(l1_ratio=0.05, normalize=False, fit_baseline_model=True, n_alphas=10),
    'ST': lambda: SurvivalTree(splitter='random', max_depth=10, min_samples_split=2, min_samples_leaf=3, max_leaf_nodes=10, random_state=SEED),
    'EST': lambda: ExtraSurvivalTrees(n_estimators=10, max_depth=5, min_samples_split=2, min_samples_leaf=3, max_leaf_nodes=10, random_state=SEED),
    'RSF': lambda: RandomSurvivalForest(n_estimators=100, max_depth=10, min_samples_split=8, min_samples_leaf=3, max_leaf_nodes=10, random_state=SEED),
    'GB-COX': lambda: GradientBoostingSurvivalAnalysis(learning_rate=1, n_estimators=5, max_depth=10, min_samples_split=2, min_samples_leaf=6, max_leaf_nodes=50, random_state=SEED),
}

# Models that are not in the paper and are only run with --extra
EXTRA_MODELS = ['EST']

GRIDS = {
    'COX': (CoxPHSurvivalAnalysis, {'ties': ['breslow', 'efron']}),
    'EN-COX': (CoxnetSurvivalAnalysis, {'l1_ratio': [0.0001, 0.001, 0.01, 0.05, 0.1, 0.5, 1], 'normalize': [False, True],
                                        'n_alphas': [1, 10, 50, 100], 'fit_baseline_model': [True]}),
    'ST': (SurvivalTree, {'splitter': ['best', 'random'], 'max_depth': [5, 10, 50], 'min_samples_split': [2, 4, 6, 8, 10],
                          'min_samples_leaf': [3, 6, 9], 'max_leaf_nodes': [5, 10, 50], 'random_state': [SEED]}),
    'EST': (ExtraSurvivalTrees, {'n_estimators': [5, 10, 50], 'max_depth': [5, 10, 50], 'min_samples_split': [2, 4, 6, 8, 10],
                                 'min_samples_leaf': [3, 6, 9], 'max_leaf_nodes': [5, 10, 50], 'random_state': [SEED]}),
    'RSF': (RandomSurvivalForest, {'n_estimators': [5, 10, 50, 100], 'max_depth': [5, 10, 50], 'min_samples_split': [2, 4, 6, 8, 10],
                                   'min_samples_leaf': [3, 6, 9], 'max_leaf_nodes': [5, 10, 50], 'random_state': [SEED]}),
    'GB-COX': (GradientBoostingSurvivalAnalysis, {'learning_rate': [0.01, 0.1, 1, 10], 'n_estimators': [5, 10, 50, 100], 'max_depth': [5, 10, 50],
                                                  'min_samples_split': [2, 4, 6, 8, 10], 'min_samples_leaf': [3, 6, 9], 'max_leaf_nodes': [5, 10, 50],
                                                  'random_state': [SEED]}),
}


def grid_search(name):
    """
    Exhaustive search of the grids used in the original notebooks, selecting
    the combination with the highest concordance index on the validation set.
    """
    estimator, grid = GRIDS[name]
    best, best_params = 0, None
    keys = list(grid)
    for values in itertools.product(*[grid[key] for key in keys]):
        params = dict(zip(keys, values))
        try:
            model = estimator(**params).fit(X_train, records(y_train))
            result = sksurv_summary(model, X_train, y_train, X_valid, y_valid)
        except Exception as error:
            print(f'{name} {params}: {error}')
            continue
        if result['Test CI'].values[0] > best:
            best, best_params = result['Test CI'].values[0], params
    print(f'{name}: best validation CI {best:.4f} with {best_params}')
    return best_params


# Bandwidths of the Beran estimator (the covariates are rescaled to [0, 1])
BANDWIDTHS = np.round(np.logspace(np.log10(0.02), np.log10(1.0), 25), 4)


def beran_weights(bandwidth):
    """
    Weights that turn the EX similarity into the isotropic Gaussian kernel
    exp(-||x - x_j||^2 / (2 h^2)) with bandwidth h.
    """
    return np.full(X_train.shape[1], 1 / (2 * bandwidth**2))


def beran_search():
    """
    Fits the Beran estimator for every bandwidth of the grid and evaluates
    it on the validation set. Bandwidths so small that the weighted risk set
    of some individual becomes numerically empty are discarded.
    """
    grid = []
    for bandwidth in BANDWIDTHS:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                model = fit_sbkm(X_train, y_train, args, similarity_fn='EX', weights=beran_weights(bandwidth))
                valid_summary = model.print_summary(X_valid.values, y_valid[TIME].values, y_valid[EVENT].values)
            row = {'bandwidth': bandwidth, 'w': beran_weights(bandwidth)[0],
                   'Train CI': model.concordance_index_, 'Train BS': model.brier_score_,
                   'Valid CI': valid_summary['Test CI'][0], 'Valid BS': valid_summary['Test BS'][0]}
            if not np.all(np.isfinite(list(row.values()))):
                raise ValueError('non-finite metrics')
            grid.append(row)
        except ValueError as error:
            print(f'bandwidth {bandwidth}: skipped ({str(error)[:60]})')
    grid = pd.DataFrame(grid)
    if args.beran_criterion == 'ibs':
        best = grid.loc[grid['Valid BS'].idxmin()]
    else:
        best = grid.loc[grid['Valid CI'].idxmax()]
    print(grid.round(4).to_string(index=False))
    print(f"Selected bandwidth: {best['bandwidth']} (criterion: validation {args.beran_criterion.upper()})")
    return best['bandwidth'], grid


rows = []

# Kaplan-Meier: the SBKM with all weights equal to zero
print('\n### KM')
km = fit_sbkm(X_train, y_train, args, similarity_fn='EX', weights=np.zeros(X_train.shape[1]))
summary, bootstrap = evaluate(km, X_valid, y_valid, X_test, y_test, args)
bootstrap.to_csv(os.path.join(output, 'km.csv'), index=False)
rows.append({'model': 'KM', **{key: np.nan for key in ['Train CI', 'Train BS', 'Valid CI', 'Valid BS']},
             **{key: summary[key] for key in summary if key.startswith('Test')}})

print('\n### SBKM')
sbkm = fit_sbkm(X_train, y_train, args, similarity_fn='EX')
summary, bootstrap = evaluate(sbkm, X_valid, y_valid, X_test, y_test, args)
bootstrap.to_csv(os.path.join(output, 'sbkm.csv'), index=False)
rows.append({'model': 'SBKM', **{key: summary[key] for key in summary if not key.startswith('SD')}})

if args.extra:
    print('\n### BERAN')
    bandwidth, grid = beran_search()
    grid.to_csv(os.path.join(output, 'beran_grid.csv'), index=False)
    beran = fit_sbkm(X_train, y_train, args, similarity_fn='EX', weights=beran_weights(bandwidth))
    summary, bootstrap = evaluate(beran, X_valid, y_valid, X_test, y_test, args)
    bootstrap.to_csv(os.path.join(output, 'beran.csv'), index=False)
    rows.append({'model': 'BERAN', 'bandwidth': bandwidth, **{key: summary[key] for key in summary if not key.startswith('SD')}})

for name, build in SKSURV_MODELS.items():
    if name in EXTRA_MODELS and not args.extra:
        continue
    print(f'\n### {name}')
    if args.grid:
        estimator, grid = GRIDS[name]
        model = estimator(**grid_search(name)).fit(X_train, records(y_train))
    else:
        model = build().fit(X_train, records(y_train))
    train_valid = sksurv_summary(model, X_train, y_train, X_valid, y_valid)
    row, bootstrap = bootstrap_test(lambda idx: sksurv_summary(model, X_train, y_train, X_test.iloc[idx], y_test.iloc[idx]))
    bootstrap.to_csv(os.path.join(output, f'{name.lower()}.csv'), index=False)
    rows.append({'model': name, 'Train CI': train_valid['Train CI'][0], 'Train BS': train_valid['Train BS'][0],
                 'Valid CI': train_valid['Test CI'][0], 'Valid BS': train_valid['Test BS'][0], **row})
    print(pd.DataFrame([rows[-1]]).round(4).to_string(index=False))

print('\n### WEIBULL')
train_frame, valid_frame, test_frame = frame(X_train, y_train), frame(X_valid, y_valid), frame(X_test, y_test)
weibull = WeibullAFTFitter().fit(train_frame, duration_col=TIME, event_col=EVENT)
train_valid = lifelines_summary(weibull, train_frame, valid_frame)
row, bootstrap = bootstrap_test(lambda idx: lifelines_summary(weibull, train_frame, test_frame.iloc[idx].reset_index(drop=True)))
bootstrap.to_csv(os.path.join(output, 'weibull.csv'), index=False)
rows.append({'model': 'WEIBULL', 'Train CI': train_valid['Train CI'][0], 'Train BS': train_valid['Train BS'][0],
             'Valid CI': train_valid['Test CI'][0], 'Valid BS': train_valid['Test BS'][0], **row})
print(pd.DataFrame([rows[-1]]).round(4).to_string(index=False))

save_summary(rows, os.path.join(output, 'summary.csv'))
