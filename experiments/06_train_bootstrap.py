"""
Invariance of the estimated weights with respect to the training sample
(Figures `credit-w1-w2` and `credit-train-valid-test`, and the n = 560 row
of Table `pesosci250` of the paper): the SBKM is fitted on 200 bootstrap
resamples of the training set, and the weights and the train, validation
and test metrics of each fit are recorded.

With --n the resamples are drawn without replacement with that size
(Figure `credit-train-valid-test-250` and the n = 250 row of Table
`pesosci250`).

The test set is then evaluated once, with the mean of the weights
estimated on the resamples and the complete training set as reference
sample, using the usual bootstrap of the test set.
"""
import os

import numpy as np
import pandas as pd

from common import parse_args, results_dir, load_split, prepare, fit_sbkm, evaluate, describe, interval, save_summary, TIME, EVENT, SEED

args = parse_args(__doc__,
                  n={'type': int, 'default': None, 'help': 'subsample size (without replacement); default: bootstrap of the full training set'},
                  n_fits={'type': int, 'default': 200, 'help': 'number of resamples of the training set'},
                  similarity={'nargs': '+', 'default': ['EX', 'FR'], 'help': 'similarity functions to run'})
output = results_dir(args, 'train_bootstrap' if args.n is None else f'train_bootstrap_{args.n}')

train, valid, test = load_split()
X_train, y_train, X_valid, y_valid, X_test, y_test = prepare(train, valid, test)

# As in the original notebooks, each resampled fit is evaluated on the
# validation set only: a resample may not contain the largest training
# time, and the IPCW weights of the Brier score cannot then be evaluated
# at the largest test times.
columns = ['w1', 'w2', 'Train CI', 'Valid CI', 'Train BS', 'Valid BS']
rows = []
for similarity_fn in args.similarity:
    print(f'\n### similarity = {similarity_fn}')
    rng = np.random.RandomState(seed=SEED)
    results = []
    for bootstrap_idx in range(args.n_fits):
        if args.n is None:
            indices = rng.choice(X_train.shape[0], size=X_train.shape[0], replace=True)
        else:
            indices = rng.choice(X_train.shape[0], size=args.n, replace=False)
        _X_train = X_train.iloc[indices].reset_index(drop=True)
        _y_train = y_train.iloc[indices].reset_index(drop=True)
        print(f'{bootstrap_idx}: ', end='')
        sbkm = fit_sbkm(_X_train, _y_train, args, similarity_fn=similarity_fn)
        valid_summary = sbkm.print_summary(X_valid.values, y_valid[TIME].values, y_valid[EVENT].values)
        results.append({'w1': sbkm.weights[0], 'w2': sbkm.weights[1],
                        'Train CI': sbkm.concordance_index_, 'Train BS': sbkm.brier_score_,
                        'Valid CI': valid_summary['Test CI'][0], 'Valid BS': valid_summary['Test BS'][0]})
    results = pd.DataFrame(results)
    results.to_csv(os.path.join(output, f'{similarity_fn.lower()}.csv'), index=False)

    stats = describe(results, columns)
    row = {'similarity': similarity_fn, 'n': X_train.shape[0] if args.n is None else args.n}
    for column in columns:
        row[column], row[column + ' low'], row[column + ' high'] = interval(stats, column)

    # Test metrics with the mean weights
    print('mean weights: ', end='')
    sbkm = fit_sbkm(X_train, y_train, args, similarity_fn=similarity_fn, weights=results[['w1', 'w2']].mean().values)
    summary, bootstrap = evaluate(sbkm, X_valid, y_valid, X_test, y_test, args)
    bootstrap.to_csv(os.path.join(output, f'{similarity_fn.lower()}_mean.csv'), index=False)
    for column in ['Test CI', 'Test BS']:
        row[column], row[column + ' low'], row[column + ' high'] = summary[column], summary[column + ' low'], summary[column + ' high']
    rows.append(row)

save_summary(rows, os.path.join(output, 'summary.csv'))
