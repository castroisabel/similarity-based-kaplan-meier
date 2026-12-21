"""
Invariance of the estimated weights with respect to the initial guess
(Table `chuteinicial` of the paper): the SBKM is fitted 200 times with
random initial guesses drawn uniformly from {0, ..., 1000} and evaluated
on the whole test set.
"""
import os

import numpy as np
import pandas as pd

from common import parse_args, results_dir, load_split, prepare, fit_sbkm, describe, interval, save_summary, TIME, EVENT, SEED

args = parse_args(__doc__, n_fits={'type': int, 'default': 200, 'help': 'number of random initial guesses'})
output = results_dir(args, 'initial_guess')

train, valid, test = load_split()
X_train, y_train, X_valid, y_valid, X_test, y_test = prepare(train, valid, test)

rows = []
for similarity_fn in ['EX', 'FR']:
    print(f'\n### similarity = {similarity_fn}')
    np.random.seed(SEED)
    results = []
    for i in range(args.n_fits):
        w0 = np.random.randint(0, 1001, size=(X_train.shape[1]))
        sbkm = fit_sbkm(X_train, y_train, args, similarity_fn=similarity_fn, w0=w0)
        result = sbkm.print_summary(X_test.values, y_test[TIME].values, y_test[EVENT].values)
        result['w0'] = str(w0)
        result['w1'], result['w2'] = sbkm.weights
        results.append(result)
    results = pd.concat(results, ignore_index=True)
    results.to_csv(os.path.join(output, f'{similarity_fn.lower()}.csv'), index=False)

    stats = describe(results, ['w1', 'w2', 'Train CI', 'Test CI', 'Train BS', 'Test BS'])
    row = {'similarity': similarity_fn}
    for column in ['w1', 'w2', 'Train CI', 'Test CI', 'Train BS', 'Test BS']:
        row[column], row[column + ' low'], row[column + ' high'] = interval(stats, column)
    rows.append(row)

save_summary(rows, os.path.join(output, 'summary.csv'))
