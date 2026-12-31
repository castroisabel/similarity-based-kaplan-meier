"""
Distance metric (Tables `pesos_q`, `pesos_p` and `dmpxdep` of the paper):
the weighted Euclidean distance raised to q, and the weighted Minkowski
distance with exponent p, for the EX and FR similarity functions.

With the EX function and p < 1 the distance grows so quickly that the
similarity underflows to zero for distant pairs, which empties the weighted
risk set of some individuals and produces NaN. These combinations are
recorded as missing, as in the paper.
"""
import os
import warnings

import numpy as np

from common import parse_args, results_dir, load_split, prepare, fit_sbkm, evaluate, save_summary

args = parse_args(__doc__)
output = results_dir(args, 'distance')

train, valid, test = load_split()
X_train, y_train, X_valid, y_valid, X_test, y_test = prepare(train, valid, test)

configurations = ([('WED', 'q', q) for q in [0.25, 0.5, 1.0, 2.0, 4.0]] +
                  [('WMD', 'p', p) for p in [0.25, 0.5, 1.0, 2.0, 4.0]])

rows = []
for distance, parameter, value in configurations:
    for similarity_fn in ['EX', 'FR']:
        print(f'\n### {distance}, {parameter} = {value}, similarity = {similarity_fn}')
        kwargs = {'q': value} if parameter == 'q' else {'p': value}
        row = {'distance': distance, 'parameter': parameter, 'value': value, 'similarity': similarity_fn}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                sbkm = fit_sbkm(X_train, y_train, args, similarity_fn=similarity_fn, **kwargs)
                if not np.all(np.isfinite(sbkm.weights)) or not np.isfinite(sbkm.brier_score_):
                    raise FloatingPointError('weighted risk set empty for some individuals')
                summary, bootstrap = evaluate(sbkm, X_valid, y_valid, X_test, y_test, args)
            bootstrap.to_csv(os.path.join(output, f'{distance.lower()}_{parameter}{value}_{similarity_fn.lower()}.csv'), index=False)
            row.update(summary)
        except (FloatingPointError, ValueError) as error:
            print(f'Skipped: {error}')
        rows.append(row)

save_summary(rows, os.path.join(output, 'summary.csv'))
