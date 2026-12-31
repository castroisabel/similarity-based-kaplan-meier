"""
Weight normalization (Table `pesos_norm` and Figure `norm-ex-fr` of the
paper): estimated weights, variability of the estimated failure times and
performance metrics for sum(w) in {1, 10, 100, 1000} and the EX and FR
similarity functions.
"""
import os

from common import parse_args, results_dir, load_split, prepare, fit_sbkm, evaluate, save_summary

args = parse_args(__doc__)
output = results_dir(args, 'norm')

train, valid, test = load_split()
X_train, y_train, X_valid, y_valid, X_test, y_test = prepare(train, valid, test)

rows = []
for normalization in [1, 10, 100, 1000]:
    for similarity_fn in ['EX', 'FR']:
        print(f'\n### sum(w) = {normalization}, similarity = {similarity_fn}')
        sbkm = fit_sbkm(X_train, y_train, args, similarity_fn=similarity_fn, normalization=normalization)
        summary, bootstrap = evaluate(sbkm, X_valid, y_valid, X_test, y_test, args)
        bootstrap.to_csv(os.path.join(output, f'{similarity_fn.lower()}_{normalization}.csv'), index=False)
        rows.append({'normalization': normalization, 'similarity': similarity_fn, **summary})

save_summary(rows, os.path.join(output, 'summary.csv'))
