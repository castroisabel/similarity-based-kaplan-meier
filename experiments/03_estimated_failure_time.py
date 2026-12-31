"""
Estimated failure time (Table `ci_sd_t` of the paper): concordance index
and variability of the estimated failure times when the risk score is the
mean or the median of the survival curve, for the EX and FR similarity
functions with sum(w) = 100.
"""
import os

from common import parse_args, results_dir, load_split, prepare, fit_sbkm, evaluate, save_summary

args = parse_args(__doc__)
output = results_dir(args, 'mm')

train, valid, test = load_split()
X_train, y_train, X_valid, y_valid, X_test, y_test = prepare(train, valid, test)

rows = []
for similarity_fn in ['EX', 'FR']:
    print(f'\n### similarity = {similarity_fn}')
    sbkm = fit_sbkm(X_train, y_train, args, similarity_fn=similarity_fn)
    for estimated_time in ['mean', 'median']:
        summary, bootstrap = evaluate(sbkm, X_valid, y_valid, X_test, y_test, args, estimated_time=estimated_time)
        bootstrap.to_csv(os.path.join(output, f'{similarity_fn.lower()}_{estimated_time}.csv'), index=False)
        rows.append({'estimated_time': estimated_time, 'similarity': similarity_fn, **summary})

save_summary(rows, os.path.join(output, 'summary.csv'))
