"""
Sampling (Table `namostras` of the paper): the SBKM with the EX similarity
function is fitted on training subsamples of size n in {25, 50, 100, 250}
and on the complete training set, keeping the validation and test sets
fixed.

The subsamples are drawn without replacement with seed 42, except n = 250,
which was drawn with seed 2 in the original notebooks (the same subsample
is used by 07_baseline_models.py with --n 250).
"""
import os

from common import parse_args, results_dir, load_split, prepare, fit_sbkm, evaluate, save_summary, SEED

args = parse_args(__doc__)
output = results_dir(args, 'sampling')

SAMPLE_SEEDS = {25: SEED, 50: SEED, 100: SEED, 250: 2}

train, valid, test = load_split()

rows = []
for n in [25, 50, 100, 250, None]:
    sample = train if n is None else train.sample(n=n, replace=False, random_state=SAMPLE_SEEDS[n])
    print(f'\n### n = {sample.shape[0]}')
    X_train, y_train, X_valid, y_valid, X_test, y_test = prepare(sample, valid, test)
    sbkm = fit_sbkm(X_train, y_train, args, similarity_fn='EX')
    summary, bootstrap = evaluate(sbkm, X_valid, y_valid, X_test, y_test, args)
    bootstrap.to_csv(os.path.join(output, f'{sample.shape[0]}.csv'), index=False)
    rows.append({'n': sample.shape[0], **summary})

save_summary(rows, os.path.join(output, 'summary.csv'))
