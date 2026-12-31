"""
Censoring rate (Table `pesos_c` and Figure `credit-censoring-rate` of the
paper): training samples of size 250 with censoring rates from 5% to 50%
are built by sampling censored and uncensored observations separately,
and the SBKM with the EX similarity function is fitted on each of them.
The first version of the paper also used a rate of 60%, which can be
reproduced with `--rates 0.05 0.1 0.2 0.3 0.4 0.5 0.6`.

Each fit is evaluated in two ways:

- on the usual bootstrap of the test set, which keeps the censoring rate
  of the original data (about 30%). This is the design of the first
  version of the paper. The Brier score weights the test observations by
  the censoring distribution of the training sample, so here the weights
  come from a censoring distribution that is not the one of the test set;
- on a bootstrap of the test set with the same censoring rate as the
  training sample (Table `censoring_matched` and Figure
  `credit-censoring-rate-matched`), obtained by resampling censored and
  uncensored test observations separately. The Kaplan-Meier estimator
  fitted on the same training sample is evaluated on the same resamples
  and recorded in the summary, as a reference for the Brier score at each
  censoring rate.
"""
import os

import numpy as np
import pandas as pd

from common import parse_args, results_dir, load_split, prepare, fit_sbkm, evaluate, describe, interval, save_summary, TIME, EVENT, SEED

args = parse_args(__doc__, rates={'type': float, 'nargs': '+', 'default': [0.05, 0.1, 0.2, 0.3, 0.4, 0.5], 'help': 'censoring rates of the training samples'})
output = results_dir(args, 'censored')


def censored_data(data, perc=0.5, n=250):
    censored_data = data[data[EVENT] == 0]
    num_censored = round(n*perc)
    uncensored_data = data[data[EVENT] == 1]
    num_uncensored = n-num_censored

    uncensored_data = uncensored_data.sample(n=num_uncensored, random_state=SEED)
    censored_data = censored_data.sample(n=num_censored, random_state=SEED)

    final_data = pd.concat([censored_data, uncensored_data])
    print(f'Censored: {num_censored} Failures: {num_uncensored} Size: {final_data.shape[0]} Censoring rate: {num_censored/final_data.shape[0]}')
    return final_data


def matched_bootstrap(model, X_test, y_test, perc):
    """
    Bootstrap of the test set in which every resample has the censoring
    rate perc. The same seed gives the same resamples for every model.
    """
    return model.bootstrap_summary(X_test.values, y_test[TIME].values, y_test[EVENT].values,
                                   n_samples=args.n_bootstrap, seed=SEED, censoring_rate=perc)


train, valid, test = load_split()

rows = []
for perc in args.rates:
    print(f'\n### censoring rate = {perc}')
    sample = censored_data(train, perc)
    X_train, y_train, X_valid, y_valid, X_test, y_test = prepare(sample, valid, test)
    sbkm = fit_sbkm(X_train, y_train, args, similarity_fn='EX')
    summary, bootstrap = evaluate(sbkm, X_valid, y_valid, X_test, y_test, args)
    bootstrap.to_csv(os.path.join(output, f'{perc}.csv'), index=False)

    # Test set resampled with the censoring rate of the training sample
    km = fit_sbkm(X_train, y_train, args, similarity_fn='EX', weights=np.zeros(X_train.shape[1]))
    matched = matched_bootstrap(sbkm, X_test, y_test, perc)
    km_matched = matched_bootstrap(km, X_test, y_test, perc)
    matched['KM BS'] = km_matched['Test BS']
    matched['BS difference'] = matched['Test BS'] - matched['KM BS']
    matched.to_csv(os.path.join(output, f'matched_{perc}.csv'), index=False)
    stats = describe(matched, ['Test CI', 'Test BS', 'KM BS', 'BS difference', 'SD'])
    for column, name in [('Test CI', 'Matched CI'), ('Test BS', 'Matched BS'), ('KM BS', 'Matched KM BS'),
                         ('BS difference', 'Matched BS difference'), ('SD', 'Matched SD')]:
        summary[name], summary[name + ' low'], summary[name + ' high'] = interval(stats, column)

    rows.append({'censoring_rate': perc, **summary})

save_summary(rows, os.path.join(output, 'summary.csv'))
