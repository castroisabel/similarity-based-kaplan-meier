"""
Censoring rate (Table `pesos_c` and Figure `credit-censoring-rate` of the
paper): training samples of size 250 with censoring rates from 5% to 60%
are built by sampling censored and uncensored observations separately,
and the SBKM with the EX similarity function is fitted on each of them.
"""
import os

import pandas as pd

from common import parse_args, results_dir, load_split, prepare, fit_sbkm, evaluate, save_summary, EVENT, SEED

args = parse_args(__doc__)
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


train, valid, test = load_split()

rows = []
for perc in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
    print(f'\n### censoring rate = {perc}')
    sample = censored_data(train, perc)
    X_train, y_train, X_valid, y_valid, X_test, y_test = prepare(sample, valid, test)
    sbkm = fit_sbkm(X_train, y_train, args, similarity_fn='EX')
    summary, bootstrap = evaluate(sbkm, X_valid, y_valid, X_test, y_test, args)
    bootstrap.to_csv(os.path.join(output, f'{perc}.csv'), index=False)
    rows.append({'censoring_rate': perc, **summary})

save_summary(rows, os.path.join(output, 'summary.csv'))
