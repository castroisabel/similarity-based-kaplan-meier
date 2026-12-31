"""
Shared helpers for the experiment scripts.

Every script reproduces one block of results of the paper on the CREDIT
data set. The data split, the covariates, the scaling and the bootstrap
protocol are the same used in the original notebooks: two numerical
covariates (`amount` and `installment_rate`) rescaled to [0, 1] with the
training set, and 200 bootstrap resamples of the test set with seed 42.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(ROOT, 'src'))

from sbkm import SimilarityBasedKM  # noqa: E402

DATA = os.path.join(ROOT, 'data', 'processed')
RESULTS = os.path.join(ROOT, 'data', 'results')

SEED = 42
TIME = 'duration'
EVENT = 'full_repaid'
NUMERICAL = ['amount', 'installment_rate']
FEATURES = NUMERICAL
FEATURE_TYPES = ['numerical' for i in range(len(NUMERICAL))]


def parse_args(description, **extra):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--likelihood', choices=['exact', 'legacy'], default='exact',
                        help="'exact' (default) uses S(t_k^- | x_k) in the likelihood, as written in "
                             "the paper; 'legacy' reproduces the likelihood of the first implementation, "
                             "which generated the numbers of the first version of the paper.")
    parser.add_argument('--n-bootstrap', type=int, default=200, help='bootstrap resamples of the test set')
    for name, kwargs in extra.items():
        parser.add_argument('--' + name.replace('_', '-'), **kwargs)
    return parser.parse_args()


def results_dir(args, *parts):
    path = os.path.join(RESULTS, args.likelihood, *parts)
    os.makedirs(path, exist_ok=True)
    return path


def load_split():
    train = pd.read_csv(os.path.join(DATA, 'train.csv'))
    valid = pd.read_csv(os.path.join(DATA, 'validation.csv'))
    test = pd.read_csv(os.path.join(DATA, 'test.csv'))
    print("Train: {}.".format(train.shape))
    print("Valid: {}.".format(valid.shape))
    print("Test: {}.".format(test.shape))
    return train, valid, test


def prepare(train, valid, test, features=FEATURES, numerical=NUMERICAL):
    """
    Selects the covariates, separates X and y and rescales the numerical
    covariates to [0, 1] using the training set.
    """
    X_train = train[features].copy()
    y_train = train[[TIME, EVENT]]
    X_valid = valid[features].copy()
    y_valid = valid[[TIME, EVENT]]
    X_test = test[features].copy()
    y_test = test[[TIME, EVENT]]

    scaler = MinMaxScaler()
    X_train[numerical] = scaler.fit_transform(X_train[numerical])
    X_valid[numerical] = scaler.transform(X_valid[numerical])
    X_test[numerical] = scaler.transform(X_test[numerical])

    return X_train, y_train, X_valid, y_valid, X_test, y_test


def fit_sbkm(X_train, y_train, args, **kwargs):
    """
    Fits the SBKM and prints the elapsed time and the estimated weights.
    """
    sbkm = SimilarityBasedKM()
    start = time.time()
    sbkm.fit(X_train, y_train[TIME], y_train[EVENT], FEATURE_TYPES, 'likelihood',
             legacy=(args.likelihood == 'legacy'), **kwargs)
    end = time.time()
    print("Time: {:.1f}s. Weights: {}".format(end - start, np.round(sbkm.weights, 4)))
    return sbkm


def describe(df, columns):
    """
    Mean and 95% percentile interval of the bootstrap distribution.
    """
    return df[columns].describe(percentiles=[.025, .975]).loc[['mean', '2.5%', '97.5%']]


def interval(stats, column):
    return stats.loc['mean', column], stats.loc['2.5%', column], stats.loc['97.5%', column]


def evaluate(sbkm, X_valid, y_valid, X_test, y_test, args, estimated_time='mean'):
    """
    Train, validation and test metrics of a fitted SBKM, with bootstrap
    intervals on the test set. Returns the summary (one row) and the
    bootstrap rows.
    """
    valid_summary = sbkm.print_summary(X_valid.values, y_valid[TIME].values, y_valid[EVENT].values, estimated_time)
    bootstrap = sbkm.bootstrap_summary(X_test.values, y_test[TIME].values, y_test[EVENT].values,
                                       n_samples=args.n_bootstrap, seed=SEED, estimated_time=estimated_time)
    stats = describe(bootstrap, ['Test CI', 'Test BS', 'SD'])

    summary = {'w1': sbkm.weights[0], 'w2': sbkm.weights[1],
               'Train CI': sbkm.concordance_index_, 'Train BS': sbkm.brier_score_,
               'Valid CI': valid_summary['Test CI'][0], 'Valid BS': valid_summary['Test BS'][0]}
    for column, name in [('Test CI', 'Test CI'), ('Test BS', 'Test BS'), ('SD', 'SD')]:
        mean, low, high = interval(stats, column)
        summary[name] = mean
        summary[name + ' low'] = low
        summary[name + ' high'] = high
    return summary, bootstrap


def save_summary(rows, path):
    summary = pd.DataFrame(rows)
    summary.to_csv(path, index=False)
    print('\nSummary saved to {}'.format(path))
    with pd.option_context('display.width', 200, 'display.max_columns', 30):
        print(summary.round(4))
    return summary
