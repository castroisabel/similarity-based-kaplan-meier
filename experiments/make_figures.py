"""
Builds the figures of the paper from the bootstrap rows written by the
experiment scripts. The figures are saved in
data/results/<likelihood>/figures/ with the file names used in the paper.
Boxes show the quartiles and whiskers the 2.5th and 97.5th percentiles of
the bootstrap distribution.
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from common import parse_args, results_dir  # noqa: E402

args = parse_args(__doc__)
results = results_dir(args)
output = results_dir(args, 'figures')

plt.rcParams['axes.titlesize'] = 25
plt.rcParams['xtick.labelsize'] = 18
plt.rcParams['ytick.labelsize'] = 18
plt.rcParams['axes.labelsize'] = 22
plt.rcParams['legend.fontsize'] = 22
plt.rcParams['figure.figsize'] = (18, 8)

SIMILARITY_COLORS = {'EX': 'whitesmoke', 'FR': 'dimgray'}
SET_COLORS = {'Train': 'whitesmoke', 'Validation': 'darkgrey', 'Test': 'dimgrey'}
WHISKERS = (2.5, 97.5)


def read(*parts, **columns):
    """
    Reads the bootstrap rows of one configuration and adds the given
    columns. Returns None if the experiment has not been run (or failed).
    """
    path = os.path.join(results, *parts)
    if not os.path.exists(path):
        return None
    data = pd.read_csv(path)
    for name, value in columns.items():
        data[name] = value
    return data


def concat(frames):
    frames = [frame for frame in frames if frame is not None]
    return pd.concat(frames, ignore_index=True) if frames else None


def save(fig, name):
    path = os.path.join(output, name)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('saved', path)


def metrics_by(data, x, xlabel, name, legend_loc=('best', 'best')):
    """
    CI and IBS on the test set for each value of x and similarity function.
    legend_loc gives the position of the legend in each of the two panels.
    """
    if data is None:
        print(f'{name}: no results yet')
        return
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    sns.boxplot(ax=axes[0], data=data, x=x, y='Test CI', hue='s', hue_order=['EX', 'FR'], palette=SIMILARITY_COLORS, fill=True, gap=.1, linewidth=2, whis=WHISKERS)
    axes[0].set_ylabel('CI')
    sns.boxplot(ax=axes[1], data=data, x=x, y='Test BS', hue='s', hue_order=['EX', 'FR'], palette=SIMILARITY_COLORS, fill=True, gap=.1, linewidth=2, whis=WHISKERS)
    axes[1].set_ylabel('IBS')
    for ax, loc in zip(axes, legend_loc):
        ax.set_xlabel(xlabel)
        legend = ax.legend(title=r'$s_w$', loc=loc)
        legend.get_title().set_fontsize(22)
        ax.grid(False)
    save(fig, name)


def weights(data, name):
    """
    Weights estimated on the resamples of the training set.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.boxplot(ax=axes[0], data=data, x='s', y='w1', fill=False, gap=.5, linewidth=2, color='black', whis=WHISKERS)
    axes[0].set_ylabel(r'$w_1$')
    sns.boxplot(ax=axes[1], data=data, x='s', y='w2', fill=False, gap=.5, linewidth=2, color='black', whis=WHISKERS)
    axes[1].set_ylabel(r'$w_2$')
    for ax in axes:
        ax.set_xlabel(r'$s_w$')
        ax.grid(False)
    save(fig, name)


def train_valid_test(folder, similarities, name):
    """
    CI and IBS in training and validation (one value per resample of the
    training set) and in testing (bootstrap of the test set with the mean
    weights).
    """
    frames = []
    for s in similarities:
        fits = read(folder, f'{s.lower()}.csv', s=s)
        test = read(folder, f'{s.lower()}_mean.csv', s=s)
        if fits is None or test is None:
            print(f'{name}: no results yet')
            return None
        frames.append(fits[['Train CI', 'Train BS', 's']].rename(columns={'Train CI': 'CI', 'Train BS': 'IBS'}).assign(Set='Train'))
        frames.append(fits[['Valid CI', 'Valid BS', 's']].rename(columns={'Valid CI': 'CI', 'Valid BS': 'IBS'}).assign(Set='Validation'))
        frames.append(test[['Test CI', 'Test BS', 's']].rename(columns={'Test CI': 'CI', 'Test BS': 'IBS'}).assign(Set='Test'))
    data = pd.concat(frames, ignore_index=True)

    fig, axes = plt.subplots(1, 2, figsize=(24, 10) if len(similarities) > 1 else (18, 8))
    for ax, metric in zip(axes, ['CI', 'IBS']):
        sns.boxplot(ax=ax, data=data, x='s', y=metric, hue='Set', palette=SET_COLORS, fill=True, gap=.2, linewidth=2, whis=WHISKERS)
        ax.set_ylabel(metric, fontsize=28)
        ax.set_xlabel(r'$s_w$', fontsize=28)
        legend = ax.legend(title='Set')
        legend.get_title().set_fontsize(22)
        ax.tick_params(axis='x', labelsize=26)
        ax.tick_params(axis='y', labelsize=24)
        ax.grid(False)
    save(fig, name)
    return concat([read(folder, f'{s.lower()}.csv', s=s) for s in similarities])


# Toy example: SBKM and KM curves of the 5th patient
curves = read('toy', 'curves.csv')
if curves is not None:
    fig, ax = plt.subplots(figsize=(13, 8))
    times = [0.0] + list(curves['time'])
    ax.step(times, [1.0] + list(curves['KM']), where='post', color='black', label='KM', linewidth=2)
    ax.step(times, [1.0] + list(curves['SBKM']), where='post', linestyle='--', color='red', label='SBKM', linewidth=2)
    ax.set_xlabel(r'$t$')
    ax.set_ylabel(r'$\widehat{S}(t)$')
    ax.set_xlim(-0.5, max(times) + 0.5)
    ax.set_ylim(0, 1.05)
    ax.legend()
    save(fig, 'km-sbkm.png')

# Weight normalization
metrics_by(concat([read('norm', f'{s.lower()}_{n}.csv', norm=n, s=s) for n in [1, 10, 100, 1000] for s in ['EX', 'FR']]),
           'norm', r'$\sum_i w_i$', 'norm-ex-fr.png')

# Distance metric
values = [0.25, 0.5, 1.0, 2.0, 4.0]
metrics_by(concat([read('distance', f'wed_q{q}_{s.lower()}.csv', q=q, s=s) for q in values for s in ['EX', 'FR']]),
           'q', r'$q$', 'q-ex-fr.png', legend_loc=('lower right', 'upper right'))
metrics_by(concat([read('distance', f'wmd_p{p}_{s.lower()}.csv', p=p, s=s) for p in values for s in ['EX', 'FR']]),
           'p', r'$p$', 'p-ex-fr.png', legend_loc=('lower right', 'upper left'))

# Invariance of the estimated weights
fits = train_valid_test('train_bootstrap', ['EX', 'FR'], 'credit-train-valid-test.png')
if fits is not None:
    weights(fits, 'credit-w1-w2.png')
train_valid_test('train_bootstrap_250', ['EX'], 'credit-train-valid-test-250.png')

# Censoring rate: the rates are the ones of the last run of 10_censoring_rate.py
def censoring_figure(prefix, name):
    """
    CI and IBS of the SBKM on the test set for each censoring rate of the
    training sample.
    """
    summary = read('censored', 'summary.csv')
    if summary is None:
        print(f'{name}: no results yet')
        return
    data = concat([read('censored', f'{prefix}{c}.csv', c=c) for c in summary['censoring_rate']])
    if data is None:
        print(f'{name}: no results yet')
        return
    fig, axes = plt.subplots(1, 2, figsize=(22, 8))
    sns.boxplot(ax=axes[0], data=data, x='c', y='Test CI', fill=False, gap=.2, linewidth=1.5, whis=WHISKERS, color='black')
    axes[0].set_ylabel('CI', fontsize=28)
    sns.boxplot(ax=axes[1], data=data, x='c', y='Test BS', fill=False, gap=.2, linewidth=1.5, whis=WHISKERS, color='black')
    axes[1].set_ylabel('IBS', fontsize=28)
    for ax in axes:
        ax.set_xlabel('Censoring rate', fontsize=28)
        ax.tick_params(axis='x', labelsize=22)
        ax.tick_params(axis='y', labelsize=22)
        ax.grid(False)
    save(fig, name)


# Test set with the censoring rate of the original data (first version of the paper)
censoring_figure('', 'credit-censoring-rate.png')
# Test set resampled with the censoring rate of the training sample
censoring_figure('matched_', 'credit-censoring-rate-matched.png')
