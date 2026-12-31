"""
Builds the tables of the paper from the summaries written by the
experiment scripts and compares every cell with the value printed in the
first version of the paper, which used the legacy likelihood. Writes, in
data/results/<likelihood>/, tables.md and tables.tex with the reproduced
tables and, in the legacy mode, comparison.md with the cells that differ
from the first version.
"""
import os

import numpy as np
import pandas as pd

from common import parse_args, results_dir

args = parse_args(__doc__)
output = results_dir(args)


def load(*parts):
    path = os.path.join(output, *parts, 'summary.csv')
    if not os.path.exists(path):
        print(f'missing {path}')
        return None
    return pd.read_csv(path)


def triple(row, column):
    return (row[column], row[column + ' low'], row[column + ' high'])


# ---------------------------------------------------------------------------
# Values printed in the first version of the paper. Intervals are (mean, 2.5%, 97.5%).
# ---------------------------------------------------------------------------
PAPER = {
    'pesos_norm': {  # (sum(w), similarity): w1, w2, SD
        (1, 'EX'): {'w1': 0.28, 'w2': 0.72, 'SD': (0.16, 0.14, 0.18)},
        (1, 'FR'): {'w1': 0.38, 'w2': 0.62, 'SD': (0.17, 0.15, 0.19)},
        (10, 'EX'): {'w1': 6.01, 'w2': 3.99, 'SD': (2.72, 2.15, 3.32)},
        (10, 'FR'): {'w1': 5.64, 'w2': 4.36, 'SD': (1.20, 1.04, 1.34)},
        (100, 'EX'): {'w1': 75.65, 'w2': 24.35, 'SD': (7.60, 6.69, 8.47)},
        (100, 'FR'): {'w1': 65.09, 'w2': 34.91, 'SD': (3.43, 3.06, 3.73)},
        (1000, 'EX'): {'w1': 953.83, 'w2': 46.17, 'SD': (9.43, 8.30, 10.33)},
        (1000, 'FR'): {'w1': 763.58, 'w2': 236.42, 'SD': (6.05, 5.53, 6.53)},
    },
    'ci_sd_t': {  # (estimated time, similarity): Test CI, SD
        ('mean', 'EX'): {'Test CI': (0.772, 0.738, 0.805), 'SD': (7.60, 6.69, 8.47)},
        ('mean', 'FR'): {'Test CI': (0.773, 0.741, 0.806), 'SD': (3.43, 3.06, 3.73)},
        ('median', 'EX'): {'Test CI': (0.763, 0.727, 0.797), 'SD': (8.13, 7.01, 9.33)},
        ('median', 'FR'): {'Test CI': (0.761, 0.725, 0.795), 'SD': (3.49, 3.15, 3.82)},
    },
    'pesos_q': {  # (q, similarity): w1, w2, SD
        (0.25, 'EX'): {'w1': 52.27, 'w2': 47.72, 'SD': (1.64, 1.49, 1.77)},
        (0.25, 'FR'): {'w1': 49.91, 'w2': 50.09, 'SD': (0.64, 0.60, 0.68)},
        (0.5, 'EX'): {'w1': 64.56, 'w2': 35.44, 'SD': (4.10, 4.27, 5.54)},
        (0.5, 'FR'): {'w1': 56.24, 'w2': 43.75, 'SD': (1.44, 1.31, 1.55)},
        (1.0, 'EX'): {'w1': 75.65, 'w2': 24.35, 'SD': (7.60, 6.69, 8.47)},
        (1.0, 'FR'): {'w1': 65.09, 'w2': 34.91, 'SD': (3.43, 3.06, 3.73)},
        (2.0, 'EX'): {'w1': 83.99, 'w2': 16.01, 'SD': (8.24, 7.32, 9.11)},
        (2.0, 'FR'): {'w1': 74.22, 'w2': 25.78, 'SD': (6.60, 5.77, 7.35)},
        (4.0, 'FR'): {'w1': 82.22, 'w2': 17.78, 'SD': (7.97, 7.02, 8.83)},
    },
    'pesos_p': {  # (p, similarity): w1, w2, SD
        (0.25, 'FR'): {'w1': 88.23, 'w2': 11.77, 'SD': (6.83, 6.15, 7.62)},
        (0.5, 'FR'): {'w1': 85.01, 'w2': 14.99, 'SD': (5.79, 5.24, 6.46)},
        (1.0, 'EX'): {'w1': 89.49, 'w2': 10.51, 'SD': (9.79, 8.57, 10.78)},
        (1.0, 'FR'): {'w1': 66.74, 'w2': 33.26, 'SD': (3.28, 3.06, 3.51)},
        (2.0, 'EX'): {'w1': 64.56, 'w2': 35.44, 'SD': (4.91, 4.27, 5.55)},
        (2.0, 'FR'): {'w1': 56.25, 'w2': 43.75, 'SD': (1.44, 1.31, 1.55)},
        (4.0, 'EX'): {'w1': 54.90, 'w2': 45.10, 'SD': (1.48, 1.29, 1.64)},
        (4.0, 'FR'): {'w1': 53.58, 'w2': 46.42, 'SD': (0.72, 0.65, 0.78)},
    },
    'dmpxdep': {  # (distance, value, similarity): Test CI, Test BS
        ('WMD', 0.25, 'FR'): {'Test CI': (0.702, 0.658, 0.745), 'Test BS': (0.142, 0.122, 0.168)},
        ('WMD', 0.5, 'FR'): {'Test CI': (0.718, 0.671, 0.759), 'Test BS': (0.138, 0.119, 0.165)},
        ('WMD', 1.0, 'EX'): {'Test CI': (0.748, 0.708, 0.781), 'Test BS': (0.134, 0.112, 0.160)},
        ('WMD', 1.0, 'FR'): {'Test CI': (0.744, 0.704, 0.778), 'Test BS': (0.146, 0.125, 0.172)},
        ('WMD', 2.0, 'EX'): {'Test CI': (0.770, 0.737, 0.802), 'Test BS': (0.136, 0.116, 0.159)},
        ('WMD', 2.0, 'FR'): {'Test CI': (0.750, 0.711, 0.783), 'Test BS': (0.162, 0.138, 0.190)},
        ('WMD', 4.0, 'EX'): {'Test CI': (0.767, 0.735, 0.798), 'Test BS': (0.162, 0.139, 0.190)},
        ('WMD', 4.0, 'FR'): {'Test CI': (0.746, 0.709, 0.778), 'Test BS': (0.170, 0.145, 0.198)},
        ('WED', 0.25, 'EX'): {'Test CI': (0.754, 0.717, 0.787), 'Test BS': (0.160, 0.136, 0.188)},
        ('WED', 0.25, 'FR'): {'Test CI': (0.712, 0.672, 0.748), 'Test BS': (0.171, 0.146, 0.199)},
        ('WED', 0.5, 'EX'): {'Test CI': (0.770, 0.737, 0.802), 'Test BS': (0.136, 0.116, 0.159)},
        ('WED', 0.5, 'FR'): {'Test CI': (0.750, 0.711, 0.783), 'Test BS': (0.162, 0.138, 0.190)},
        ('WED', 1.0, 'EX'): {'Test CI': (0.772, 0.738, 0.805), 'Test BS': (0.125, 0.107, 0.146)},
        ('WED', 1.0, 'FR'): {'Test CI': (0.773, 0.741, 0.806), 'Test BS': (0.145, 0.124, 0.170)},
        ('WED', 2.0, 'EX'): {'Test CI': (0.773, 0.738, 0.807), 'Test BS': (0.124, 0.105, 0.146)},
        ('WED', 2.0, 'FR'): {'Test CI': (0.771, 0.737, 0.805), 'Test BS': (0.128, 0.110, 0.149)},
        ('WED', 4.0, 'FR'): {'Test CI': (0.772, 0.737, 0.806), 'Test BS': (0.125, 0.106, 0.146)},
    },
    'chuteinicial': {  # similarity: w1, w2, Test CI, Test BS
        ('EX',): {'w1': (75.65, 75.64, 75.65), 'w2': (24.35, 24.35, 24.36), 'Test CI': (0.774, 0.774, 0.774), 'Test BS': (0.125, 0.125, 0.125)},
        ('FR',): {'w1': (65.09, 65.08, 65.09), 'w2': (34.91, 34.91, 34.92), 'Test CI': (0.775, 0.775, 0.775), 'Test BS': (0.136, 0.136, 0.136)},
    },
    'metricasmodelos': {  # model: Train CI, Train BS, Valid CI, Valid BS, Test CI, Test BS
        ('KM',): {'Test CI': (0.500, 0.500, 0.500), 'Test BS': (0.170, 0.146, 0.198)},
        ('SBKM',): {'Train CI': 0.770, 'Train BS': 0.111, 'Valid CI': 0.777, 'Valid BS': 0.121, 'Test CI': (0.772, 0.738, 0.805), 'Test BS': (0.125, 0.107, 0.146)},
        ('COX',): {'Train CI': 0.770, 'Train BS': 0.123, 'Valid CI': 0.788, 'Valid BS': 0.116, 'Test CI': (0.775, 0.738, 0.808), 'Test BS': (0.118, 0.102, 0.137)},
        ('EN-COX',): {'Train CI': 0.769, 'Train BS': 0.123, 'Valid CI': 0.789, 'Valid BS': 0.117, 'Test CI': (0.774, 0.739, 0.808), 'Test BS': (0.118, 0.102, 0.138)},
        ('WEIBULL',): {'Train CI': 0.770, 'Train BS': 0.121, 'Valid CI': 0.789, 'Valid BS': 0.113, 'Test CI': (0.776, 0.735, 0.806), 'Test BS': (0.115, 0.098, 0.139)},
        ('ST',): {'Train CI': 0.764, 'Train BS': 0.124, 'Valid CI': 0.789, 'Valid BS': 0.128, 'Test CI': (0.722, 0.688, 0.758), 'Test BS': (0.130, 0.110, 0.155)},
        ('RSF',): {'Train CI': 0.789, 'Train BS': 0.118, 'Valid CI': 0.793, 'Valid BS': 0.122, 'Test CI': (0.762, 0.724, 0.798), 'Test BS': (0.128, 0.110, 0.151)},
        ('GB-COX',): {'Train CI': 0.873, 'Train BS': 0.080, 'Valid CI': 0.807, 'Valid BS': 0.121, 'Test CI': (0.726, 0.681, 0.767), 'Test BS': (0.137, 0.113, 0.166)},
    },
    'namostras': {  # n: Train CI, Train BS, Valid CI, Valid BS, Test CI, Test BS
        (25,): {'Train CI': 0.888, 'Train BS': 0.034, 'Valid CI': 0.646, 'Valid BS': 0.121, 'Test CI': (0.605, 0.551, 0.655), 'Test BS': (0.247, 0.212, 0.278)},
        (50,): {'Train CI': 0.778, 'Train BS': 0.115, 'Valid CI': 0.644, 'Valid BS': 0.260, 'Test CI': (0.643, 0.589, 0.690), 'Test BS': (0.173, 0.155, 0.192)},
        (100,): {'Train CI': 0.811, 'Train BS': 0.108, 'Valid CI': 0.752, 'Valid BS': 0.174, 'Test CI': (0.751, 0.712, 0.784), 'Test BS': (0.127, 0.115, 0.143)},
        (250,): {'Train CI': 0.755, 'Train BS': 0.108, 'Valid CI': 0.776, 'Valid BS': 0.137, 'Test CI': (0.762, 0.727, 0.794), 'Test BS': (0.121, 0.103, 0.143)},
        (560,): {'Train CI': 0.770, 'Train BS': 0.111, 'Valid CI': 0.777, 'Valid BS': 0.121, 'Test CI': (0.772, 0.738, 0.805), 'Test BS': (0.125, 0.107, 0.146)},
    },
    'metricasmodelos250': {
        ('KM',): {'Test CI': (0.500, 0.500, 0.500), 'Test BS': (0.179, 0.157, 0.206)},
        ('SBKM',): {'Train CI': 0.755, 'Train BS': 0.108, 'Valid CI': 0.776, 'Valid BS': 0.128, 'Test CI': (0.762, 0.737, 0.794), 'Test BS': (0.121, 0.103, 0.143)},
        ('COX',): {'Train CI': 0.758, 'Train BS': 0.115, 'Valid CI': 0.788, 'Valid BS': 0.120, 'Test CI': (0.773, 0.738, 0.807), 'Test BS': (0.118, 0.104, 0.137)},
        ('EN-COX',): {'Train CI': 0.757, 'Train BS': 0.114, 'Valid CI': 0.788, 'Valid BS': 0.121, 'Test CI': (0.773, 0.737, 0.807), 'Test BS': (0.119, 0.104, 0.136)},
        ('WEIBULL',): {'Train CI': 0.758, 'Train BS': 0.112, 'Valid CI': 0.789, 'Valid BS': 0.118, 'Test CI': (0.773, 0.738, 0.805), 'Test BS': (0.116, 0.099, 0.136)},
        ('ST',): {'Train CI': 0.681, 'Train BS': 0.676, 'Valid CI': 0.116, 'Valid BS': 0.131, 'Test CI': (0.658, 0.612, 0.694), 'Test BS': (0.136, 0.115, 0.160)},
        ('RSF',): {'Train CI': 0.804, 'Train BS': 0.110, 'Valid CI': 0.763, 'Valid BS': 0.126, 'Test CI': (0.741, 0.704, 0.776), 'Test BS': (0.127, 0.113, 0.144)},
        ('GB-COX',): {'Train CI': 0.871, 'Train BS': 0.079, 'Valid CI': 0.744, 'Valid BS': 0.141, 'Test CI': (0.709, 0.668, 0.748), 'Test BS': (0.140, 0.118, 0.166)},
    },
    'pesosci250': {  # n: w1, w2
        (250,): {'w1': (71.93, 67.24, 76.40), 'w2': (28.07, 23.60, 32.76)},
        (560,): {'w1': (72.68, 66.16, 78.88), 'w2': (27.32, 21.12, 33.84)},
    },
    'pesos_c': {  # censoring rate: w1, w2, SD
        (0.05,): {'w1': 78.90, 'w2': 21.10, 'SD': (6.18, 5.12, 7.15)},
        (0.1,): {'w1': 76.43, 'w2': 23.57, 'SD': (6.44, 5.37, 7.50)},
        (0.2,): {'w1': 70.83, 'w2': 29.17, 'SD': (7.21, 6.08, 8.31)},
        (0.3,): {'w1': 72.91, 'w2': 27.09, 'SD': (8.43, 7.25, 9.48)},
        (0.4,): {'w1': 70.93, 'w2': 29.07, 'SD': (8.60, 7.57, 9.63)},
        (0.5,): {'w1': 70.47, 'w2': 29.53, 'SD': (8.96, 8.00, 9.85)},
        (0.6,): {'w1': 73.46, 'w2': 26.54, 'SD': (8.60, 7.60, 9.38)},
    },
}

KEY_NAMES = {
    'pesos_norm': ['sum(w)', 's_w'], 'ci_sd_t': ['t_hat', 's_w'], 'pesos_q': ['q', 's_w'], 'pesos_p': ['p', 's_w'],
    'dmpxdep': ['d_w', 'p or q', 's_w'], 'chuteinicial': ['s_w'], 'metricasmodelos': ['Model'], 'namostras': ['n'],
    'metricasmodelos250': ['Model'], 'pesosci250': ['n'], 'pesos_c': ['Censoring rate'], 'censoring_matched': ['Censoring rate'],
}

DECIMALS = {'w1': 2, 'w2': 2, 'SD': 2}  # everything else is printed with 3 decimals

# Models of the baseline tables of the paper, in the order of the paper
PAPER_MODELS = ['KM', 'SBKM', 'COX', 'EN-COX', 'WEIBULL', 'ST', 'RSF', 'GB-COX']


# ---------------------------------------------------------------------------
# Reproduced values, in the same layout
# ---------------------------------------------------------------------------
def reproduced():
    tables = {}

    norm = load('norm')
    if norm is not None:
        tables['pesos_norm'] = {(int(r['normalization']), r['similarity']): {'w1': r['w1'], 'w2': r['w2'], 'SD': triple(r, 'SD')}
                                for _, r in norm.iterrows()}

    mm = load('mm')
    if mm is not None:
        tables['ci_sd_t'] = {(r['estimated_time'], r['similarity']): {'Test CI': triple(r, 'Test CI'), 'SD': triple(r, 'SD')}
                             for _, r in mm.iterrows()}

    distance = load('distance')
    if distance is not None:
        done = distance.dropna(subset=['w1'])
        tables['pesos_q'] = {(float(r['value']), r['similarity']): {'w1': r['w1'], 'w2': r['w2'], 'SD': triple(r, 'SD')}
                             for _, r in done[done['parameter'] == 'q'].iterrows()}
        tables['pesos_p'] = {(float(r['value']), r['similarity']): {'w1': r['w1'], 'w2': r['w2'], 'SD': triple(r, 'SD')}
                             for _, r in done[done['parameter'] == 'p'].iterrows()}
        tables['dmpxdep'] = {(r['distance'], float(r['value']), r['similarity']): {'Test CI': triple(r, 'Test CI'), 'Test BS': triple(r, 'Test BS')}
                             for _, r in done.iterrows()}

    guess = load('initial_guess')
    if guess is not None:
        tables['chuteinicial'] = {(r['similarity'],): {c: triple(r, c) for c in ['w1', 'w2', 'Test CI', 'Test BS']}
                                  for _, r in guess.iterrows()}

    for name, folder in [('metricasmodelos', 'models'), ('metricasmodelos250', 'models_250')]:
        models = load(folder)
        if models is not None:
            tables[name] = {}
            models = models.set_index('model')
            for model in PAPER_MODELS:
                if model not in models.index:
                    continue
                r = models.loc[model]
                cells = {'Test CI': triple(r, 'Test CI'), 'Test BS': triple(r, 'Test BS')}
                if model != 'KM':
                    cells.update({c: r[c] for c in ['Train CI', 'Train BS', 'Valid CI', 'Valid BS']})
                tables[name][(model,)] = cells

    sampling = load('sampling')
    if sampling is not None:
        tables['namostras'] = {(int(r['n']),): {'Train CI': r['Train CI'], 'Train BS': r['Train BS'], 'Valid CI': r['Valid CI'], 'Valid BS': r['Valid BS'],
                                                'Test CI': triple(r, 'Test CI'), 'Test BS': triple(r, 'Test BS')}
                               for _, r in sampling.iterrows()}

    tables['pesosci250'] = {}
    for folder in ['train_bootstrap_250', 'train_bootstrap']:
        boot = load(folder)
        if boot is not None:
            r = boot[boot['similarity'] == 'EX'].iloc[0]
            tables['pesosci250'][(int(r['n']),)] = {'w1': triple(r, 'w1'), 'w2': triple(r, 'w2')}

    censored = load('censored')
    if censored is not None:
        tables['pesos_c'] = {(float(r['censoring_rate']),): {'w1': r['w1'], 'w2': r['w2'], 'SD': triple(r, 'SD')}
                             for _, r in censored.iterrows()}
        if 'Matched CI' in censored.columns:
            # Test set resampled with the censoring rate of the training sample (not in the first version of the paper)
            tables['censoring_matched'] = {(float(r['censoring_rate']),): {'Test CI': triple(r, 'Matched CI'), 'Test BS': triple(r, 'Matched BS'),
                                                                         'KM BS': triple(r, 'Matched KM BS'),
                                                                         'BS difference': triple(r, 'Matched BS difference')}
                                           for _, r in censored.iterrows()}

    return tables


# ---------------------------------------------------------------------------
# Formatting and comparison
# ---------------------------------------------------------------------------
def fmt(value, decimals):
    if value is None:
        return '-'
    if isinstance(value, tuple):
        return '{:.{d}f} ({:.{d}f}, {:.{d}f})'.format(*value, d=decimals)
    return '{:.{d}f}'.format(value, d=decimals)


def markdown(name, table, columns):
    keys = KEY_NAMES[name]
    lines = ['| ' + ' | '.join(keys + columns) + ' |', '|' + '---|' * (len(keys) + len(columns))]
    for key, cells in table.items():
        values = [fmt(cells.get(column), DECIMALS.get(column, 3)) for column in columns]
        lines.append('| ' + ' | '.join([str(k) for k in key] + values) + ' |')
    return '\n'.join(lines)


def differences(name, paper, ours):
    """
    Cells whose reproduced value, rounded as in the paper, differs from the
    printed value by more than one unit of the last printed digit.
    """
    rows = []
    for key, cells in paper.items():
        if key not in ours:
            rows.append({'table': name, 'row': key, 'cell': '*', 'paper': 'present', 'reproduced': 'missing'})
            continue
        for column, value in cells.items():
            mine = ours[key].get(column)
            decimals = DECIMALS.get(column, 3)
            tolerance = 1.5 * 10**(-decimals)
            if mine is None:
                rows.append({'table': name, 'row': key, 'cell': column, 'paper': fmt(value, decimals), 'reproduced': '-'})
                continue
            a = np.atleast_1d(np.array(value, dtype=float))
            b = np.atleast_1d(np.array(mine, dtype=float))
            if np.any(np.abs(a - b) > tolerance):
                rows.append({'table': name, 'row': key, 'cell': column, 'paper': fmt(value, decimals), 'reproduced': fmt(mine, decimals)})
    return rows


COLUMNS = {
    'pesos_norm': ['w1', 'w2', 'SD'], 'ci_sd_t': ['Test CI', 'SD'], 'pesos_q': ['w1', 'w2', 'SD'], 'pesos_p': ['w1', 'w2', 'SD'],
    'dmpxdep': ['Test CI', 'Test BS'], 'chuteinicial': ['w1', 'w2', 'Test CI', 'Test BS'],
    'metricasmodelos': ['Train CI', 'Train BS', 'Valid CI', 'Valid BS', 'Test CI', 'Test BS'],
    'namostras': ['Train CI', 'Train BS', 'Valid CI', 'Valid BS', 'Test CI', 'Test BS'],
    'metricasmodelos250': ['Train CI', 'Train BS', 'Valid CI', 'Valid BS', 'Test CI', 'Test BS'],
    'pesosci250': ['w1', 'w2'], 'pesos_c': ['w1', 'w2', 'SD'],
    'censoring_matched': ['Test CI', 'Test BS'],
}

ours = reproduced()
tables_md, comparison = [], []
for name, columns in COLUMNS.items():
    if name not in ours or not ours[name]:
        print(f'table {name}: no results yet')
        continue
    tables_md.append(f'## Table `{name}` (likelihood: {args.likelihood})\n\n' + markdown(name, ours[name], columns))
    comparison.extend(differences(name, PAPER.get(name, {}), ours[name]))

with open(os.path.join(output, 'tables.md'), 'w') as handle:
    handle.write('\n\n'.join(tables_md) + '\n')
print('Tables written to', os.path.join(output, 'tables.md'))

# The first version of the paper used the legacy likelihood, so the cell-by-cell
# comparison is only meaningful (and only written) in that mode
if args.likelihood == 'legacy':
    comparison = pd.DataFrame(comparison, columns=['table', 'row', 'cell', 'paper', 'reproduced'])
    with open(os.path.join(output, 'comparison.md'), 'w') as handle:
        handle.write(f'# Cells that differ from the first version of the paper (likelihood: {args.likelihood})\n\n')
        handle.write('Tolerance: one and a half units of the last digit printed in the paper.\n\n')
        if len(comparison):
            handle.write('| ' + ' | '.join(comparison.columns) + ' |\n|' + '---|' * len(comparison.columns) + '\n')
            for _, r in comparison.iterrows():
                handle.write('| ' + ' | '.join(str(v) for v in r.values) + ' |\n')
        else:
            handle.write('No differences.\n')
    print('Comparison written to', os.path.join(output, 'comparison.md'))
    with pd.option_context('display.width', 200, 'display.max_rows', 200):
        print(comparison if len(comparison) else 'No differences from the first version of the paper.')


# ---------------------------------------------------------------------------
# LaTeX: the tabular environments of the paper with the reproduced values
# ---------------------------------------------------------------------------
def cell(cells, column):
    value = None if cells is None else cells.get(column)
    if value is None or (not isinstance(value, tuple) and pd.isna(value)):
        return '-'
    return fmt(value, DECIMALS.get(column, 3))


def tex_grouped(table, columns, header, first=str, spec='cc|c|c|c'):
    """
    Tables indexed by (value, similarity): the value spans the rows of its
    similarity functions.
    """
    lines = ['\\begin{tabular}{' + spec + '}', '\\hline', header + ' \\\\ \\hline']
    groups = {}
    for key in table:
        groups.setdefault(key[0], []).append(key)
    for value, keys in groups.items():
        for i, key in enumerate(keys):
            if len(keys) == 1:
                label = first(value)
            else:
                label = '\\multirow{' + str(len(keys)) + '}{*}{' + first(value) + '}' if i == 0 else ''
            row = ' & '.join([label, key[1]] + [cell(table[key], column) for column in columns])
            lines.append(row + ' \\\\' + (' \\hline' if i == len(keys) - 1 else ''))
    lines.append('\\end{tabular}')
    return '\n'.join(lines)


def tex_simple(table, columns, header, first=str, spec=None):
    """
    Tables with one row per key.
    """
    spec = spec or '|'.join(['c'] * (len(columns) + 1))
    lines = ['\\begin{tabular}{' + spec + '}', '\\hline', header + ' \\\\ \\hline']
    for key, cells in table.items():
        lines.append(' & '.join([first(key[0])] + [cell(cells, column) for column in columns]) + ' \\\\ \\hline')
    lines.append('\\end{tabular}')
    return '\n'.join(lines)


def tex_distance(table):
    """
    Table `dmpxdep`: CI and IBS for every distance and similarity function.
    """
    lines = ['\\begin{tabular}{cc|c|c|c}', '\\hline',
             '\\multicolumn{2}{c|}{$d_w$} & $s_w$ & \\textbf{CI} & \\textbf{IBS} \\\\ \\hline']
    for distance, symbol in [('WMD', 'p'), ('WED', 'q')]:
        keys = [key for key in table if key[0] == distance]
        values = list(dict.fromkeys(key[1] for key in keys))
        first_row = True
        for n_value, value in enumerate(values):
            sims = [key for key in keys if key[1] == value]
            for i, key in enumerate(sims):
                left = '\\multicolumn{1}{c|}{\\multirow{' + str(len(keys)) + '}{*}{' + distance + '}}' if first_row else '\\multicolumn{1}{c|}{}'
                first_row = False
                label = f'${symbol} = {value}$'
                if len(sims) > 1:
                    label = '\\multirow{' + str(len(sims)) + '}{*}{' + label + '}' if i == 0 else ''
                row = ' & '.join([left, label, key[2], cell(table[key], 'Test CI'), cell(table[key], 'Test BS')]) + ' \\\\'
                if i == len(sims) - 1:
                    last_value = n_value == len(values) - 1
                    row += (' \\hline \\hline' if distance == 'WMD' else ' \\hline') if last_value else ' \\cline{2-5}'
                lines.append(row)
    lines.append('\\end{tabular}')
    return '\n'.join(lines)


def tex_metrics(table, keys, first_header, align='l'):
    """
    Tables with CI and IBS in training, validation and testing.
    """
    lines = ['\\begin{tabular}{c|cc|cc|cc}', '\\cline{2-7}',
             ' & \\multicolumn{2}{|c|}{\\textbf{Train}} & \\multicolumn{2}{c|}{\\textbf{Validation}} & \\multicolumn{2}{c}{\\textbf{Test}} \\\\ \\hline',
             '\\multicolumn{1}{c|}{' + first_header + '} & \\multicolumn{1}{c|}{\\textbf{CI}} & \\textbf{IBS} & '
             '\\multicolumn{1}{c|}{\\textbf{CI}} & \\textbf{IBS} & \\multicolumn{1}{c|}{\\textbf{CI}} & \\textbf{IBS} \\\\ \\hline']
    for key in keys:
        if (key,) not in table:
            continue
        cells = table[(key,)]
        lines.append('\\multicolumn{1}{' + align + '|}{' + str(key) + '} & '
                     '\\multicolumn{1}{c|}{' + cell(cells, 'Train CI') + '} & ' + cell(cells, 'Train BS') + ' & '
                     '\\multicolumn{1}{c|}{' + cell(cells, 'Valid CI') + '} & ' + cell(cells, 'Valid BS') + ' & '
                     '\\multicolumn{1}{c|}{' + cell(cells, 'Test CI') + '} & ' + cell(cells, 'Test BS') + ' \\\\ \\hline')
    lines.append('\\end{tabular}')
    return '\n'.join(lines)


number = lambda value: f'{value:g}'  # noqa: E731

tex = {}
if ours.get('pesos_norm'):
    tex['pesos_norm'] = tex_grouped(ours['pesos_norm'], ['w1', 'w2', 'SD'], '$\\sum_i w_i$ & $s_w$ & $w_1$ & $w_2$ & $\\sigma (t_m)$')
if ours.get('ci_sd_t'):
    tex['ci_sd_t'] = tex_grouped(ours['ci_sd_t'], ['Test CI', 'SD'], '$\\hat{t}$ & $s_w$ & $CI$ & $\\sigma (\\hat{t})$', spec='cc|c|c',
                                 first=lambda value: {'mean': '$t_m$', 'median': '$t_{0.5}$'}[value])
if ours.get('pesos_q'):
    tex['pesos_q'] = tex_grouped(ours['pesos_q'], ['w1', 'w2', 'SD'], '$q$ & $s_w$ & $w_1$ & $w_2$ & $\\sigma (t_m)$', first=number)
if ours.get('pesos_p'):
    tex['pesos_p'] = tex_grouped(ours['pesos_p'], ['w1', 'w2', 'SD'], '$p$ & $s_w$ & $w_1$ & $w_2$ & $\\sigma (t_m)$', first=number)
if ours.get('dmpxdep'):
    tex['dmpxdep'] = tex_distance(ours['dmpxdep'])
if ours.get('chuteinicial'):
    tex['chuteinicial'] = tex_simple(ours['chuteinicial'], ['w1', 'w2', 'Test CI', 'Test BS'], '$s_w$ & $w_1$ & $w_2$ & \\textbf{CI} & \\textbf{IBS}')
if ours.get('metricasmodelos'):
    tex['metricasmodelos'] = tex_metrics(ours['metricasmodelos'], PAPER_MODELS, '\\textbf{Model}')
if ours.get('namostras'):
    tex['namostras'] = tex_metrics(ours['namostras'], [key[0] for key in ours['namostras']], '$n$', align='c')
if ours.get('metricasmodelos250'):
    tex['metricasmodelos250'] = tex_metrics(ours['metricasmodelos250'], PAPER_MODELS, '\\textbf{Model}')
if ours.get('pesosci250'):
    tex['pesosci250'] = tex_simple(ours['pesosci250'], ['w1', 'w2'], '$n$ & $w_1$ & $w_2$')
if ours.get('pesos_c'):
    tex['pesos_c'] = tex_simple(ours['pesos_c'], ['w1', 'w2', 'SD'], 'Censoring rate & $w_1$ & $w_2$ & $\\sigma (t_m)$', first=number)
if ours.get('censoring_matched'):
    tex['censoring_matched'] = tex_simple(ours['censoring_matched'], ['Test CI', 'Test BS'],
                                          'Censoring rate & \\textbf{CI} & \\textbf{IBS}', first=number)

with open(os.path.join(output, 'tables.tex'), 'w') as handle:
    handle.write(f'% Tables of the paper with the reproduced values (likelihood: {args.likelihood}).\n')
    handle.write('% Each block replaces the tabular environment of the table with the given label.\n')
    for name, body in tex.items():
        handle.write(f'\n% ---------- Table \\label{{tab:{name}}} ----------\n{body}\n')
print('LaTeX tables written to', os.path.join(output, 'tables.tex'))
