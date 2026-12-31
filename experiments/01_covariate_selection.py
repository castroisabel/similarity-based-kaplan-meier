"""
Covariate selection (Section 4.2 of the paper): stepwise forward selection
among the 17 covariates of the CREDIT data. Starting from no covariates,
each step fits the SBKM (EX function, sum(w) = 100) with every candidate
added to the current set and keeps the one with the highest concordance
index on the validation set. The selection stops when the improvement is
smaller than --epsilon (0.01 in the paper).

The covariate types are the ones used in the original study: six
quantitative, eight nominal and three ordinal covariates.
"""
import os
import time

import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from common import parse_args, results_dir, load_split, SimilarityBasedKM, TIME, EVENT

args = parse_args(__doc__, epsilon={'type': float, 'default': 0.01, 'help': 'minimum improvement in the validation CI'})
output = results_dir(args, 'selection')

numerical = ['amount', 'installment_rate', 'present_residence', 'age', 'number_of_credits', 'people_liable']
nominal = ['credit_history', 'purpose', 'personal_status', 'property', 'job', 'housing', 'telephone', 'foreign_worker']
ordinal = ['checking_account_status', 'savings_account_status', 'employment_years']

features = numerical + nominal + ordinal
feature_types = dict(zip(features, ['numerical'] * len(numerical) + ['nominal'] * len(nominal) + ['ordinal'] * len(ordinal)))

train, valid, test = load_split()
X_train, y_train = train[features].copy(), train[[TIME, EVENT]]
X_valid, y_valid = valid[features].copy(), valid[[TIME, EVENT]]

scaler = MinMaxScaler()
X_train[numerical] = scaler.fit_transform(X_train[numerical])
X_valid[numerical] = scaler.transform(X_valid[numerical])


def forward_selection(elimination_criteria=0.5, epsilon=0.01):
    included = []
    rows = []
    step = 0
    changed = True
    while changed:
        start = time.time()
        changed = False
        step += 1
        excluded = [column for column in features if column not in included]
        print('\nStep {}. Included: {}. Best metric: {:.4f}'.format(step, included, elimination_criteria))
        metric = pd.Series(index=excluded, dtype=float)
        for new_column in excluded:
            columns = included + [new_column]
            model = SimilarityBasedKM().fit(X_train[columns], y_train[TIME], y_train[EVENT], [feature_types[column] for column in columns],
                                            similarity_fn='EX', legacy=(args.likelihood == 'legacy'))
            summary = model.print_summary(X_valid[columns].values, y_valid[TIME].values, y_valid[EVENT].values)
            metric[new_column] = summary['Test CI'][0]
            rows.append({'step': step, 'included': ' + '.join(included), 'candidate': new_column,
                         'Valid CI': summary['Test CI'][0], 'Valid BS': summary['Test BS'][0],
                         'weights': ' '.join('{:.2f}'.format(w) for w in model.weights)})
            print('Column: {:24s} C-index: {:.4f}  BS: {:.4f}'.format(new_column, summary['Test CI'][0], summary['Test BS'][0]))
        best_metric = metric.max()
        if best_metric > (elimination_criteria + epsilon):
            best_column = metric.idxmax()
            included.append(best_column)
            elimination_criteria = best_metric
            changed = True
            print('Selected: {} (C-index {:.4f})'.format(best_column, best_metric))
        else:
            print('Stop: best candidate {} improves the C-index by {:.4f}'.format(metric.idxmax(), best_metric - elimination_criteria))
        print('Time: {:.1f}s'.format(time.time() - start))

    print('\nBest metric: {:.4f}'.format(elimination_criteria))
    return included, pd.DataFrame(rows)


included, path = forward_selection(epsilon=args.epsilon)
path['selected'] = [candidate in included and step == included.index(candidate) + 1 for step, candidate in zip(path['step'], path['candidate'])]
path.to_csv(os.path.join(output, 'path.csv'), index=False)
print('Selected covariates:', included)
print('Path saved to', os.path.join(output, 'path.csv'))
