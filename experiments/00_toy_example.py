"""
Toy example of Section 3.1 of the paper (Tables `synth_data` and `norm`,
Figure `km-sbkm`): four patients with the covariates Stage (ordinal) and
Age (quantitative), and a fifth patient whose survival curve is estimated
by the SBKM with the EX similarity function and sum(w) = 1.
"""
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from common import parse_args, results_dir, SimilarityBasedKM
from metrics import _calculate_log_likelihood

args = parse_args(__doc__)
output = results_dir(args, 'toy')

data = pd.DataFrame({'id': [1, 2, 3, 4, 5],
                     'time': [2.5, 3.8, 7.0, 10.0, np.nan],
                     'failure': [0, 1, 1, 0, np.nan],
                     'stage': [1, 4, 2, 3, 1],
                     'age': [76, 40, 54, 68, 72]})
data['age'] = MinMaxScaler().fit_transform(data[['age']])
print(data.round(3).to_string(index=False))

train, patient = data.iloc[:4].astype({'failure': bool}), data.iloc[4]
features, feature_types = ['stage', 'age'], ['ordinal', 'numerical']
X_train = train[features]

sbkm = SimilarityBasedKM()
sbkm.fit(X_train, train['time'], train['failure'], feature_types, similarity_fn='EX',
         w0=np.array([0.5, 0.5]), normalization=1, legacy=(args.likelihood == 'legacy'))
print('\nEstimated weights (w1: stage, w2: age):', np.round(sbkm.weights, 4))

# Log-likelihood along the constraint w1 + w2 = 1
grid = pd.DataFrame({'w1': np.linspace(0, 1, 11)})
grid['log-likelihood'] = [-_calculate_log_likelihood(np.array([w1, 1 - w1]), sbkm.df, sbkm.times, sbkm.event, sbkm.feature_types,
                                                     'EX', None, 1, sbkm.legacy) for w1 in grid['w1']]
print(grid.round(4).to_string(index=False))

x5 = patient[features].values.astype(float)
times, survival = sbkm.predict_survival_curves(x5)
similarity = sbkm.calculate_similarity(x5)
km = SimilarityBasedKM().fit(X_train, train['time'], train['failure'], feature_types, weights=np.zeros(2))
_, km_survival = km.predict_survival_curves(x5)

curves = pd.DataFrame({'time': times, 'SBKM': survival[0], 'KM': km_survival[0]})
curves.to_csv(os.path.join(output, 'curves.csv'), index=False)
print('\nSimilarity between patient 5 and patients 1 to 4 (in time order):', np.round(similarity, 3))
print(curves.round(3).to_string(index=False))
print('Mean survival time, SBKM: {:.2f}'.format(sbkm.predict_mean_survival_time(x5)))
print('Mean survival time, KM:   {:.2f}'.format(km.predict_mean_survival_time(x5)))
