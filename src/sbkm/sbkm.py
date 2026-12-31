import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

from lifelines.utils import concordance_index
from sksurv.metrics import integrated_brier_score
from sksurv.functions import StepFunction

from utils import (
    _prepare_survival_data,
    _compute_similarity,
    compute_survival_mean,
    compute_survival_median,
    compute_survival_function
)
from utils.survival_analysis import _compute_survival_matrix

from metrics import (
    _calculate_log_likelihood,
    _calculate_concordance_index,
    _calculate_brier_score
)


class SimilarityBasedKM():
    def fit(self, df, times, event, feature_types, optimization_fn='likelihood', similarity_fn='EX', p=None, q=1, w0=None, normalization=100, legacy=False, weights=None):
        """
        Estimates the weight vector w of the similarity function.

        normalization is the value imposed on sum(w) (the likelihood has no
        maximum without this constraint). legacy=True reproduces the
        likelihood of the first implementation, which was used for the
        numbers of the first version of the paper, see
        metrics._calculate_log_likelihood.

        If weights is given, the weight vector is not estimated and the
        given one is used instead. With equal weights and the EX function
        this is the conditional Kaplan-Meier estimator of Beran (1981) with
        an isotropic Gaussian kernel, and with all weights equal to zero it
        is the classical Kaplan-Meier estimator.
        """
        if w0 is None:
            w0 = np.zeros(df.shape[1])
        return self._fit(df, times, event, feature_types, optimization_fn, similarity_fn, p, q, w0, normalization, legacy, weights)

    def _fit(self, df, times, event, feature_types, optimization_fn, similarity_fn, p, q, w0, normalization, legacy, weights=None):
        (self.df,
         self.times,
         self.event,
         self.feature_types) = _prepare_survival_data(df, times, event, feature_types)

        self.w0 = w0
        self.p = p
        self.q = q
        self.normalization = normalization
        self.legacy = legacy
        self.optimization_fn = optimization_fn
        self.similarity_fn = similarity_fn
        if weights is None:
            self.weights = self._estimate_weight()
        else:
            self.weights = np.asarray(weights, dtype=np.float64)
        self.concordance_index_ = self.calculate_concordance_index()
        self.brier_score_ = self.calculate_brier_score()
        self.likelihood_ = self.calculate_likelihood()

        return self


    # Optimization methods
    def _estimate_weight(self):
        m = self.df.shape[1]
        bounds = [(0, None)]*m
        cons = ({'type': 'eq', 'fun': lambda w: np.sum(w) - self.normalization},) #normalization constraint

        if self.optimization_fn == 'likelihood':
            function = _calculate_log_likelihood
            args = (self.df, self.times, self.event, self.feature_types, self.similarity_fn, self.p, self.q, self.legacy)
        elif self.optimization_fn == 'brier_score':
            function = _calculate_brier_score
            args = (self.df, self.times, self.event, self.feature_types, self.similarity_fn, self.p, self.q)

        # The optimization starts from w0 and, when w0 is not already the
        # uniform vector, also from the uniform vector that satisfies the
        # constraint; the solution with the best objective is kept. The
        # second start protects against the optimizer stopping early at a
        # poor point when started from w0 = 0, which can happen for some
        # distance exponents.
        starts = [np.asarray(self.w0, dtype=np.float64)]
        uniform = np.full(m, self.normalization / m, dtype=np.float64)
        if not np.allclose(starts[0], uniform):
            starts.append(uniform)

        best = None
        for w0 in starts:
            res = minimize(
                        function,
                        w0,
                        args=args,
                        bounds=bounds,
                        constraints=cons)
            if best is None or (np.isfinite(res.fun) and not res.fun >= best.fun):
                best = res

        return best.x


    # Optimization functions
    def calculate_likelihood(self):
        return np.exp(-_calculate_log_likelihood(self.weights, self.df, self.times, self.event, self.feature_types, self.similarity_fn, self.p, self.q, self.legacy))

    def calculate_concordance_index(self):
        return -_calculate_concordance_index(self.weights, self.df, self.times, self.event, self.feature_types, self.similarity_fn, self.p, self.q)

    def calculate_brier_score(self):
        return _calculate_brier_score(self.weights, self.df, self.times, self.event, self.feature_types, self.similarity_fn, self.p, self.q)


    # Prediction methods
    def predict_survival_function(self, X):
        """
        Survival curve(s) evaluated at the observed training times. X may be
        a single covariate vector or a matrix with one individual per row.
        """
        return compute_survival_function(self.weights, self.df, X, self.times, self.event, self.feature_types, self.similarity_fn, self.p, self.q)

    def predict_survival_curves(self, X):
        """
        Survival curve(s) evaluated at the distinct training times. Returns
        the distinct times and a matrix with one curve per row of X.
        """
        similarity = np.atleast_2d(self.calculate_similarity(X))
        unique_times, inverse, hazard, survival = _compute_survival_matrix(similarity, self.times, self.event)
        return unique_times, survival

    def predict_mean_survival_time(self, X):
        unique_times, survival = self.predict_survival_curves(X)
        return compute_survival_mean(survival, unique_times)

    def predict_median_survival_time(self, X):
        unique_times, survival = self.predict_survival_curves(X)
        median = compute_survival_median(survival, unique_times)
        if np.ndim(X) == 1:
            return median[0]
        return median


    # Plotting methods
    def plot_survival_function(self, X, title=' ', label='Similarity-Based KM'):
        survival_fn = np.concatenate(([1.0], self.predict_survival_function(X)))
        times = np.concatenate(([0.0], self.times))
        plt.rcParams['axes.titlesize'] = 25
        plt.rcParams['xtick.labelsize'] = 18
        plt.rcParams['ytick.labelsize'] = 18
        plt.rcParams['axes.labelsize'] = 22
        plt.rcParams['legend.fontsize'] = 22
        plt.rcParams['figure.figsize'] = (13, 8)
        plt.step(times, survival_fn, where='post', linestyle='--', color = 'red', label=label, linewidth=2)
        plt.xlabel(r'$t$')
        plt.ylabel(r'$\widehat{S}(t)$')
        plt.title(title)
        plt.xlim(-0.5, max(times)+0.5)
        plt.ylim(0, 1.05)
        plt.legend()
        plt.show()


    # Evaluation methods
    def calculate_similarity(self, X):
        return _compute_similarity(self.weights, self.df, X, self.feature_types, self.similarity_fn, self.p, self.q)

    def _predict_test_set(self, X_test, estimated_time='mean'):
        """
        Precomputes everything print_summary needs for a test set: the step
        functions of the survival curves and the estimated failure times.
        """
        unique_times, survival = self.predict_survival_curves(X_test)
        transformed_survs = np.array([StepFunction(unique_times, surv) for surv in survival])
        if estimated_time == 'median':
            evs = compute_survival_median(survival, unique_times)
        else:
            evs = compute_survival_mean(survival, unique_times)
        return transformed_survs, np.asarray(evs)

    def _summary(self, transformed_survs, evs, T_test, E_test):
        t = np.arange(max(self.times.min(), T_test.min()), min(self.times.max(), T_test.max()))
        preds = np.asarray([transformed_surv(t) for transformed_surv in transformed_survs])

        y_train = pd.DataFrame({'event': self.event, 'time': self.times}).to_records(index=False)
        y_test = pd.DataFrame({'event': E_test, 'time': T_test}).to_records(index=False)

        return pd.DataFrame({
            'Weight': [self.weights],
            'Train CI': self.concordance_index_,
            'Test CI': concordance_index(T_test, evs, E_test),
            'Train BS': self.brier_score_,
            'Test BS': integrated_brier_score(y_train, y_test, preds, t),
            'Likelihood': self.likelihood_,
            'SD': np.std(evs)
        })

    def print_summary(self, X_test, T_test, E_test, estimated_time='mean'):
        """
        Train and test metrics of the fitted estimator. The estimated
        failure time used as risk score may be the mean or the median of
        the survival curve.
        """
        transformed_survs, evs = self._predict_test_set(X_test, estimated_time)
        return self._summary(transformed_survs, evs, np.asarray(T_test), np.asarray(E_test))

    def bootstrap_summary(self, X_test, T_test, E_test, n_samples=200, seed=42, estimated_time='mean', censoring_rate=None, size=None):
        """
        print_summary evaluated on n_samples bootstrap resamples of the test
        set. The survival curves are predicted once and resampled, which
        gives the same result as refitting print_summary on each resample.

        If censoring_rate is given, censored and uncensored observations are
        resampled separately (with replacement), so that every resample has
        that proportion of censored observations. size is the number of
        observations in each resample (default: the size of the test set).
        """
        T_test = np.asarray(T_test)
        E_test = np.asarray(E_test)
        transformed_survs, evs = self._predict_test_set(X_test, estimated_time)
        if size is None:
            size = len(T_test)

        if censoring_rate is not None:
            censored = np.where(E_test == 0)[0]
            failures = np.where(E_test == 1)[0]
            num_censored = round(size * censoring_rate)

        rng = np.random.RandomState(seed=seed)
        results = []
        for bootstrap_idx in range(n_samples):
            if censoring_rate is None:
                idx = rng.choice(len(T_test), size=size, replace=True)
            else:
                idx = np.concatenate((rng.choice(censored, size=num_censored, replace=True),
                                      rng.choice(failures, size=size - num_censored, replace=True)))
            results.append(self._summary(transformed_survs[idx], evs[idx], T_test[idx], E_test[idx]))

        return pd.concat(results, ignore_index=True)
