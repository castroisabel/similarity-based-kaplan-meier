import numpy as np
import pandas as pd

from lifelines.utils import concordance_index
from sksurv.metrics import integrated_brier_score
from sksurv.functions import StepFunction

from utils import (
    _compute_similarity,
    compute_survival_mean
)
from utils.survival_analysis import _compute_survival_matrix


def _calculate_log_likelihood(w, df, times, event, feature_types, similarity_fn, p, q, legacy=False):
    """
    Calculate the negative log-likelihood of the data given the weights.

    Each failure contributes log[P(t_k | x_k)] = log[S(t_k^- | x_k)] +
    log[h(t_k | x_k)], and each censored observation contributes
    log[S(t_k | x_k)], where every curve is estimated by the SBKM with the
    sample itself included in the risk set.

    With legacy=True the term S(t_k^- | x_k) of a failure is replaced by
    the value carried over from the previous observation in time order
    (the survival of the last censored observation before t_k, or 1 if
    there is none), which is what the original implementation computed.
    """
    similarity = _compute_similarity(w, df, df, feature_types, similarity_fn, p, q)
    unique_times, inverse, hazard, survival = _compute_survival_matrix(similarity, times, event)

    rows = np.arange(df.shape[0])
    own_hazard = hazard[rows, inverse]
    own_survival = survival[rows, inverse]
    previous_survival = np.where(inverse > 0, survival[rows, np.maximum(inverse - 1, 0)], 1.0)

    if legacy:
        carried = np.empty(df.shape[0])
        survival_before = 1.0
        for i in range(df.shape[0]):
            if event[i] == 0:
                survival_before = own_survival[i]
            carried[i] = survival_before
        previous_survival = carried

    with np.errstate(divide='ignore', invalid='ignore'):
        likelihood = np.where(event == 1,
                              np.log(own_hazard * previous_survival),
                              np.log(own_survival))

    return -np.sum(likelihood)


def _calculate_concordance_index(w, df, times, event, feature_types, similarity_fn, p, q):
    """
    Calculate the negative concordance index of the data given the weights.
    """
    similarity = _compute_similarity(w, df, df, feature_types, similarity_fn, p, q)
    unique_times, inverse, hazard, survival = _compute_survival_matrix(similarity, times, event)
    ev = compute_survival_mean(survival, unique_times)

    return -concordance_index(times, ev, event)


def _calculate_brier_score(w, df, times, event, feature_types, similarity_fn, p, q):
    """
    Calculate the integrated brier score of the data given the weights.
    """
    similarity = _compute_similarity(w, df, df, feature_types, similarity_fn, p, q)
    unique_times, inverse, hazard, survival = _compute_survival_matrix(similarity, times, event)

    transformed_survs = np.array([StepFunction(unique_times, surv) for surv in survival])
    t = np.arange(times.min(), times.max())
    preds = np.asarray([transformed_surv(t) for transformed_surv in transformed_survs])

    y_train = pd.DataFrame({'event': event, 'time': times}).to_records(index=False)

    return integrated_brier_score(y_train, y_train, preds, t)
