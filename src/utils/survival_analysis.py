import numpy as np
from .similarity import _compute_similarity


def _compute_area_under_curve(points):
    """
    Calculates the area under the curve using the rectangle method.
    """
    heights = points[:-1, 0]  # Survival values
    bases = np.diff(points[:, 1])  # Difference between consecutive times
    return np.sum(bases * heights)


def compute_survival_mean(survival_fn, times):
    """
    Calculates the mean survival time based on the survival function.

    survival_fn may hold one curve (1-D array) or one curve per row
    (2-D array). The curve is treated as a step function that starts at
    1 for t = 0, so the result is the restricted mean up to max(times).
    """
    survival_fn = np.atleast_2d(survival_fn)
    survival_fn = np.concatenate((np.ones((survival_fn.shape[0], 1)), survival_fn), axis=1)
    times = np.concatenate(([0.0], times))
    bases = np.diff(times)  # Difference between consecutive times
    expectation = survival_fn[:, :-1] @ bases
    if expectation.shape[0] == 1:
        return expectation[0]
    return expectation


def compute_survival_median(survival_fn, times):
    """
    Calculates the median survival time based on the survival function.

    Accepts one curve (1-D array) or one curve per row (2-D array).
    """
    if np.ndim(survival_fn) == 2:
        return np.array([compute_survival_median(curve, times) for curve in survival_fn])

    combined_data = np.column_stack((survival_fn, times))
    combined_data = combined_data[np.argsort(combined_data[:, 1], kind='stable')]
    below = combined_data[combined_data[:, 0] <= 0.5]
    above = combined_data[combined_data[:, 0] > 0.5]

    if below.size == 0 or above.size == 0:
        return combined_data[-1, 1]  # Returns the longest available time

    a, b = below[0], above[-1]
    median = b[1] + (0.5 - b[0]) * (a[1] - b[1]) / (a[0] - b[0])
    return median


def _compute_risk_sets(times, event):
    """
    Builds the indicator matrices used by the SBKM estimator.

    Returns the distinct times, the position of each sample among them,
    the matrix of failures at each distinct time (n_samples x n_times) and
    the matrix of samples at risk at each distinct time.
    """
    unique_times, inverse = np.unique(times, return_inverse=True)
    failures = np.zeros((len(times), len(unique_times)), dtype=np.float64)
    failures[np.arange(len(times)), inverse] = event
    at_risk = (times[:, np.newaxis] >= unique_times[np.newaxis, :]).astype(np.float64)
    return unique_times, inverse, failures, at_risk


def _compute_survival_matrix(similarity, times, event):
    """
    Evaluates the SBKM estimator at every distinct time for every row of
    the similarity matrix (n_queries x n_samples).

    Returns the distinct times, the position of each sample among them,
    the hazard at each distinct time and the survival curves
    (n_queries x n_times). Times without failures have hazard zero, and
    a time whose weighted risk set is empty yields NaN, as in the
    reference implementation.
    """
    unique_times, inverse, failures, at_risk = _compute_risk_sets(times, event)
    has_failure = failures.sum(axis=0) > 0

    num = similarity @ failures
    den = similarity @ at_risk
    hazard = np.zeros_like(num)
    with np.errstate(divide='ignore', invalid='ignore'):
        hazard[:, has_failure] = num[:, has_failure] / den[:, has_failure]

    survival = np.cumprod(1 - hazard, axis=1)
    return unique_times, inverse, hazard, survival


def compute_survival_function(w, df, X, times, event, feature_types, similarity_fn, p, q):
    """
    Calculates the survival function based on the similarity function.

    The survival curve is evaluated at the (sorted) observed times of the
    training data, so the result has one value per training sample. X may
    be a single covariate vector or a matrix with one query per row.
    """
    similarity = _compute_similarity(w, df, X, feature_types, similarity_fn, p, q)
    single_query = similarity.ndim == 1
    similarity = np.atleast_2d(similarity)

    unique_times, inverse, hazard, survival = _compute_survival_matrix(similarity, times, event)
    survival_fn = survival[:, inverse]

    if single_query:
        return survival_fn[0]
    return survival_fn
