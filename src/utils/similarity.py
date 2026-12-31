import numpy as np


def _compute_similarity(w, df, X, feature_types, function, p=None, q=1):
    """
    Calculates the similarity between the data and the query point(s).

    X may be a single covariate vector (1-D array) or a matrix with one
    query point per row (2-D array). The result has one similarity per
    training sample, with shape (n_samples,) in the first case and
    (n_queries, n_samples) in the second.
    """
    X = np.asarray(X)
    single_query = X.ndim == 1
    X = np.atleast_2d(X)

    num_samples, num_features = df.shape
    distance = np.zeros((X.shape[0], num_samples), dtype=np.float64)

    for j in range(num_features):
        if feature_types[j] == 'numerical':
            column = np.array(df[:, j], dtype=np.float64)[np.newaxis, :]
            query = np.array(X[:, j], dtype=np.float64)[:, np.newaxis]
            if p is None:
                distance += w[j] * (column - query)**2
            else:
                distance += w[j] * abs(column - query)**p
        elif feature_types[j] == 'ordinal':
            column = np.array(df[:, j], dtype=np.float64)[np.newaxis, :]
            query = np.array(X[:, j], dtype=np.float64)[:, np.newaxis]
            range_squared = (max(df[:, j]) - min(df[:, j]))**2
            distance += w[j] * ((column - query)**2 / range_squared)
        elif feature_types[j] == 'nominal':
            distance += w[j] * (df[:, j][np.newaxis, :] != X[:, j][:, np.newaxis]).astype(float)

    if p is not None:
        distance = distance**(1/p) # Only numeric features # to-do: categorical features
    else:
        distance = distance**q # Both numeric and categorical features

    if function == 'EX':
        similarity = np.exp(-distance)
    elif function == 'FR':
        similarity = 1/(1+distance)

    if single_query:
        return similarity[0]
    return similarity
