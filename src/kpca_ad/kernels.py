"""Gaussian (RBF) kernel utilities and the gamma heuristic of Table 1."""

import numpy as np

# Table 1: gamma = 1 / q-quantile of the pairwise squared distances ||x - y||^2.
GAMMA_QUANTILES = (0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)


def squared_distances(A, B):
    """Pairwise squared Euclidean distances between rows of A and rows of B."""
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    d = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T
    np.maximum(d, 0.0, out=d)
    return d


def rbf_kernel(A, B, gamma):
    """kappa(x, y) = exp(-gamma * ||x - y||^2)."""
    return np.exp(-gamma * squared_distances(A, B))


def gammas_from_quantiles(X, quantiles=GAMMA_QUANTILES):
    """Return 1 / quantile(||x_i - x_j||^2, q) for every q (pairs i < j of X)."""
    d = squared_distances(X, X)[np.triu_indices(len(X), k=1)]
    positive = d[d > 0]
    floor = positive.min() if positive.size else 1.0
    qs = np.quantile(d, quantiles)
    return 1.0 / np.maximum(qs, floor)
