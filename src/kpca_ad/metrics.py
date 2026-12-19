"""Evaluation metrics: ROC AUC from p-values and type-I / type-II errors."""

import numpy as np
from scipy.stats import rankdata


def auc_from_scores(scores, y):
    """Area under the ROC curve; larger score = more anomalous, y = 1 for anomalies.

    Ties count 1/2, which equals the trapezoidal ROC obtained by sweeping a threshold.
    """
    y = np.asarray(y).astype(bool)
    n_pos, n_neg = y.sum(), (~y).sum()
    ranks = rankdata(scores)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def auc_from_p_values(p, y):
    """ROC obtained by varying the significance level alpha (anomaly iff p <= alpha)."""
    return auc_from_scores(-np.asarray(p), y)


def type_errors(p, y, alphas):
    """Type-I (nominal declared anomaly) and type-II (anomaly declared nominal) errors."""
    p = np.asarray(p)
    y = np.asarray(y).astype(bool)
    alphas = np.asarray(alphas)[:, None]
    type1 = (p[~y][None, :] <= alphas).mean(1)
    type2 = (p[y][None, :] > alphas).mean(1)
    return type1, type2
