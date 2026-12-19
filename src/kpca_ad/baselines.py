"""Competing methods used in Sect. 5: k-LPE (Zhao & Saligrama, 2009) and one-class SVM."""

import numpy as np

from .detector import empirical_p_values
from .kernels import squared_distances


def knn_profiles(X_train, X_test, ks):
    """k-th nearest neighbour distances R_S used by k-LPE.

    Returns {k: (null_scores, test_scores)} where null_scores[i] is the distance of
    x_i to its k-th neighbour in S \\ {x_i} (leave-one-out) and test_scores[j] the
    distance of eta_j to its k-th neighbour in S.
    """
    D_train = np.sqrt(squared_distances(X_train, X_train))
    np.fill_diagonal(D_train, np.inf)
    D_train.sort(axis=1)
    D_test = np.sqrt(squared_distances(X_test, X_train))
    kmax = max(ks)
    D_test = np.partition(D_test, kmax - 1, axis=1)[:, :kmax]
    D_test.sort(axis=1)
    return {k: (D_train[:, k - 1], D_test[:, k - 1]) for k in ks}


class KLPEDetector:
    """k-LPE: p(eta) = 1/n sum_i 1{R_S(eta) <= R_S(x_i)}, R_S = k-NN distance."""

    def __init__(self, k=6):
        self.k = k

    def fit(self, X):
        self.X_train_ = np.asarray(X, dtype=float)
        D = np.sqrt(squared_distances(self.X_train_, self.X_train_))
        np.fill_diagonal(D, np.inf)
        self.null_scores_ = np.sort(D, axis=1)[:, self.k - 1]
        return self

    def score_samples(self, X):
        D = np.sqrt(squared_distances(np.asarray(X, dtype=float), self.X_train_))
        return np.sort(D, axis=1)[:, self.k - 1]

    def p_values(self, X):
        return empirical_p_values(self.score_samples(X), self.null_scores_)

    def predict(self, X, alpha=0.05):
        return self.p_values(X) <= alpha


def ocsvm_roc_auc(K_train, K_test, y_test, nus):
    """AUC of the one-class SVM ROC curve obtained by sweeping nu (Sect. 5).

    The (0,0) and (1,1) points are added artificially as in the paper.
    Kernels are precomputed so that a gamma value is shared by all nu fits.
    """
    from sklearn.svm import OneClassSVM

    y_test = np.asarray(y_test).astype(bool)
    fpr, tpr = [0.0, 1.0], [0.0, 1.0]
    for nu in nus:
        try:
            model = OneClassSVM(kernel="precomputed", nu=float(nu)).fit(K_train)
        except ValueError:
            # libsvm may return non-finite coefficients for degenerate (gamma, nu) pairs
            # (e.g. nu = 1); such a point of the ROC curve is skipped.
            continue
        flagged = model.decision_function(K_test) < 0
        fpr.append(flagged[~y_test].mean())
        tpr.append(flagged[y_test].mean())
    order = np.lexsort((tpr, fpr))
    return float(np.trapezoid(np.asarray(tpr)[order], np.asarray(fpr)[order]))
