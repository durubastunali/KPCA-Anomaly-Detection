"""Anomaly detection test based on the KPCA reconstruction error.

Implements Sections 2-3 and Algorithm 1 of Chapel & Friguet (2014):

* eq. (13)  tau_S(eta)       = k(eta, eta) - k(S, eta) K(S)^-1 k(S, eta)^T
* eq. (15)  tau_S^-k(x_k)    = same quantity computed on S \\ {x_k}
* eq. (18)  K(S\\{x_k})^-1 obtained from K(S)^-1 with a Schur complement
* eq. (14)  empirical null cdf G of the test statistic
* eq. (17)  p(eta) = 1/n sum_k 1{ tau_S(eta) <= tau_S^-k(x_k) }
* eq. (19)  Tikhonov regularisation K~ = K + lambda I (lambda = 0 -> pseudo-inverse)
"""

import numpy as np

from .kernels import gammas_from_quantiles, rbf_kernel


def inverse_spectrum(eigvals, lam, n_components=None):
    """Weights w such that U diag(w) U^T is the (regularised) inverse of K = U diag(e) U^T.

    lam > 0  -> (K + lam I)^-1                      (Tikhonov, eq. 19)
    lam == 0 -> Moore-Penrose pseudo-inverse of K   (Sect. 3.3)
    n_components = q -> only the q leading eigen-vectors are kept (truncated spectrum, Sect. 3.3)
    """
    e = np.clip(np.asarray(eigvals, dtype=float), 0.0, None)
    keep = np.ones(e.shape, dtype=bool)
    if n_components is not None:
        keep[:] = False
        keep[np.argsort(e)[::-1][:n_components]] = True
    if lam > 0:
        denom = e + lam
    else:
        tol = e.max() * len(e) * np.finfo(float).eps
        keep &= e > tol
        denom = e
    w = np.zeros_like(e)
    w[keep] = 1.0 / denom[keep]
    return w


def reconstruction_errors(K_query_train, A, k_diag=1.0):
    """Eq. (13): tau_S(eta) = k(eta, eta) - k(S, eta) A k(S, eta)^T with A = K(S)^-1.

    For the Gaussian kernel k(eta, eta) = 1, hence tau_S in [0, 1].
    """
    return k_diag - np.einsum("ij,ij->i", K_query_train @ A, K_query_train)


def loo_reconstruction_errors(K, A):
    """Eqs. (15) + (18): leave-one-out reconstruction errors tau_S^-k(x_k), k = 1..n.

    K(S\\{x_k})^-1 = A[-k,-k] - A[-k,k] A[k,-k] / A[k,k]   (eq. 18), so with
    c_k = k(x_k, S\\{x_k}) we get
        c_k^T K(S\\{x_k})^-1 c_k = c_k^T A[-k,-k] c_k - (A[k,-k] c_k)^2 / A[k,k].
    All n terms are obtained at once: with C = K with a zeroed diagonal and
    M = A C, c_k^T A[-k,-k] c_k = sum_i C[i,k] M[i,k] and A[k,-k] c_k = M[k,k].
    Overall cost O(n^3), as stated in the paper.
    """
    C = K.copy()
    np.fill_diagonal(C, 0.0)
    M = A @ C
    quad = np.einsum("ij,ij->j", C, M)
    cross = np.diag(M)
    a_kk = np.diag(A)
    with np.errstate(divide="ignore", invalid="ignore"):
        correction = np.where(np.abs(a_kk) > 0, cross ** 2 / a_kk, 0.0)
    return np.diag(K) - (quad - correction)


def empirical_p_values(query_scores, null_scores):
    """Eq. (17): p(eta) = 1/n * #{k : tau(eta) <= tau^-k(x_k)}."""
    null_sorted = np.sort(np.asarray(null_scores, dtype=float))
    n = null_sorted.size
    n_smaller = np.searchsorted(null_sorted, np.asarray(query_scores, dtype=float), side="left")
    return (n - n_smaller) / n


class KPCAAnomalyDetector:
    """Statistical anomaly test of Chapel & Friguet (2014), Algorithm 1.

    Parameters
    ----------
    gamma : float or None
        Width of the Gaussian kernel exp(-gamma ||x-y||^2). If None, it is set to
        1 / quantile(||x_i - x_j||^2, gamma_quantile) computed on the training set (Table 1).
    gamma_quantile : float
        Quantile used when ``gamma`` is None.
    lam : float
        Tikhonov factor lambda of eq. (19); 0 means pseudo-inverse.
    n_components : int or None
        Optional truncation of the eigen-decomposition (Sect. 3.3). The LOO
        statistic then uses eq. (18) on the truncated inverse, which is an
        approximation; the experiments of the paper only use Tikhonov.
    """

    def __init__(self, gamma=None, gamma_quantile=0.5, lam=1e-6, n_components=None):
        self.gamma = gamma
        self.gamma_quantile = gamma_quantile
        self.lam = lam
        self.n_components = n_components

    def fit(self, X):
        """Training phase of Algorithm 1: compute every tau_S^-k(x_k)."""
        X = np.asarray(X, dtype=float)
        if self.gamma is None:
            self.gamma_ = float(gammas_from_quantiles(X, (self.gamma_quantile,))[0])
        else:
            self.gamma_ = float(self.gamma)
        K = rbf_kernel(X, X, self.gamma_)
        eigvals, U = np.linalg.eigh(K)
        w = inverse_spectrum(eigvals, self.lam, self.n_components)
        self.X_train_ = X
        self.eigenvalues_ = eigvals[::-1]
        self.A_ = (U * w) @ U.T
        self.null_scores_ = loo_reconstruction_errors(K, self.A_)
        self._null_sorted = np.sort(self.null_scores_)
        return self

    def score_samples(self, X):
        """Test statistic tau_S(eta) of eq. (13) (larger = more anomalous)."""
        Kq = rbf_kernel(np.asarray(X, dtype=float), self.X_train_, self.gamma_)
        return reconstruction_errors(Kq, self.A_)

    def null_cdf(self, t):
        """Eq. (14): empirical null cdf G(t) of the test statistic."""
        return np.searchsorted(self._null_sorted, np.asarray(t, dtype=float), side="right") / self._null_sorted.size

    def p_values(self, X):
        """Eq. (17)."""
        return empirical_p_values(self.score_samples(X), self._null_sorted)

    def predict(self, X, alpha=0.05):
        """Test phase of Algorithm 1: True if eta is declared anomaly (p <= alpha)."""
        return self.p_values(X) <= alpha


def kpca_grid(X_train, X_test, gammas, lambdas):
    """Yield (gamma_idx, lambda_idx, null_scores, test_scores) for a whole parameter grid.

    One eigen-decomposition per gamma is shared by all lambdas. For lam > 0 the
    regularised inverse A is exact, so eq. (18) reduces to the Schur identity
    tau_S^-k(x_k) = 1 / A[k,k] - lam (validated against eq. 18 in the tests).
    For lam = 0 (pseudo-inverse) eq. (18) is applied explicitly.
    """
    for gi, gamma in enumerate(gammas):
        K = rbf_kernel(X_train, X_train, gamma)
        eigvals, U = np.linalg.eigh(K)
        P2 = (rbf_kernel(X_test, X_train, gamma) @ U) ** 2
        U2 = U ** 2
        for li, lam in enumerate(lambdas):
            w = inverse_spectrum(eigvals, lam)
            test = 1.0 - P2 @ w
            if lam > 0:
                null = 1.0 / (U2 @ w) - lam
            else:
                null = loo_reconstruction_errors(K, (U * w) @ U.T)
            yield gi, li, null, test
