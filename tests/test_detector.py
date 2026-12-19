import numpy as np
import pytest

from kpca_ad.baselines import KLPEDetector, knn_profiles
from kpca_ad.detector import (
    KPCAAnomalyDetector,
    empirical_p_values,
    inverse_spectrum,
    kpca_grid,
    loo_reconstruction_errors,
)
from kpca_ad.kernels import gammas_from_quantiles, rbf_kernel
from kpca_ad.metrics import auc_from_p_values, type_errors


def _brute_force_loo(X, gamma, lam):
    """Eq. (15) with an explicit inverse of K(S \\ {x_k}) + lam I for every k."""
    K = rbf_kernel(X, X, gamma)
    n = len(X)
    out = np.empty(n)
    for k in range(n):
        idx = np.delete(np.arange(n), k)
        Kk = K[np.ix_(idx, idx)] + lam * np.eye(n - 1)
        c = K[idx, k]
        out[k] = K[k, k] - c @ np.linalg.solve(Kk, c)
    return out


@pytest.mark.parametrize("lam", [1e-1, 1e-2, 1e-4])
def test_schur_loo_matches_brute_force(lam):
    X = np.random.default_rng(0).normal(size=(40, 3))
    gamma = 0.5
    K = rbf_kernel(X, X, gamma)
    e, U = np.linalg.eigh(K)
    A = (U * inverse_spectrum(e, lam)) @ U.T
    np.testing.assert_allclose(loo_reconstruction_errors(K, A), _brute_force_loo(X, gamma, lam), atol=1e-6)


def test_grid_fast_path_matches_detector():
    rng = np.random.default_rng(1)
    X_train, X_test = rng.normal(size=(60, 4)), rng.normal(size=(30, 4))
    gammas = gammas_from_quantiles(X_train, (0.1, 0.5))
    lambdas = (1e-2, 1e-4, 0.0)
    for gi, li, null, test in kpca_grid(X_train, X_test, gammas, lambdas):
        det = KPCAAnomalyDetector(gamma=gammas[gi], lam=lambdas[li]).fit(X_train)
        np.testing.assert_allclose(null, det.null_scores_, atol=1e-6)
        np.testing.assert_allclose(test, det.score_samples(X_test), atol=1e-8)


def test_training_points_are_perfectly_reconstructed_without_regularisation():
    X = np.random.default_rng(2).normal(size=(30, 2))
    det = KPCAAnomalyDetector(gamma=1.0, lam=0.0).fit(X)
    assert np.abs(det.score_samples(X)).max() < 1e-6


def test_p_values_definition():
    null = np.array([0.1, 0.2, 0.3, 0.4])
    p = empirical_p_values([0.05, 0.2, 0.35, 0.9], null)
    np.testing.assert_allclose(p, [1.0, 0.75, 0.25, 0.0])


def test_type_one_error_is_controlled_and_anomalies_detected():
    rng = np.random.default_rng(3)
    X_train = rng.normal(size=(300, 2))
    X_nom = rng.normal(size=(2000, 2))
    X_anom = rng.uniform(-6, 6, size=(2000, 2))
    X_anom = X_anom[np.linalg.norm(X_anom, axis=1) > 3]
    det = KPCAAnomalyDetector(gamma_quantile=0.5, lam=1e-4).fit(X_train)
    p_nom, p_anom = det.p_values(X_nom), det.p_values(X_anom)
    for alpha in (0.05, 0.2):
        assert abs((p_nom <= alpha).mean() - alpha) < 0.03
    assert (p_anom <= 0.05).mean() > 0.95
    p = np.r_[p_nom, p_anom]
    y = np.r_[np.zeros(len(p_nom)), np.ones(len(p_anom))]
    assert auc_from_p_values(p, y) > 0.95
    t1, t2 = type_errors(p, y, (0.05,))
    assert t1[0] < 0.08 and t2[0] < 0.05


def test_klpe_profiles_match_detector():
    rng = np.random.default_rng(4)
    X_train, X_test = rng.normal(size=(50, 3)), rng.normal(size=(20, 3))
    prof = knn_profiles(X_train, X_test, (2, 6))
    for k, (null, test) in prof.items():
        det = KLPEDetector(k=k).fit(X_train)
        np.testing.assert_allclose(null, det.null_scores_)
        np.testing.assert_allclose(test, det.score_samples(X_test))
