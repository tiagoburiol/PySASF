import numpy as np
from scipy.spatial import distance

from pysasf import distances


def test_euclidean_dist_non_square_input():
    rng = np.random.default_rng(0)
    P = rng.random((10, 2))
    P0 = P.mean(axis=0)
    d = distances.euclidean_dist(P, P0)
    assert d.shape == (10,)
    np.testing.assert_allclose(d, [distance.euclidean(p, P0) for p in P])


def test_euclidean_dist_square_input():
    rng = np.random.default_rng(1)
    P = rng.random((3, 3))
    P0 = P.mean(axis=0)
    expected = [distance.euclidean(p, P0) for p in P]
    np.testing.assert_allclose(distances.euclidean_dist(P, P0), expected)


def test_mahalanobis_dist_matches_scipy():
    rng = np.random.default_rng(2)
    P = rng.random((50, 2))
    P0 = P.mean(axis=0)
    S_inv = np.linalg.inv(np.cov(P.T))
    expected = [distance.mahalanobis(p, P0, S_inv) for p in P]
    np.testing.assert_allclose(distances.mahalanobis_dist(P, P0), expected)


def test_mahalanobis2d_dist_is_squared_distance_of_first_two_columns():
    rng = np.random.default_rng(3)
    P = rng.random((40, 3))
    P0 = P.mean(axis=0)
    S_inv = np.linalg.inv(np.cov(P[:, :2].T))
    expected = [distance.mahalanobis(p[:2], P0[:2], S_inv) ** 2 for p in P]
    np.testing.assert_allclose(distances.mahalanobis2d_dist(P, P0), expected)
