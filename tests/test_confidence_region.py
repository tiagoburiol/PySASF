"""
Tests of stats.confidence_region, in particular the Aitchison-Mahalanobis
option. Run from the project root: python -m pytest tests/test_confidence_region.py
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from pysasf import distances, stats


@pytest.fixture
def P():
    return np.random.default_rng(0).dirichlet([2, 1.5, 3], size=1000)


def mahalanobis(Y):
    D = Y - Y.mean(axis=0)
    return np.sqrt(np.sum(D @ np.linalg.inv(np.cov(Y.T)) * D, axis=1))


def test_default_is_unchanged(P):
    """The default is still the Mahalanobis distance on the raw proportions."""
    X = P[:, :2]
    expected = X[np.argsort(mahalanobis(X))][:950]
    assert np.allclose(stats.confidence_region(X), expected)


def test_independent_of_the_log_ratio(P):
    """Any alr and an ilr give the same distances (Proposition 5)."""
    d = distances.aitchison_mahalanobis_dist(P)
    for k in range(3):
        alr = np.log(np.delete(P, k, axis=1) / P[:, [k]])
        assert np.allclose(d, mahalanobis(alr))
    ilr = np.column_stack([np.log(P[:, 0] / P[:, 1]) / np.sqrt(2),
                           np.log(P[:, 0] * P[:, 1] / P[:, 2]**2) / np.sqrt(6)])
    assert np.allclose(d, mahalanobis(ilr))


def test_source_order_and_missing_last_source(P):
    d = distances.aitchison_mahalanobis_dist(P)
    assert np.allclose(d, distances.aitchison_mahalanobis_dist(P[:, [2, 0, 1]]))
    assert np.allclose(d, distances.aitchison_mahalanobis_dist(P[:, :2]))


def test_invariant_to_perturbation(P):
    """Multiplying the parts by constants and closing keeps the distances."""
    Q = P * [5, 0.2, 1]
    Q /= Q.sum(axis=1, keepdims=True)
    assert np.allclose(distances.aitchison_mahalanobis_dist(P),
                       distances.aitchison_mahalanobis_dist(Q))


def test_distance_to_a_given_composition(P):
    d = distances.aitchison_mahalanobis_dist
    assert np.allclose(d(P), d(P, stats.compositional_center(P)))
    assert np.isclose(d(P, P[7])[7], 0)
    assert np.allclose(d(P, P[7]), d(P[:, :2], P[7, :2]))


def test_region_size_and_columns(P):
    R = stats.confidence_region(P[:, :2], p=90, space_dist='aitchison')
    assert R.shape == (900, 2)
    assert {tuple(r) for r in R} <= {tuple(r) for r in P[:, :2]}


def test_works_with_two_and_four_sources():
    rng = np.random.default_rng(1)
    for k in (2, 4):
        Q = rng.dirichlet(np.full(k, 2.0), size=200)
        assert stats.confidence_region(Q, space_dist='aitchison').shape == (190, k)


def test_center(P):
    g = np.exp(np.log(P).mean(axis=0))
    assert np.allclose(stats.compositional_center(P), g / g.sum())
    assert np.allclose(stats.compositional_center(P[:, :2]), g / g.sum())


@pytest.mark.parametrize('bad', [[0.0, 0.4, 0.6], [-0.1, 0.5, 0.6],
                                 [np.nan, 0.5, 0.5]])
def test_non_positive_proportions_raise(P, bad):
    Q = np.vstack([P, bad])
    with pytest.raises(ValueError, match='positive'):
        stats.confidence_region(Q, space_dist='aitchison')
    with pytest.raises(ValueError, match='positive'):
        stats.confidence_region(Q[:, :2], space_dist='aitchison')


def test_unknown_distance_raises(P):
    with pytest.raises(ValueError, match='space_dist'):
        stats.confidence_region(P[:, :2], space_dist='euclidean')
