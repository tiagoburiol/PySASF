"""
Tests of the log-ratio tools.
Run from the project root: python -m pytest tests/test_coda.py
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from pysasf import coda


@pytest.fixture(params=[2, 3, 7])
def Z(request):
    D = request.param
    return np.random.default_rng(D).dirichlet(np.full(D, 2.0), size=50)


def test_closure():
    assert np.allclose(coda.closure([1, 1, 2]), [0.25, 0.25, 0.5])
    assert np.allclose(coda.closure([[1, 3], [2, 2]], total=100), [[25, 75], [50, 50]])


def test_complete_composition():
    P = np.array([[0.2, 0.3, 0.5], [0.1, 0.1, 0.8]])
    assert np.allclose(coda.complete_composition(P), P)
    assert np.allclose(coda.complete_composition(P[:, :2]), P)
    rounded = P + [[0.0001, 0, 0], [0, 0, 0]]
    assert coda.complete_composition(rounded).shape == (2, 3)


def test_known_values():
    z = [1, np.e, np.e**2]
    assert np.allclose(coda.alr(z), [-2, -1])
    assert np.allclose(coda.alr(z, ref=0), [1, 2])
    assert np.allclose(coda.clr(z), [-1, 0, 1])
    assert np.allclose(coda.ilr(z), [-1 / np.sqrt(2), -1.5 * np.sqrt(2 / 3)])


def test_round_trips(Z):
    D = Z.shape[1]
    for ref in range(-D, D):
        assert np.allclose(coda.alr_inv(coda.alr(Z, ref), ref), Z)
    assert np.allclose(coda.clr_inv(coda.clr(Z)), Z)
    assert np.allclose(coda.ilr_inv(coda.ilr(Z)), Z)
    V = -coda.ilr_basis(D)[::-1]        # another orthonormal basis
    assert np.allclose(coda.ilr_inv(coda.ilr(Z, V), V), Z)


def test_one_composition_equals_a_row_of_the_set(Z):
    for f in (coda.alr, coda.clr, coda.ilr):
        assert np.allclose(f(Z[3]), f(Z)[3])
    assert np.allclose(coda.alr_inv(coda.alr(Z[3])), Z[3])
    assert np.allclose(coda.ilr_inv(coda.ilr(Z[3])), Z[3])


def test_scale_invariance(Z):
    scaled = Z * np.random.default_rng(0).uniform(1, 1000, (len(Z), 1))
    for f in (coda.alr, coda.clr, coda.ilr, coda.center, coda.variation_matrix):
        assert np.allclose(f(scaled), f(Z))


def test_ilr_is_an_isometry(Z):
    """Distances in ilr equal the Aitchison distance (Eq. 6) and the clr one."""
    a, b = Z[0], Z[1]
    D = len(a)
    pairs = [np.log(a[i] / a[j]) - np.log(b[i] / b[j])
             for i in range(D) for j in range(i)]
    d = np.sqrt(np.sum(np.square(pairs)) / D)
    assert np.isclose(np.linalg.norm(coda.ilr(a) - coda.ilr(b)), d)
    assert np.isclose(np.linalg.norm(coda.clr(a) - coda.clr(b)), d)


def test_center_is_the_mean_of_any_log_ratio(Z):
    """Eq. 15."""
    m = coda.center(Z)
    assert np.isclose(m.sum(), 1)
    assert np.allclose(m, coda.alr_inv(coda.alr(Z).mean(axis=0)))
    assert np.allclose(m, coda.clr_inv(coda.clr(Z).mean(axis=0)))
    assert np.allclose(m, coda.ilr_inv(coda.ilr(Z).mean(axis=0)))


def test_variation_matrix(Z):
    """Definition (Eq. 14) and relation with the covariances (Eq. 17)."""
    T = coda.variation_matrix(Z)
    D = Z.shape[1]
    for i in range(D):
        for j in range(D):
            assert np.isclose(T[i, j], np.var(np.log(Z[:, i] / Z[:, j]), ddof=1))
    V = coda.ilr_basis(D)
    assert np.allclose(np.cov(coda.ilr(Z).T), -0.5 * V @ T @ V.T)
    H = np.eye(D) - 1 / D
    assert np.allclose(np.cov(coda.clr(Z).T), -0.5 * H @ T @ H)


def test_variation_matrix_keeps_names():
    df = pd.DataFrame({'Ca': [1., 2, 4], 'K': [10., 20, 40], 'P': [3., 1, 2]})
    T = coda.variation_matrix(df)
    assert list(T.index) == list(T.columns) == ['Ca', 'K', 'P']
    assert np.isclose(T.loc['Ca', 'K'], 0)      # proportional parts


def test_extreme_scores_do_not_overflow():
    assert np.allclose(coda.clr_inv([1000., 0., -1000.]), [1, 0, 0])


@pytest.mark.parametrize('bad', [0.0, -0.1, np.nan, np.inf])
@pytest.mark.parametrize('f', [coda.alr, coda.clr, coda.ilr])
def test_non_positive_values_raise(f, bad):
    with pytest.raises(ValueError, match='1 of 2'):
        f([[0.2, 0.3, 0.5], [bad, 0.4, 0.6]])


def test_bad_arguments_raise():
    with pytest.raises(ValueError, match='orthonormal'):
        coda.ilr([1, 2, 3], V=np.ones((2, 3)))
    with pytest.raises(ValueError, match='basis must be'):
        coda.ilr([1, 2, 3], V=np.eye(3))
    for ref in (3, -4):
        with pytest.raises(IndexError):
            coda.alr([1, 2, 3], ref=ref)
        with pytest.raises(IndexError):
            coda.alr_inv([1, 2], ref=ref)
