#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compositional data analysis: closure, log-ratio transformations and their
inverses, compositional center and variation matrix.

Equation numbers refer to Tolosana-Delgado, R.; Mueller, U.; van den
Boogaart, K. G. (2019). Geostatistics for compositional data: an overview.
Mathematical Geosciences, 51(4), 485-526.
https://doi.org/10.1007/s11004-018-9769-3

Conventions: the parts are in the last axis, so the functions take one
composition (D,) or a set of N compositions (N x D). The transformations do
not need closed data, because any constant that multiplies a row cancels
out. They do need strictly positive values: a zero has no log-ratio and must
be replaced, or the row removed, before calling them.
"""

import numpy as np
import pandas as pd


# CLOSURE #######################################################################
def closure(z, total=1.0):
    '''Rescale each composition so that its parts sum to `total`.'''
    z = np.asarray(z, dtype=float)
    return total * z / z.sum(axis=-1, keepdims=True)


def complete_composition(P, tol=1e-3):
    '''
    Array of proportions (N x D) with all the parts, each row summing to 1.

    If every row already sums to 1 (within tol, to allow for proportions
    read from rounded files) the rows are only rescaled. Otherwise the last
    part is assumed to be missing and is added as 1 - sum(P), as in the
    P[:, 0:2] arrays used for three sources.
    '''
    P = np.asarray(P, dtype=float)
    total = P.sum(axis=1, keepdims=True)
    if np.all(np.abs(total - 1) <= tol):
        return P / total
    return np.hstack((P, 1 - total))


def _log(z):
    '''Logarithm of the parts, with a clear error for zeros, negatives, NaN.'''
    z = np.asarray(z, dtype=float)
    ok = np.all((z > 0) & np.isfinite(z), axis=-1)
    if not np.all(ok):
        raise ValueError('log-ratios need strictly positive values: '
                         f'{np.sum(~ok)} of {np.size(ok)} compositions have a '
                         'part <= 0 (or not finite). Remove these rows or '
                         'replace the zeros; for proportions, use only the '
                         'feasible solutions.')
    return np.log(z)


def _exp_closure(x):
    '''closure(exp(x)), shifted by the maximum to avoid overflow.'''
    return closure(np.exp(x - x.max(axis=-1, keepdims=True)))


# ADDITIVE LOG-RATIO ############################################################
def alr(z, ref=-1):
    '''
    Additive log-ratio, ln(z_i / z_ref) for every part except the reference
    (Eq. 7, where the reference is the last part). Returns D - 1 scores, in
    the order of the remaining parts. ref: index of the reference part.
    '''
    L = _log(z)
    return np.delete(L, ref, axis=-1) - np.take(L, [ref], axis=-1)


def alr_inv(y, ref=-1):
    '''Composition (sum 1) whose alr with the same `ref` is y.'''
    y = np.asarray(y, dtype=float)
    D = y.shape[-1] + 1
    if not -D <= ref < D:
        raise IndexError(f'ref = {ref} is out of range for {D} parts')
    return _exp_closure(np.insert(y, ref % D, 0.0, axis=-1))


# CENTERED LOG-RATIO ############################################################
def clr(z):
    '''
    Centered log-ratio, ln(z_i / g(z)), with g the geometric mean of the
    parts (Eq. 8). Returns D scores that sum to 0, one per part, so their
    covariance matrix is singular.
    '''
    L = _log(z)
    return L - L.mean(axis=-1, keepdims=True)


def clr_inv(y):
    '''Composition (sum 1) whose clr is y.'''
    return _exp_closure(np.asarray(y, dtype=float))


# ISOMETRIC LOG-RATIO ###########################################################
def ilr_basis(D):
    '''
    Default orthonormal basis for ilr: matrix (D - 1) x D whose rows sum to 0
    and are orthonormal (Eq. 12). Row i compares the geometric mean of the
    first i parts with part i + 1:
        sqrt(i / (i + 1)) * ln(g(z_1, ..., z_i) / z_(i+1)),  i = 1..D-1.
    '''
    if D < 2:
        raise ValueError('a composition needs at least two parts')
    V = np.zeros((D - 1, D))
    for i in range(1, D):
        V[i - 1, :i] = 1.0 / i
        V[i - 1, i] = -1.0
        V[i - 1] *= np.sqrt(i / (i + 1))
    return V


def _check_basis(V, D):
    if V is None:
        return ilr_basis(D)
    V = np.asarray(V, dtype=float)
    if V.shape != (D - 1, D):
        raise ValueError(f'the basis must be {D - 1} x {D}, not {V.shape}')
    if not (np.allclose(V @ V.T, np.eye(D - 1)) and
            np.allclose(V.sum(axis=1), 0)):
        raise ValueError('the rows of the basis must be orthonormal and '
                         'sum to 0')
    return V


def ilr(z, V=None):
    '''
    Isometric log-ratio: D - 1 coordinates in an orthonormal basis (Eq. 10
    and 12). Euclidean distances between them are Aitchison distances.
    V: basis (D - 1) x D; default ilr_basis(D).
    '''
    L = _log(z)
    return L @ _check_basis(V, L.shape[-1]).T


def ilr_inv(y, V=None):
    '''Composition (sum 1) whose ilr in the same basis V is y.'''
    y = np.asarray(y, dtype=float)
    return _exp_closure(y @ _check_basis(V, y.shape[-1] + 1))


# DESCRIPTIVE STATISTICS ########################################################
def center(Z):
    '''
    Compositional center of a set of compositions (N x D): the geometric
    mean of each part, closed to 1 (Eq. 13).
    '''
    return _exp_closure(_log(Z).mean(axis=0))


def variation_matrix(Z, ddof=1):
    '''
    Variation matrix of a set of compositions (N x D): t_ij = var(ln(z_i/z_j))
    (Eq. 14). It is symmetric, with zeros in the diagonal. A value close to
    zero means that the two parts are nearly proportional.

    ddof=1 gives the unbiased variance (as np.cov); ddof=0, the maximum
    likelihood one. If Z is a DataFrame, the result is a DataFrame with the
    same column names.
    '''
    S = np.atleast_2d(np.cov(_log(Z).T, ddof=ddof))
    d = np.diag(S)
    T = d[:, None] + d[None, :] - 2 * S
    T = np.clip(T, 0, None)     # rounding can leave tiny negative values
    np.fill_diagonal(T, 0.0)
    if isinstance(Z, pd.DataFrame):
        return pd.DataFrame(T, index=Z.columns, columns=Z.columns)
    return T
