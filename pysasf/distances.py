#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on jul 2024

@author: tiagoburiol
@coworker: buligonl; josue@sehnem.com
"""

import numpy as np

from pysasf import coda


def mahalanobis_dist(P_arr, P0):
    '''
    Mahalanobis distance from each point (row) of P_arr to P0, using the
    covariance of P_arr. Same result as scipy.spatial.distance.mahalanobis.
    '''
    P_arr = np.asarray(P_arr, dtype=float)
    S_inv = np.linalg.inv(np.cov(P_arr.T))
    v = P_arr - np.asarray(P0, dtype=float)
    return np.sqrt(np.einsum('ki,ij,kj->k', v, S_inv, v))

def euclidean_dist(P_arr, P0):
    '''
    Euclidean distance from each point (row) of P_arr to P0.
    '''
    P_arr = np.asarray(P_arr, dtype=float)
    return np.linalg.norm(P_arr - np.asarray(P0, dtype=float), axis=1)
'''
# Same result of mahalanobis from scipy
def mahalanobis0_dist(P_arr, Pm):
    #print(P_arr.shape)
    #Pm = np.mean(P_arr, axis=0)
    #print(Pm)
    vect = np.full((len(P_arr),P_arr.shape[1]),Pm)-P_arr
    S = np.cov(P_arr.T)
    dist = []
    for v in vect:
        d = np.dot(np.dot(v.T, np.linalg.inv(S)), v)
        dist.append(d)
    dist = np.array(dist)
    return dist
'''

def mahalanobis2d_dist(P_arr, P0):
    '''
    Squared Mahalanobis distance from each point to P0, using only the first
    two coordinates of the points.
    '''
    P_arr = np.asarray(P_arr, dtype=float)[:, 0:2]
    S_inv = np.linalg.inv(np.cov(P_arr.T))
    v = P_arr - np.asarray(P0, dtype=float)[0:2]
    return np.einsum('ki,ij,kj->k', v, S_inv, v)


# COMPOSITIONAL (LOG-RATIO) DISTANCE ##########################################
def aitchison_mahalanobis_dist(P_arr, P0=None):
    '''
    Aitchison-Mahalanobis distance of each composition (row of P_arr) to P0:
    the Mahalanobis distance computed on log-ratios, with the covariance of
    P_arr (Tolosana-Delgado et al., 2019, Math. Geosci. 51, 485-526, Eq. 18).
    It does not depend on the log-ratio chosen (their Proposition 5).

    P_arr: N x k proportions, with all the parts or without the last one
        (see coda.complete_composition). All the parts must be > 0.
    P0: reference composition, with the same columns as P_arr (default: the
        compositional center of P_arr).
    '''
    Y = coda.ilr(coda.complete_composition(P_arr))
    if P0 is None:
        y0 = Y.mean(axis=0)     # ilr of the compositional center
    else:
        y0 = coda.ilr(coda.complete_composition(np.atleast_2d(P0)))[0]
    S_inv = np.linalg.inv(np.atleast_2d(np.cov(Y.T)))
    D = Y - y0
    return np.sqrt(np.einsum('ij,jk,ik->i', D, S_inv, D))
