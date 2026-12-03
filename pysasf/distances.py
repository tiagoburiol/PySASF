#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on jul 2024

@author: tiagoburiol
@coworker: buligonl; josue@sehnem.com
"""

import numpy as np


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
