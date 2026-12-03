#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on jul 2024

@author: tiagoburiol
@coworker: buligonl; josue@sehnem.com
"""

import numpy as np

'''
To solve the overdetermined linear system of equations 
by least squares method
'''  
def solve_gls_4x4(y,X,S_inv):
    #print (X.shape) #7x3
    #print(S_inv.shape) #7x7
    B = S_inv.dot(X)#7x3
    C = S_inv.dot(y)#7x1
    
    AtA = np.dot(X.T,B)#3x3
    yty = np.dot(X.T,C)#3x1
    AtA = np.hstack((AtA, np.ones((X.shape[1],1))))
    AtA = np.vstack((AtA, np.ones((1,X.shape[1]+1))))
    AtA[-1,-1] = 0
    Aty = np.append(yty,[1])
    P = np.dot(np.linalg.inv(AtA),Aty)[0:X.shape[1]]
    return (P)

def solve_ols_cm(y,X):
    X = np.divide(X,y.reshape(len(X),1))
    A = X.T@X
    A = np.hstack((A, np.ones((len(A),1))))
    A = np.vstack((A, np.ones((1,len(A)+1))))
    A[-1,-1]=0
    Z = np.dot(X.T,np.ones(len(X)))
    Z = np.append(Z,[1])
    #print(A)
    #print(Z)
    P = np.linalg.inv(A)@Z
    return (P[0:-1])


def solve_ols(y,X):
    X = np.divide(X,y.reshape(len(X),1))
    y = np.ones(len(X)) 
    P = np.linalg.inv(X.T@X)@(X.T@y)
    return (P)


# BATCH SOLVERS ##################################################################
# Vectorized versions of the solvers above. They solve many systems at once:
# Y has shape (N, m) and X has shape (N, m, n), where N is the number of
# systems, m the number of tracers and n the number of sources. They return an
# (N, n) array whose row k is the solution for (Y[k], X[k]).

def _solve_with_sum_constraint(A, b):
    '''
    Solve min P^T A P - 2 b^T P subject to sum(P) = 1 for a batch of systems
    (A: (N, n, n), b: (N, n)), using the bordered (Lagrange multiplier) matrix.
    '''
    N, n, _ = A.shape
    M = np.ones((N, n+1, n+1))
    M[:, :n, :n] = A
    M[:, n, n] = 0.0
    rhs = np.ones((N, n+1))
    rhs[:, :n] = b
    return np.linalg.solve(M, rhs[..., None])[:, :n, 0]

def solve_ols_cm_batch(Y, X):
    '''Batch version of solve_ols_cm.'''
    Xn = X / Y[:, :, None]
    A = np.einsum('kmi,kmj->kij', Xn, Xn)
    b = Xn.sum(axis=1)
    return _solve_with_sum_constraint(A, b)

def solve_ols_batch(Y, X):
    '''Batch version of solve_ols.'''
    Xn = X / Y[:, :, None]
    A = np.einsum('kmi,kmj->kij', Xn, Xn)
    b = Xn.sum(axis=1)
    return np.linalg.solve(A, b[..., None])[..., 0]

def solve_gls_batch(Y, X, S_inv):
    '''Batch version of solve_gls_4x4.'''
    SX = np.einsum('ab,kbj->kaj', S_inv, X)
    A = np.einsum('kai,kaj->kij', X, SX)
    b = np.einsum('kai,ka->ki', SX, Y)
    return _solve_with_sum_constraint(A, b)


def solve_minimize(y,A):
    '''
    Minimize the sum of squared relative errors sum(((y - A P)/y)**2)
    subject to sum(P) = 1 and 0 <= P <= 1, using SLSQP.
    Works for any number of sources (columns of A).
    '''
    from scipy.optimize import minimize

    n = A.shape[1]
    P0 = np.full(n, 1.0/n)

    def f(P):
        return np.sum(((y-np.dot(A,P))/y)**2)

    cons = ({'type': 'eq', 'fun': lambda P: P.sum()-1.0},)

    S = minimize(f, P0,
                 method = "SLSQP",
                 bounds = [(0.0, 1.0)]*n,
                 constraints=cons)
    return S.x

def solve_minimize2(y,A):
    '''
    Same problem as solve_minimize, solved with the 'trust-constr' method.
    '''
    from scipy.optimize import minimize, Bounds, LinearConstraint
    #https://docs.scipy.org/doc/scipy/tutorial/optimize.html#constrained-minimization-of-multivariate-scalar-functions-minimize

    n = A.shape[1]
    P0 = np.full(n, 1.0/n)

    def f(P):
        return np.sum(((y-np.dot(A,P))/y)**2)

    lc = LinearConstraint(np.ones((1,n)), [1], [1])
    bnds = Bounds(np.zeros(n), np.ones(n))

    S = minimize(f, P0,
                 method='trust-constr',
                 constraints=lc,
                 options={'verbose': 0},
                 bounds=bnds)
    return S.x
