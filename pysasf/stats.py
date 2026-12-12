#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on jul 2024

@author: tiagoburiol
@coworker: buligonl; josue@sehnem.com
"""

import pandas as pd
import numpy as np

from pysasf import coda
from pysasf import distances
'''
Just get basic infos and print
'''
def infos(bd):
    info = pd.DataFrame()
    for key in list(bd.df_dict):
        size = bd.df_dict[key].shape[0]
        values = np.full(len(bd.tracers),size).reshape(1,len(bd.tracers))
        df_info= pd.DataFrame(values, columns=bd.tracers)
        df_info = df_info.rename(index={0: key})
        info = pd.concat((info, df_info))
    info.columns.name = 'Sample Sizes'
    #display(info)
    return(info)

def means(bd):
    means = pd.DataFrame()
    for key in list(bd.df_dict):
        df_mean = bd.df_dict[key].mean(axis=0).to_frame().transpose()
        df_mean = df_mean.rename(index={0: key})
        means = pd.concat((means, df_mean))
    means.columns.name = 'Means'
    #display(means.round(2))
    return(means.astype(float).round(2))

           
def std(bd):
    std = pd.DataFrame()
    for key in list(bd.df_dict):
        df_std = bd.df_dict[key].std(axis=0).to_frame().transpose()
        df_std = df_std.rename(index={0: key})
        std = pd.concat((std, df_std))
    std.columns.name = 'STD'
    #display(std.round(2))
    return(std.astype(float).round(2))


def randon_props_subsamples(bd, key, n, only_feasebles=False, target=None):

    key_idx = list(bd.df_dict.keys()).index(key) # coluna da fonte em combs
    size = len(bd.df_dict[key]) # tamanho da amostra daquela fonte
    rand = np.random.choice(np.arange(size), n, replace=False) # sorteia n indices

    Ps = bd.props                    # proporções já calculadas
    combs = bd.combs                 # combinações de indices de amostras
    feas = np.asarray(bd.feas, dtype=bool)  # máscara booleana das soluções factíveis

    # linhas cujo indice de amostra da fonte 'key' está no subconjunto sorteado
    mask = np.isin(combs[:, key_idx], rand)

    # se 'target' for informado, restringe às combinações daquele(s) alvo(s) em Y
    if target is not None:
        targets_idx = list(bd.df_dict.keys()).index('Y')
        mask &= np.isin(combs[:, targets_idx], target)

    # se only_feasebles, mantém apenas as soluções factíveis
    if only_feasebles:
        mask &= feas

    return combs[mask], Ps[mask]



def compositional_center(P):
    '''
    Compositional center of a set of proportions: the geometric mean of each
    part, rescaled to sum 1. It is the center used by
    confidence_region(space_dist='aitchison').
    P: N x k array, with all the sources or without the last one; all the
    proportions must be strictly positive. Returns one value per source.
    '''
    return coda.center(coda.complete_composition(P))


def confidence_region(P, p = 95, space_dist='mahalanobis'):
    '''
    The p% of the solutions (rows of P) closest to the center of the set,
    sorted by distance.

    P: N x 2 array with the first two of three proportions (P[:, 0:2]).
    space_dist:
      'mahalanobis'    Mahalanobis distance to the arithmetic mean, on the
                       proportions as they are (default);
      'mahalanobis2d'  same ordering, using only the first two columns;
      'aitchison'      Aitchison-Mahalanobis distance to the compositional
                       center (Mahalanobis on log-ratios). P may also have
                       all the sources. Needs every proportion > 0.
                       Differences are relative, so solutions with a
                       proportion close to zero are the farthest ones and
                       the result is sensitive to them.
    '''
    P0 = np.mean(P, axis=0)
    if space_dist=='mahalanobis':
        dist = distances.mahalanobis_dist(P, P0)
    elif space_dist=='mahalanobis2d':
        dist = distances.mahalanobis2d_dist(P, P0)
    elif space_dist=='aitchison':
        dist = distances.aitchison_mahalanobis_dist(P)
    else:
        raise ValueError(f"unknown space_dist '{space_dist}': use "
                         "'mahalanobis', 'mahalanobis2d' or 'aitchison'")

    sorted_idx = np.argsort(dist)
    Psorted = P[sorted_idx]

    # em ordem crescente
    end_idx = int((p/100)*len(Psorted))
    #print ("Os 95% mais próximos:", Psorted[:,:end_idx])
    return (Psorted[:end_idx,:])

'''
Get a randon subsample set
n_list is a list containing a number of elements of each source
'''
def random_subsamples(bd,nlist):
    df_dict = bd.df_dict
    ss_dict = {}
    for i, key in enumerate(df_dict.keys()):
        data = df_dict[key].values.astype(float)
        ss_dict[key]=data[np.random.choice(len(data), nlist[i], replace=False)]
    return ss_dict

'''
Get a randon props subset
'''
def random_props_subset(arr,n):
    substet = arr[np.random.choice(len(arr), n, replace=False)]
    return substet


# RANGE (BRACKET) TEST ##########################################################
# A mixture with P >= 0 and sum(P) = 1 is a weighted average of the source
# values, so a target value outside the range of the sources cannot be
# reproduced by any combination of source samples.

def tracer_envelope(bd, criterion='minmax', k=1.0):
    '''
    Feasible range of each tracer given the sources of a BasinData object.

    criterion:
      'minmax'  smallest and largest value over all source samples (loosest);
      'means'   smallest and largest source mean (strictest);
      'mean_sd' from min(mean - k*sd) to max(mean + k*sd) over the sources,
                a compromise that keeps part of the within-source spread.
                sd is the sample standard deviation (ddof=1); the lower
                limit is not clipped at zero.
    k: number of standard deviations, used only by 'mean_sd'.
    Returns a DataFrame with rows 'low' and 'high', one column per tracer.
    '''
    src = [bd.df_dict[s][bd.tracers] for s in bd.sources]
    if criterion == 'minmax':
        allsrc = pd.concat(src)
        low, high = allsrc.min(), allsrc.max()
    elif criterion == 'means':
        means = pd.DataFrame([d.mean() for d in src])
        low, high = means.min(), means.max()
    elif criterion == 'mean_sd':
        low = pd.DataFrame([d.mean() - k * d.std() for d in src]).min()
        high = pd.DataFrame([d.mean() + k * d.std() for d in src]).max()
    else:
        raise ValueError("criterion must be 'minmax', 'means' or 'mean_sd'")
    return pd.DataFrame({'low': low, 'high': high}).T


def inside_envelope(bd, criterion='minmax', key='Y', k=1.0):
    '''
    Boolean DataFrame (samples of 'key' x tracers): True where the value lies
    inside the envelope returned by tracer_envelope(bd, criterion, k).
    '''
    env = tracer_envelope(bd, criterion, k)
    Y = bd.df_dict[key][bd.tracers]
    return (Y >= env.loc['low']) & (Y <= env.loc['high'])


def bracket_index(bd, key='Y'):
    '''
    Probabilistic range test. For each sample of 'key' and each tracer, the
    percentage of source combinations (one sample from each source, as used
    by PySASF) whose range [min, max] contains the target value.

    A combination does not contain y only if all its samples are above y or
    all are below y. With f_j(>y) and f_j(<y) the fractions of samples of
    source j above and below y, the index is

        100 * (1 - prod_j f_j(>y) - prod_j f_j(<y)),

    which is exact and avoids enumerating the combinations.

    index > 0 is the same as passing the min-max test; 100 means every
    combination brackets the target. Returns a DataFrame (samples of 'key'
    x tracers) with values between 0 and 100.
    '''
    Y = bd.df_dict[key][bd.tracers]
    out = pd.DataFrame(index=Y.index, columns=bd.tracers, dtype=float)
    for t in bd.tracers:
        src = [bd.df_dict[s][t].values.astype(float) for s in bd.sources]
        y = Y[t].values.astype(float)[:, None]
        above = np.prod([(v[None, :] > y).mean(axis=1) for v in src], axis=0)
        below = np.prod([(v[None, :] < y).mean(axis=1) for v in src], axis=0)
        out[t] = 100 * (1 - above - below)
    return out


# ---------------------------------------------------------------------------
# Consistency (conservativeness) index, CI, following fingerPro
# (Lizaga et al., 2020, Sci. Total Environ. 720, 137537; fingerPro 2.1,
# functions individual_tracer_analysis / triangles_virtual_c /
# triangles_random_c).
# ---------------------------------------------------------------------------

def _source_stats(bd):
    '''Arrays (n_sources x n_tracers) with source means, sd (ddof=1) and n.'''
    srcs = [bd.df_dict[s][bd.tracers].astype(float) for s in bd.sources]
    mean = np.array([d.mean().values for d in srcs])
    sd = np.array([d.std().values for d in srcs])
    n = np.array([len(d) for d in srcs])
    return mean, sd, n


def individual_tracer_analysis(bd, target=0, key='Y', method='virtual',
                               n_iter=5000, variability='sem', seed=0):
    '''
    Solution clouds behind the CI. For each tracer, a determined system is
    solved n_iter times: the tracer itself, n_sources - 2 companion tracers
    and sum(P) = 1. Returns {tracer: array (n_iter x n_sources)} with the
    proportions found (NaN where the system is singular).

    target: index of the sample of 'key' to analyse (one mixture at a time,
        as in fingerPro).
    method: how the companion tracers are built.
        'virtual': source values ~ U(0, 1) and mixture value uniform between
                   their min and max (fingerPro's default);
        'random':  other tracers of the dataset, drawn at random.
    variability: noise added to the source means at each iteration,
        mean + t(n-1) * scale, with scale sd/sqrt(n) for 'sem' (as in
        fingerPro) or sd for 'sd' (wider, uses the full spread of the
        source samples).
    '''
    mean, sd, n = _source_stats(bd)
    S, T = mean.shape
    if S < 2:
        raise ValueError('at least two sources are needed')
    if method not in ('virtual', 'random'):
        raise ValueError("method must be 'virtual' or 'random'")
    if method == 'random' and T - 1 < S - 2:
        raise ValueError('not enough tracers for the random method')
    if variability == 'sem':
        scale = sd / np.sqrt(n)[:, None]
    elif variability == 'sd':
        scale = sd
    else:
        raise ValueError("variability must be 'sem' or 'sd'")
    y = bd.df_dict[key][bd.tracers].astype(float).values[target]
    rng = np.random.default_rng(seed)
    out = {}
    for i, tr in enumerate(bd.tracers):
        # perturbed source values, shape (n_iter, S, T)
        tdraw = np.stack([rng.standard_t(max(k - 1, 1), size=(n_iter, T)) if k > 1
                          else np.zeros((n_iter, T)) for k in n], axis=1)
        src = mean[None] + tdraw * scale[None]
        A = np.ones((n_iter, S, S))
        b = np.ones((n_iter, S))
        A[:, 0, :] = src[:, :, i]
        b[:, 0] = y[i]
        for r in range(1, S - 1):
            if method == 'virtual':
                u = rng.uniform(size=(n_iter, S))
                A[:, r, :] = u
                b[:, r] = u.min(1) + rng.uniform(size=n_iter) * (u.max(1) - u.min(1))
            else:
                others = np.array([rng.choice([k for k in range(T) if k != i],
                                              size=S - 2, replace=False)
                                   for _ in range(n_iter)])
                k = others[:, r - 1]
                A[:, r, :] = src[np.arange(n_iter), :, k]
                b[:, r] = y[k]
        W = np.full((n_iter, S), np.nan)
        ok = np.abs(np.linalg.det(A)) > 1e-12
        W[ok] = np.linalg.solve(A[ok], b[ok][..., None])[..., 0]
        out[tr] = W
    return out


def ci_from_solutions(W):
    '''
    CI (%) of one tracer from its solution cloud W (n_iter x n_sources):
    centroid of the solutions with every P in (-0.1, 1.1), cloud shifted so
    that the centroid sits at the centre of the simplex (P = 1/S), and
    percentage of the n_iter solutions with every shifted P in (0, 1).
    Returns 0 if no solution falls in the window.
    '''
    S = W.shape[1]
    win = np.all((W > -0.1) & (W < 1.1), axis=1)
    if not win.any():
        return 0.0
    shifted = W - W[win].mean(axis=0) + 1.0 / S
    inside = np.all((shifted > 0) & (shifted < 1), axis=1)
    return 100.0 * inside.sum() / len(W)


def consistency_index(bd, key='Y', targets=None, method='virtual',
                      n_iter=5000, variability='sem', seed=0):
    '''
    Consistency (conservativeness) index of each tracer, in %, for each
    sample of 'key', following fingerPro (Lizaga et al., 2020).
    Higher is better: the tracer's solutions concentrate inside the simplex
    of proportions. Because the cloud is re-centred, a tracer is not
    penalised for pointing to a dominant source; what lowers the CI is a
    cloud that is spread out (weak discrimination or a target value far from
    what the sources can produce).

    targets: list of sample indices of 'key' (default: all).
    Other arguments as in individual_tracer_analysis.
    Returns a DataFrame (samples x tracers).
    '''
    Y = bd.df_dict[key]
    targets = range(len(Y)) if targets is None else targets
    rows = {}
    for t in targets:
        sol = individual_tracer_analysis(bd, t, key, method, n_iter, variability,
                                         seed + t)
        rows[t] = {tr: ci_from_solutions(W) for tr, W in sol.items()}
    out = pd.DataFrame.from_dict(rows, orient='index')[bd.tracers]
    out.index.name = f'{key} sample'
    return out
