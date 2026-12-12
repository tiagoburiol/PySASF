#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Virtual mixtures: synthetic targets with known source proportions, built
from the real source samples of a database. They are used to check whether a
method recovers proportions that are known in advance.

The scenarios are paired: target i has the same true proportions, the same
source samples and the same analytical error in all of them, so differences
between scenarios come only from what each one adds.

  ideal         mixture of the source means, no error
  samples       mixture of one sample drawn from each source, no error
  noise         'samples' + analytical error
  enrichment    'noise'; a share of the targets has some tracers enriched
  missing       'noise'; a share of the targets receives material from a
                source that is not in the database
  gross_error   'noise'; a share of the targets has one anomalous tracer

Command line (from the project root):

    python -m pysasf.virtual data/arvorezinha_database.xlsx \
        data/virtual_arvorezinha --enriched Ca K P
"""
import argparse
import os

import numpy as np
import pandas as pd

from pysasf.basindata import BasinData

SCENARIOS = ('ideal', 'samples', 'noise', 'enrichment', 'missing',
             'gross_error')


def virtual_mixtures(bd, enriched, n=200, alpha=1.0, cv=0.05,
                     contaminated=0.3, enrichment=(1.2, 1.5),
                     missing_share=(0.2, 0.5), missing_sd=0.5,
                     gross=(2.0, 4.0), seed=42):
    '''
    Virtual targets for all the SCENARIOS.

    enriched: tracers affected in the 'enrichment' scenario.
    n: number of targets per scenario.
    alpha: parameter of the symmetric Dirichlet distribution of the true
        proportions (1 = uniform over the simplex).
    cv: coefficient of variation of the analytical error (multiplicative,
        lognormal with mean 1, independent for each tracer).
    contaminated: share of contaminated targets in the last three scenarios
        (the same targets in the three).
    enrichment: range of the enrichment factor, drawn for each target and
        tracer.
    missing_share: range of the share of the mixture that comes from the
        missing source. Its profile is drawn once: the mean of the source
        means times a lognormal factor per tracer, with standard deviation
        missing_sd in log units.
    gross: range of the anomaly factor; the tracer is drawn at random and
        its value is multiplied or divided by the factor (equal chances).

    Returns (targets, truth, missing_profile):
      targets  dict scenario -> DataFrame (n x tracers);
      truth    DataFrame with one row per scenario and target:
               P_<source>      true proportions among the known sources
                               (they sum to 1 also in 'missing');
               sample_<source> 0-based index of the source sample used, the
                               same index as in BasinData.combs (-1 in
                               'ideal', which uses the means);
               contaminated    True if the target was altered;
               missing_share   share of the missing source;
               f_<tracer>      factor applied to the tracer by the
                               contamination, without the analytical error;
      missing_profile  Series with the tracers of the missing source.
    '''
    unknown = set(enriched) - set(bd.tracers)
    if unknown:
        raise ValueError(f'unknown tracers: {sorted(unknown)}')
    rng = np.random.default_rng(seed)
    S, T = len(bd.sources), len(bd.tracers)
    X = [bd.df_dict[s][bd.tracers].values.astype(float) for s in bd.sources]
    means = np.array([x.mean(axis=0) for x in X])                # S x T

    P = rng.dirichlet(np.full(S, alpha), size=n)
    idx = np.column_stack([rng.integers(len(x), size=n) for x in X])
    picked = np.stack([x[i] for x, i in zip(X, idx.T)], axis=1)  # n x S x T
    s2 = np.log(1 + cv**2)
    noise = np.exp(rng.normal(-s2 / 2, np.sqrt(s2), size=(n, T)))
    bad = np.zeros(n, dtype=bool)
    bad[rng.choice(n, int(round(contaminated * n)), replace=False)] = True

    mix = np.einsum('ns,nst->nt', P, picked)

    f_enrich = np.ones((n, T))
    cols = [bd.tracers.index(t) for t in enriched]
    f_enrich[np.ix_(bad, cols)] = rng.uniform(*enrichment,
                                              size=(bad.sum(), len(cols)))

    profile = means.mean(axis=0) * np.exp(rng.normal(0, missing_sd, size=T))
    share = np.where(bad, rng.uniform(*missing_share, size=n), 0.0)
    mix_missing = (1 - share)[:, None] * mix + share[:, None] * profile

    f_gross = np.ones((n, T))
    f = rng.uniform(*gross, size=n) ** rng.choice([-1, 1], size=n)
    col = rng.integers(T, size=n)
    f_gross[bad, col[bad]] = f[bad]

    ones = np.ones((n, T))
    none, zero = np.zeros(n, dtype=bool), np.zeros(n)
    cases = {'ideal': (P @ means, ones, none, zero),
             'samples': (mix, ones, none, zero),
             'noise': (mix * noise, ones, none, zero),
             'enrichment': (mix * noise * f_enrich, f_enrich, bad, zero),
             'missing': (mix_missing * noise, ones, bad, share),
             'gross_error': (mix * noise * f_gross, f_gross, bad, zero)}

    targets, truth = {}, []
    for name in SCENARIOS:
        Y, factors, flag, q = cases[name]
        targets[name] = pd.DataFrame(Y, columns=bd.tracers)
        t = pd.DataFrame({'scenario': name, 'target': np.arange(1, n + 1)})
        t[[f'P_{s}' for s in bd.sources]] = P
        t[[f'sample_{s}' for s in bd.sources]] = -1 if name == 'ideal' else idx
        t['contaminated'] = flag
        t['missing_share'] = q
        t[[f'f_{c}' for c in bd.tracers]] = factors
        truth.append(t)
    return (targets, pd.concat(truth, ignore_index=True),
            pd.Series(profile, index=bd.tracers, name='missing'))


def save_virtual_mixtures(bd, folder, group_col='landuse', **kwargs):
    '''
    Generate the virtual mixtures (kwargs go to virtual_mixtures) and save
    in folder: one <scenario>.csv with the real sources and the virtual
    targets, ready for BasinData; truth.csv; and missing_source.csv.
    '''
    targets, truth, profile = virtual_mixtures(bd, **kwargs)
    os.makedirs(folder, exist_ok=True)
    sources = []
    for s in bd.sources:
        d = bd.df_dict[s][bd.tracers].copy()
        d.insert(0, group_col, s)
        sources.append(d)
    for name, Y in targets.items():
        Y = Y.copy()
        Y.insert(0, group_col, [f'Target {i + 1}' for i in range(len(Y))])
        pd.concat(sources + [Y]).to_csv(os.path.join(folder, name + '.csv'),
                                        index=False, float_format='%.10g')
    truth.to_csv(os.path.join(folder, 'truth.csv'), index=False,
                 float_format='%.10g')
    profile.to_frame().T.to_csv(os.path.join(folder, 'missing_source.csv'),
                                index=False, float_format='%.10g')
    return targets, truth, profile


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Generate virtual mixtures.')
    ap.add_argument('database')
    ap.add_argument('folder')
    ap.add_argument('--enriched', nargs='+', required=True,
                    help="tracers altered in the 'enrichment' scenario")
    ap.add_argument('-n', type=int, default=200, help='targets per scenario')
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    save_virtual_mixtures(BasinData(a.database), a.folder,
                          enriched=a.enriched, n=a.n, seed=a.seed)
    print('Saved in', a.folder, ':', ', '.join(SCENARIOS))
