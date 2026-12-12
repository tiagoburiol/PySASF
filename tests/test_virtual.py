"""
Tests of the virtual mixtures.
Run from the project root: python -m pytest tests/test_virtual.py
"""
import os
import sys

import numpy as np
import pytest

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, root)
from pysasf import solvers, virtual
from pysasf.basindata import BasinData

ENRICHED = ['Ca', 'K', 'P']


@pytest.fixture(scope='module')
def bd():
    return BasinData(os.path.join(root, 'data', 'arvorezinha_database.xlsx'))


@pytest.fixture(scope='module')
def saved(bd, tmp_path_factory):
    folder = str(tmp_path_factory.mktemp('virtual'))
    return folder, *virtual.save_virtual_mixtures(bd, folder, enriched=ENRICHED, n=100)


def rows(truth, name):
    return truth[truth.scenario == name].reset_index(drop=True)


def test_files_load_and_proportions_are_recovered(bd, saved):
    """Without error, the model with the samples used gives back the true P."""
    folder, _, truth, _ = saved
    for name in ('ideal', 'samples'):
        b = BasinData(os.path.join(folder, name + '.csv'))
        assert b.sources == bd.sources and b.tracers == bd.tracers
        assert len(b.df_dict['Y']) == 100
        t = rows(truth, name)
        for i, y in enumerate(b.df_dict['Y'].values):
            X = [b.df_dict[s].mean().values if name == 'ideal' else
                 b.df_dict[s].values[t[f'sample_{s}'][i]] for s in b.sources]
            P = solvers.solve_ols_cm(y, np.column_stack(X))
            assert np.allclose(P, t.loc[i, [f'P_{s}' for s in b.sources]].astype(float),
                               atol=1e-5)


def test_truth_table(bd, saved):
    _, targets, truth, _ = saved
    P = truth[[f'P_{s}' for s in bd.sources]].values
    assert np.allclose(P.sum(axis=1), 1) and np.all(P > 0)
    assert truth.groupby('scenario').contaminated.sum().to_dict() == {
        'ideal': 0, 'samples': 0, 'noise': 0,
        'enrichment': 30, 'missing': 30, 'gross_error': 30}
    assert all(np.all(Y.values > 0) for Y in targets.values())


def test_contamination_changes_only_what_it_should(bd, saved):
    _, targets, truth, profile = saved
    f_cols = [f'f_{t}' for t in bd.tracers]
    for name in ('enrichment', 'gross_error'):
        F = rows(truth, name)[f_cols].values
        assert np.allclose(targets[name].values, targets['noise'].values * F)
    t = rows(truth, 'enrichment')
    others = [f'f_{c}' for c in bd.tracers if c not in ENRICHED]
    assert np.all(t[others] == 1) and np.all(t.loc[~t.contaminated, f_cols] == 1)
    assert np.all(t.loc[t.contaminated, [f'f_{c}' for c in ENRICHED]] >= 1.2)
    t = rows(truth, 'gross_error')
    assert np.all((t.loc[t.contaminated, f_cols] != 1).sum(axis=1) == 1)
    t = rows(truth, 'missing')
    q = t.missing_share.values[:, None]
    ratio = targets['missing'].values / targets['noise'].values
    clean = targets['samples'].values
    assert np.allclose(ratio, ((1 - q) * clean + q * profile.values) / clean)


def test_noise_level_and_seed(bd):
    a = virtual.virtual_mixtures(bd, ENRICHED, n=3000, seed=1)[0]
    r = a['noise'].values / a['samples'].values
    assert np.allclose(r.mean(axis=0), 1, atol=0.005)
    assert np.allclose(r.std(axis=0), 0.05, atol=0.005)
    b = virtual.virtual_mixtures(bd, ENRICHED, n=3000, seed=1)[0]
    assert all(a[k].equals(b[k]) for k in a)


def test_unknown_tracer_raises(bd):
    with pytest.raises(ValueError, match='unknown'):
        virtual.virtual_mixtures(bd, ['Xx'])
