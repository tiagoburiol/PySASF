from itertools import product

import numpy as np
import pytest

from pysasf import solvers
from pysasf.basindata import BasinData


SINGLE = {
    "ols": lambda y, X, S: solvers.solve_ols_cm(y, X),
    "ols0": lambda y, X, S: solvers.solve_ols(y, X),
    "gls": lambda y, X, S: solvers.solve_gls_4x4(y, X, S),
}


def _sample_systems(bd, n=200, seed=0):
    rng = np.random.default_rng(seed)
    keys = list(bd.df_dict)
    idx = np.array([rng.integers(len(bd.df_dict[k]), size=n) for k in keys]).T
    X = np.stack([bd.df_dict[k].values.astype(float)[idx[:, i]]
                  for i, k in enumerate(keys[:-1])], axis=-1)
    Y = bd.df_dict["Y"].values.astype(float)[idx[:, -1]]
    return Y, X


@pytest.mark.parametrize("opt", ["ols", "ols0", "gls"])
def test_batch_solvers_match_single_solvers(fresh_basin, opt):
    Y, X = _sample_systems(fresh_basin)
    S = fresh_basin.S_inv
    batch = {
        "ols": lambda: solvers.solve_ols_cm_batch(Y, X),
        "ols0": lambda: solvers.solve_ols_batch(Y, X),
        "gls": lambda: solvers.solve_gls_batch(Y, X, S),
    }[opt]()
    single = np.array([SINGLE[opt](y, x, S) for y, x in zip(Y, X)])
    np.testing.assert_allclose(batch, single, rtol=1e-9, atol=1e-9)


def test_combinations_follow_itertools_product_order(fresh_basin):
    combs, _ = fresh_basin.calcule_all_props()
    sizes = [len(v) for v in fresh_basin.df_dict.values()]
    expected = np.array(list(product(*[range(s) for s in sizes])))
    np.testing.assert_array_equal(combs, expected)


def test_chunk_size_does_not_change_results(fresh_basin):
    c1, P1 = fresh_basin.calcule_all_props()
    c2, P2 = fresh_basin.calcule_all_props(chunk_size=997)
    np.testing.assert_array_equal(c1, c2)
    np.testing.assert_allclose(P1, P2, rtol=0, atol=1e-12)


def test_opt_solver_option(four_source_file):
    bd = BasinData(four_source_file)
    combs, Ps = bd.calcule_all_props(solve_opt="opt")
    assert Ps.shape == (len(combs), 4)
    np.testing.assert_allclose(Ps.sum(axis=1), 1.0, atol=1e-6)
