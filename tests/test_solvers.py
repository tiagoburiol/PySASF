import numpy as np
import pytest

from pysasf import solvers


def _system(bd, sample=0, sources=None):
    sources = sources or bd.sources
    X = np.array([bd.df_dict[k].values[sample] for k in sources]).T.astype(float)
    y = bd.df_dict["Y"].values[sample].astype(float)
    return y, X


def _objective(y, X, P):
    return np.sum(((y - X @ P) / y) ** 2)


@pytest.mark.parametrize("solver", [solvers.solve_minimize, solvers.solve_minimize2])
@pytest.mark.parametrize("sample", [0, 1, 2, 5])
def test_minimize_solvers_respect_constraints(fresh_basin, solver, sample):
    y, X = _system(fresh_basin, sample)
    P = solver(y, X)
    assert P.shape == (3,)
    assert P.sum() == pytest.approx(1.0, abs=1e-6)
    assert np.all(P >= -1e-8) and np.all(P <= 1 + 1e-8)


def test_minimize_matches_ols_when_ols_is_feasible(fresh_basin):
    # solve_ols_cm minimizes the same objective with sum(P) = 1 only, so when
    # its solution is inside [0, 1] the bounded minimizers must agree with it.
    checked = 0
    for sample in range(9):
        y, X = _system(fresh_basin, sample)
        P_ols = solvers.solve_ols_cm(y, X)
        if np.all(P_ols > 0) and np.all(P_ols < 1):
            np.testing.assert_allclose(solvers.solve_minimize(y, X), P_ols, atol=1e-4)
            np.testing.assert_allclose(solvers.solve_minimize2(y, X), P_ols, atol=1e-4)
            checked += 1
    assert checked > 0


def test_minimize_is_not_worse_than_alternative(fresh_basin):
    y, X = _system(fresh_basin, 1)
    P1 = solvers.solve_minimize(y, X)
    P2 = solvers.solve_minimize2(y, X)
    assert _objective(y, X, P1) == pytest.approx(_objective(y, X, P2), rel=1e-3)


@pytest.mark.parametrize("solver", [solvers.solve_minimize, solvers.solve_minimize2])
def test_minimize_solvers_accept_four_sources(fresh_basin, solver):
    y, X3 = _system(fresh_basin, 0)
    X = np.hstack([X3, X3[:, [0]] * 1.1])
    P = solver(y, X)
    assert P.shape == (4,)
    assert P.sum() == pytest.approx(1.0, abs=1e-6)
