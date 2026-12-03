"""Regression tests against the known results for the Arvorezinha dataset
(Clarke and Minella, 2016)."""
import numpy as np

from pysasf import stats


def test_dataset_structure(fresh_basin):
    assert fresh_basin.sources == ["C", "E", "L"]
    assert fresh_basin.tracers == ["Fe", "Mn", "Cu", "Zn", "Ca", "K", "P"]
    sizes = {k: len(v) for k, v in fresh_basin.df_dict.items()}
    assert sizes == {"C": 9, "E": 9, "L": 20, "Y": 24}


def test_means(fresh_basin):
    means = fresh_basin.means()
    assert means.loc["C", "Fe"] == 6.21
    assert means.loc["C", "Mn"] == 1470.45


def test_number_of_combinations(basin):
    assert np.shape(basin.combs) == (38880, 4)
    assert basin.props.shape == (38880, 3)


def test_proportions_sum_to_one(basin):
    np.testing.assert_allclose(basin.props.sum(axis=1), 1.0, atol=1e-9)


def test_number_of_feasible_solutions(basin):
    assert int(np.sum(basin.feas)) == 8132


def test_confidence_region_size(basin):
    Pfea = basin.props[np.asarray(basin.feas)]
    Pcr = stats.confidence_region(Pfea[:, 0:2], space_dist="mahalanobis")
    assert len(Pcr) == 7725


def test_mean_feasible_proportions(basin):
    Pfea = basin.props[np.asarray(basin.feas)]
    np.testing.assert_allclose(Pfea.mean(axis=0),
                               [0.339917, 0.245394, 0.414688], atol=1e-6)


def test_subsamples_restrict_to_drawn_indices(basin):
    np.random.seed(0)
    combs, Ps = stats.randon_props_subsamples(basin, "Y", 4)
    assert len(np.unique(combs[:, 3])) == 4
    assert len(combs) == len(Ps) == 9 * 9 * 20 * 4
