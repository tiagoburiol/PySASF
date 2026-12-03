import numpy as np
import pytest

from pysasf import readers, stats


@pytest.fixture
def props():
    return np.random.default_rng(0).random((20, 3))


def test_get_feasebles_invalid_option(fresh_basin, props):
    with pytest.raises(ValueError, match="option"):
        fresh_basin.get_feasebles(props, option=9)


def test_set_feasebles_invalid_option(fresh_basin, props):
    with pytest.raises(ValueError, match="option"):
        fresh_basin.set_feasebles(props, option=9)


@pytest.mark.parametrize("option", [1, 2, 3])
def test_feasebles_valid_options_agree(fresh_basin, props, option):
    fresh_basin.set_feasebles(props, option=option)
    np.testing.assert_array_equal(props[fresh_basin.feas],
                                  fresh_basin.get_feasebles(props, option=option))


def test_confidence_region_invalid_distance(props):
    with pytest.raises(ValueError, match="space_dist"):
        stats.confidence_region(props[:, :2], space_dist="manhattan")


def test_read_datafile_invalid_extension():
    with pytest.raises(ValueError, match="xlsx"):
        readers.read_datafile("data.txt")


def test_invalid_solver_option(fresh_basin):
    with pytest.raises(ValueError, match="solver_option"):
        fresh_basin.set_solver_option("xyz")
    with pytest.raises(ValueError, match="solve_opt"):
        fresh_basin.calcule_all_props(solve_opt="xyz")


def test_invalid_file_format(fresh_basin, tmp_path):
    fresh_basin.output_folder = str(tmp_path)
    with pytest.raises(ValueError, match="format"):
        fresh_basin.calculate_and_save_all_proportions(format="csv")


def test_load_files_with_mixed_formats(fresh_basin):
    with pytest.raises(ValueError, match="txt"):
        fresh_basin.load_combs_and_props_from_files("a_combs.txt", "a_props.gzip")
