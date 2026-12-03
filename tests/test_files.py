import os

import numpy as np
import pytest

from pysasf.basindata import BasinData


@pytest.mark.parametrize("fmt", ["txt", "gzip"])
def test_save_and_load_four_sources(four_source_file, tmp_path, fmt):
    if fmt == "gzip":
        pytest.importorskip("pyarrow")
    bd = BasinData(four_source_file)
    assert bd.sources == ["C", "E", "L", "D"]
    bd.set_output_folder(str(tmp_path / "out"))
    bd.calculate_and_save_all_proportions(format=fmt, load=False)

    prefix = os.path.join(bd.output_folder, bd.filename)
    combs, props = bd.load_combs_and_props_from_files(
        prefix + "_combs." + fmt, prefix + "_props." + fmt)
    n = 3 * 3 * 3 * 3 * 6
    assert combs.shape == (n, 5)
    assert props.shape == (n, 4)
    np.testing.assert_allclose(props.sum(axis=1), 1.0, atol=1e-3)

    feas = bd.load_feasebles_from_file(prefix + "_feas." + fmt)
    assert feas.shape == (n,)
