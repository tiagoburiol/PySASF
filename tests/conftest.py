import os
import sys

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pysasf.basindata import BasinData  # noqa: E402

DATAFILE = os.path.join(ROOT, "data", "arvorezinha_database.xlsx")


@pytest.fixture(scope="session")
def basin():
    """Arvorezinha dataset with all proportions computed (default 'ols' solver)."""
    bd = BasinData(DATAFILE)
    combs, props = bd.calcule_all_props(solve_opt="ols")
    bd.combs = np.asarray(combs)
    bd.props = props
    return bd


@pytest.fixture
def fresh_basin():
    """Arvorezinha dataset without proportions computed."""
    return BasinData(DATAFILE)
