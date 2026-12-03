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


@pytest.fixture
def four_source_file(tmp_path):
    """Small synthetic dataset with four sources (C, E, L, D) and 6 targets."""
    import pandas as pd

    df = pd.read_excel(DATAFILE)
    label = df.columns[0]
    rng = np.random.default_rng(0)
    parts = [df[df[label] == s].head(3) for s in ["C", "E", "L"]]
    extra = df[df[label] == "C"].head(3).copy()
    extra[label] = "D"
    values = extra.iloc[:, 1:].values.astype(float)
    extra.iloc[:, 1:] = values * rng.uniform(0.7, 1.3, values.shape)
    targets = df[df[label].astype(str).str.startswith("Target")].head(6)
    path = tmp_path / "four_sources.csv"
    pd.concat(parts + [extra, targets]).to_csv(path, index=False)
    return str(path)
