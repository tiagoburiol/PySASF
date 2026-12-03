"""
Range test and convex hull test for sediment fingerprinting data.

Checks whether each target (sediment sample) can be explained as a mixture
of the sources:

1. Range test: for each tracer, is the target value between the minimum
   and the maximum of the source samples?
2. Convex hull test: considering several tracers at once, can the target be
   written as a convex combination (weights >= 0, sum = 1) of the individual
   source samples?
3. Misfit to source means: the best mixture of the source means
   (what the 3-source model actually fits), measured in standard deviations.

Usage (from the project root or from the 'tests' folder):

    python tests/range_hull_test.py
    python tests/range_hull_test.py data/arvorezinha_database.xlsx
    python tests/range_hull_test.py --tracers Mn Ca P
    python tests/range_hull_test.py --tolerance 0.1

See tests/range_hull_tutorial.md for an explanation of the method and results.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize

here = os.path.dirname(os.path.abspath(__file__))


def find_datafile(name="arvorezinha_database.xlsx"):
    """Look for the data file next to this script or in the project's data folder."""
    for folder in (os.path.join(here, "data"), os.path.join(os.path.dirname(here), "data")):
        path = os.path.join(folder, name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(name)


def load(datafile, group_col="landuse", target_prefix="Target"):
    """Return (sources, targets, tracers). Targets are rows whose group starts with target_prefix."""
    df = pd.read_excel(datafile) if datafile.endswith((".xlsx", ".xls")) \
        else pd.read_csv(datafile, thousands=",")
    tracers = [c for c in df.columns if c != group_col]
    is_target = df[group_col].astype(str).str.startswith(target_prefix)
    sources = df[~is_target]
    targets = df[is_target].set_index(group_col)
    return sources, targets, tracers


def range_test(sources, targets, tracers, tolerance=0.0):
    """True where the target is outside [min, max] of the sources (widened by tolerance * range)."""
    lo, hi = sources[tracers].min(), sources[tracers].max()
    margin = tolerance * (hi - lo)
    return (targets[tracers] < lo - margin) | (targets[tracers] > hi + margin)


def in_hull(points, x):
    """Is x a convex combination of the rows of points? (linear programming feasibility)"""
    n = len(points)
    A_eq = np.vstack([points.T, np.ones(n)])
    b_eq = np.append(x, 1.0)
    res = linprog(np.zeros(n), A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    return res.status == 0


def hull_test(sources, targets, tracers):
    """Dict {target: inside?} for the convex hull of the individual source samples."""
    P = sources[tracers].values
    return {t: in_hull(P, targets.loc[t, tracers].values) for t in targets.index}


def misfit_to_means(sources, targets, tracers, group_col="landuse"):
    """
    For each target, fit proportions (>= 0, sum 1) of the source means and return
    the RMS residual in standard deviations (tracers standardized by the sources).
    """
    mu, sd = sources[tracers].mean(), sources[tracers].std()
    M = ((sources.groupby(group_col)[tracers].mean() - mu) / sd).values  # (n_sources, n_tracers)
    k = len(M)
    out = {}
    for t in targets.index:
        y = ((targets.loc[t, tracers] - mu) / sd).values
        res = minimize(lambda p: np.sum((M.T @ p - y) ** 2), np.ones(k) / k,
                       bounds=[(0, 1)] * k,
                       constraints={"type": "eq", "fun": lambda p: p.sum() - 1})
        out[t] = np.sqrt(res.fun / len(tracers))
    return pd.Series(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datafile", nargs="?", default=None)
    parser.add_argument("--tracers", nargs="+", default=None,
                        help="test only this tracer subset in the hull test")
    parser.add_argument("--tolerance", type=float, default=0.1,
                        help="extra tolerance for the range test, as a fraction of the source range")
    parser.add_argument("--target-prefix", default="Target")
    args = parser.parse_args()

    datafile = args.datafile or find_datafile()
    sources, targets, tracers = load(datafile, target_prefix=args.target_prefix)
    print(f"File: {datafile}")
    print(f"Sources: {sources['landuse'].value_counts(sort=False).to_dict()}")
    print(f"Targets: {len(targets)}   Tracers: {tracers}\n")

    # 1. Range test
    out = range_test(sources, targets, tracers)
    print("=== RANGE TEST (source min-max) ===")
    print(out.replace({True: "OUT", False: "ok"}).to_string(), "\n")
    print("Targets out of range per tracer:", out.sum().to_dict())
    out_tol = range_test(sources, targets, tracers, args.tolerance)
    print(f"With {args.tolerance:.0%} tolerance:          ", out_tol.sum().to_dict())
    print("Targets passing every tracer:", list(targets.index[~out.any(axis=1)]), "\n")

    # 2. Convex hull test
    print("=== CONVEX HULL TEST (individual source samples) ===")
    passing = [t for t in tracers if out[t].sum() == 0]
    subsets = [args.tracers] if args.tracers else [tracers, passing]
    for tr in subsets:
        if not tr:
            continue
        res = hull_test(sources, targets, tr)
        inside = [t for t, v in res.items() if v]
        print(f"{tr}: {len(inside)}/{len(targets)} inside -> {inside}")
    print()

    # 3. Misfit to the source means
    print("=== MISFIT TO THE BEST MIXTURE OF SOURCE MEANS (RMS, in std devs) ===")
    for tr in subsets:
        if not tr:
            continue
        e = misfit_to_means(sources, targets, tr)
        print(f"{tr}: median={e.median():.2f}  max={e.max():.2f}  (worst: {e.idxmax()})")


if __name__ == "__main__":
    main()
