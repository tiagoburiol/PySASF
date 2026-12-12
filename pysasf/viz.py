#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Visualization tools for diagnosing and interpreting sediment fingerprinting
results computed with PySASF.

The functions are organized in four groups, following the order of an
analysis:

1. Data checks (before the mixing model)
   range_test, plot_tracer_ranges, pca_biplot, tracer_correlation,
   plot_tracer_correlation, condition_numbers, plot_condition_numbers
2. Proportions (the result)
   plot_ternary, plot_ternary_grid, plot_props_histograms,
   props_by_target, plot_props_by_target,
   props_frame, dirichlet_correlation, plot_corner
3. Diagnostics (where does uncertainty come from?)
   feasibility_by_sample, plot_feasibility_by_sample,
   plot_feasibility_matrix, relative_residuals, plot_residuals_by_tracer,
   compute_props, plot_solver_comparison
4. Sampling design (Clarke and Minella, 2016)
   repeat_subsampling, summarize_subsampling, plot_sampling_curves,
   plot_subsampling_props

Every plotting function returns the matplotlib Figure, so it can be saved
with ``fig.savefig(path)``. Functions that need the proportions expect a
BasinData object whose ``combs``, ``props`` and ``feas`` attributes are
filled (e.g. after ``calculate_and_save_all_proportions(load=True)``).

Only numpy, pandas, scipy and matplotlib are required.

@author: tiagoburiol
@coworker: buligonl; josue@sehnem.com
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from matplotlib.path import Path
from scipy.spatial import ConvexHull

from pysasf import stats
from pysasf import solvers

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
# Categorical colors for sources, in fixed order (validated colorblind-safe
# for up to three series shown together). Targets are drawn in dark ink and
# values that fail a check use the reserved "critical" color.
SOURCE_COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600',
                 '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
TARGET_COLOR = '#191919'
CRITICAL_COLOR = '#dc3c3d'
INK = '#191919'
INK2 = '#666666'
GRID = '#e7e7e7'
AXIS = '#c2c2c2'
NEUTRAL = '#efefef'

SEQ_CMAP = LinearSegmentedColormap.from_list(
    'pysasf_seq', ['#f4f9ff', '#cce3fd', '#84b9f3', '#338ced',
                   '#1b64be', '#0e3d7e'])
DIV_CMAP = LinearSegmentedColormap.from_list(
    'pysasf_div', ['#0e3d7e', '#338ced', NEUTRAL, '#ec4647', '#9e1f20'])


def _style(ax, grid_axis='y'):
    """Recessive axes: no top/right spines, hairline grid, gray ticks."""
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    ax.title.set_color(INK)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    return ax


def source_colors(bd):
    """Dictionary group name -> color (sources in fixed order, 'Y' in ink)."""
    colors = {s: SOURCE_COLORS[i % len(SOURCE_COLORS)]
              for i, s in enumerate(bd.sources)}
    colors['Y'] = TARGET_COLOR
    return colors


def _groups(bd):
    return list(bd.df_dict.keys())


def _check_props(bd):
    if bd.combs is None or len(bd.combs) == 0 or bd.feas is None:
        raise ValueError("BasinData has no proportions loaded. Run "
                         "calculate_and_save_all_proportions(load=True) or "
                         "load_combs_and_props_from_files() first.")
    return (np.asarray(bd.combs), np.asarray(bd.props),
            np.asarray(bd.feas, dtype=bool))


# ===========================================================================
# 1. DATA CHECKS
# ===========================================================================
def range_test(bd):
    """
    Range (bracket) test for each tracer.

    For a linear mixing model, a target can only be explained if, for every
    tracer, its value lies between the source values. Two criteria are
    reported:

    - 'means': the target lies between the smallest and the largest source
      mean (what the mixing model actually requires on average);
    - 'minmax': the target lies between the smallest and the largest
      individual source sample (a more lenient criterion).

    Returns a DataFrame indexed by tracer.
    """
    Y = bd.df_dict['Y']
    rows = []
    for t in bd.tracers:
        vals = np.concatenate([bd.df_dict[s][t].values.astype(float)
                               for s in bd.sources])
        means = [bd.df_dict[s][t].astype(float).mean() for s in bd.sources]
        lo, hi = vals.min(), vals.max()
        mlo, mhi = min(means), max(means)
        y = Y[t].values.astype(float)
        rows.append({
            'tracer': t,
            'sources_mean_min': mlo,
            'sources_mean_max': mhi,
            'sources_min': lo,
            'sources_max': hi,
            'targets_mean': y.mean(),
            'targets_mean_inside': bool(mlo <= y.mean() <= mhi),
            'pct_targets_inside_means': 100 * np.mean((y >= mlo) & (y <= mhi)),
            'pct_targets_inside_minmax': 100 * np.mean((y >= lo) & (y <= hi)),
        })
    return pd.DataFrame(rows).set_index('tracer')


def plot_tracer_ranges(bd, tracers=None, ncols=4, seed=0):
    """
    One panel per tracer with all samples of each source and of the targets.

    The shaded band is the range of the source means (the interval the
    mixing model can reach on average); dashed lines mark the smallest and
    largest individual source sample. Targets outside the band are drawn in
    the 'critical' color.
    """
    tracers = list(bd.tracers if tracers is None else tracers)
    colors = source_colors(bd)
    groups = bd.sources + ['Y']
    rt = range_test(bd)
    rng = np.random.default_rng(seed)

    nrows = int(np.ceil(len(tracers) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.0 * nrows),
                             squeeze=False)
    for ax, t in zip(axes.ravel(), tracers):
        r = rt.loc[t]
        ax.axhspan(r.sources_mean_min, r.sources_mean_max, color=NEUTRAL,
                   zorder=0)
        for v in (r.sources_min, r.sources_max):
            ax.axhline(v, color=AXIS, ls='--', lw=1, zorder=0)
        for i, g in enumerate(groups):
            v = bd.df_dict[g][t].values.astype(float)
            x = i + rng.uniform(-0.18, 0.18, len(v))
            ax.boxplot(v, positions=[i], widths=0.5, showfliers=False,
                       medianprops=dict(color=INK, lw=1.5),
                       boxprops=dict(color=AXIS), whiskerprops=dict(color=AXIS),
                       capprops=dict(color=AXIS), zorder=1)
            if g == 'Y':
                out = (v < r.sources_mean_min) | (v > r.sources_mean_max)
                ax.scatter(x[~out], v[~out], s=14, color=TARGET_COLOR,
                           zorder=3, linewidths=0)
                ax.scatter(x[out], v[out], s=14, color=CRITICAL_COLOR,
                           zorder=3, linewidths=0)
            else:
                ax.scatter(x, v, s=14, color=colors[g], zorder=3,
                           linewidths=0)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(groups)
        pct_out = 100 - r.pct_targets_inside_means
        ax.set_title(f'{t}  ({pct_out:.0f}% of targets outside)', fontsize=10)
        _style(ax)
    for ax in axes.ravel()[len(tracers):]:
        ax.set_visible(False)

    handles = [Patch(color=NEUTRAL, label='range of source means'),
               Line2D([], [], color=AXIS, ls='--', label='min / max source sample'),
               Line2D([], [], marker='o', ls='', color=TARGET_COLOR,
                      label='target inside'),
               Line2D([], [], marker='o', ls='', color=CRITICAL_COLOR,
                      label='target outside (!)')]
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def pca_biplot(bd, standardize=True, log=False, show_loadings=True,
               annotate_targets=True, ax=None):
    """
    PCA fitted on the source samples, with the targets projected on it.

    Because the projection is linear, a mixture of the source means falls
    inside the polygon of the projected source means. A target outside the
    polygon cannot be written as a mixture of the source means (it may
    still be reached with particular source samples, which is what the
    feasible combinations do). The converse is not guaranteed: inside in
    2D does not prove inside in the full tracer space.

    Returns the Figure. The scores are attached as ``fig.pca`` (a dict with
    'scores', 'target_scores', 'explained', 'loadings', 'target_inside').
    """
    groups = bd.sources
    colors = source_colors(bd)
    X = np.vstack([bd.df_dict[s].values.astype(float) for s in groups])
    labels = np.concatenate([[s] * len(bd.df_dict[s]) for s in groups])
    Yt = bd.df_dict['Y'].values.astype(float)
    if log:
        X, Yt = np.log(X), np.log(Yt)
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=1) if standardize else np.ones(X.shape[1])
    Z = (X - mu) / sd
    _, S, Vt = np.linalg.svd(Z, full_matrices=False)
    explained = S**2 / np.sum(S**2)
    W = Vt[:2].T
    scores = Z @ W
    tscores = ((Yt - mu) / sd) @ W
    centroids = np.array([scores[labels == s].mean(axis=0) for s in groups])

    if len(groups) >= 3:
        hull = ConvexHull(centroids)
        poly = centroids[hull.vertices]
        inside = Path(poly).contains_points(tscores)
    else:
        poly, inside = centroids, np.zeros(len(tscores), dtype=bool)

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 6))
    else:
        fig = ax.figure
    ax.add_patch(Polygon(poly, closed=True, facecolor=NEUTRAL,
                         edgecolor=INK2, lw=1, zorder=0))
    for s in groups:
        p = scores[labels == s]
        ax.scatter(p[:, 0], p[:, 1], s=28, color=colors[s], label=f'source {s}',
                   edgecolors='white', linewidths=0.8, zorder=2)
    for c, s in zip(centroids, groups):
        ax.scatter(*c, s=120, marker='s', color=colors[s], edgecolors='white',
                   linewidths=1.5, zorder=4)
        ax.annotate(s, c, xytext=(6, 6), textcoords='offset points',
                    fontsize=11, fontweight='bold', color=INK)
    ax.scatter(tscores[inside, 0], tscores[inside, 1], s=40, marker='^',
               color=TARGET_COLOR, label='target inside polygon of means', zorder=3,
               edgecolors='white', linewidths=0.8)
    ax.scatter(tscores[~inside, 0], tscores[~inside, 1], s=40, marker='^',
               color=CRITICAL_COLOR, label='target outside polygon of means (!)',
               zorder=3, edgecolors='white', linewidths=0.8)
    if annotate_targets:
        for i, p in enumerate(tscores):
            ax.annotate(str(i + 1), p, xytext=(3, -9), textcoords='offset points',
                        fontsize=7, color=INK2)

    if show_loadings:
        allpts = np.vstack([scores, tscores])
        scale = 0.8 * np.abs(allpts).max() / np.abs(W).max()
        for j, t in enumerate(bd.tracers):
            ax.annotate('', xy=W[j] * scale, xytext=(0, 0),
                        arrowprops=dict(arrowstyle='->', color=INK2, lw=1))
            ax.text(*(W[j] * scale * 1.08), t, color=INK2, fontsize=9,
                    ha='center', va='center')
    ax.axhline(0, color=GRID, lw=0.8, zorder=0)
    ax.axvline(0, color=GRID, lw=0.8, zorder=0)
    ax.set_xlabel(f'PC1 ({100 * explained[0]:.1f}% of source variance)')
    ax.set_ylabel(f'PC2 ({100 * explained[1]:.1f}% of source variance)')
    ax.set_title('PCA of the sources with targets projected')
    ax.legend(frameon=False, fontsize=9, loc='best')
    _style(ax, grid_axis=None)
    ax.set_aspect('equal', adjustable='datalim')
    fig.tight_layout()
    fig.pca = dict(scores=scores, target_scores=tscores, explained=explained,
                   loadings=pd.DataFrame(W, index=bd.tracers,
                                         columns=['PC1', 'PC2']),
                   target_inside=inside)
    return fig


def tracer_correlation(bd, kind='within', method='pearson'):
    """
    Correlation matrix between tracers.

    kind='within' : each source is centered on its own mean before pooling,
                    so the matrix shows how tracers co-vary *inside* a source
                    (redundant information / correlated noise).
    kind='pooled' : source samples pooled as they are (includes the
                    differences between sources).
    kind='targets': only the target samples.
    """
    if kind == 'targets':
        df = bd.df_dict['Y'].astype(float)
    else:
        parts = []
        for s in bd.sources:
            d = bd.df_dict[s].astype(float)
            parts.append(d - d.mean() if kind == 'within' else d)
        df = pd.concat(parts, ignore_index=True)
    return df.corr(method=method)


def plot_tracer_correlation(bd, kind='within', method='pearson', ax=None):
    """Lower-triangle heatmap of tracer correlations (see tracer_correlation)."""
    corr = tracer_correlation(bd, kind, method)
    n = len(corr)
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    data = np.ma.masked_array(corr.values, mask)
    if ax is None:
        fig, ax = plt.subplots(figsize=(5.2, 4.6))
    else:
        fig = ax.figure
    im = ax.imshow(data, cmap=DIV_CMAP, vmin=-1, vmax=1)
    for i in range(n):
        for j in range(i + 1):
            v = corr.values[i, j]
            ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=8,
                    color='white' if abs(v) > 0.6 else INK)
    ax.set_xticks(range(n))
    ax.set_xticklabels(corr.columns)
    ax.set_yticks(range(n))
    ax.set_yticklabels(corr.index)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(colors=INK2, length=0)
    ax.set_title(f'Tracer correlation ({kind})', color=INK)
    fig.colorbar(im, ax=ax, shrink=0.8).ax.tick_params(colors=INK2)
    fig.tight_layout()
    return fig


def _design(bd, combs):
    """Source matrices X (N x tracers x sources) and targets y (N x tracers)."""
    groups = _groups(bd)
    X = np.stack([bd.df_dict[s].values.astype(float)[combs[:, groups.index(s)]]
                  for s in bd.sources], axis=-1)
    y = bd.df_dict['Y'].values.astype(float)[combs[:, groups.index('Y')]]
    return X, y


def condition_numbers(bd, combs=None):
    """
    Condition number of the scaled system X/y solved for each combination
    (the matrix used by the 'ols' solver). Large values mean the source
    profiles are nearly collinear for that combination and the proportions
    are very sensitive to small changes in the data.
    """
    combs = _check_props(bd)[0] if combs is None else np.asarray(combs)
    X, y = _design(bd, combs)
    A = X / y[:, :, None]
    return np.linalg.cond(A)


def plot_condition_numbers(bd, bins=60, ax=None):
    """Histogram (log scale) of condition numbers, feasible vs infeasible."""
    combs, _, feas = _check_props(bd)
    k = condition_numbers(bd, combs)
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 3.5))
    else:
        fig = ax.figure
    edges = np.logspace(np.log10(k.min()), np.log10(k.max()), bins)
    ax.hist(k[~feas], bins=edges, color=AXIS, label='infeasible solutions')
    ax.hist(k[feas], bins=edges, color=SOURCE_COLORS[0], alpha=0.85,
            label='feasible solutions')
    ax.set_xscale('log')
    ax.set_xlabel('condition number of X / y')
    ax.set_ylabel('combinations')
    ax.set_title('Conditioning of the mixing system')
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    fig.tight_layout()
    fig.condition_numbers = k
    return fig


# ===========================================================================
# 2. PROPORTIONS
# ===========================================================================
_SQ3 = np.sqrt(3) / 2


def _as3(P):
    P = np.asarray(P, dtype=float)
    if P.ndim == 1:
        P = P[None, :]
    if P.shape[1] == 2:
        P = np.column_stack([P, 1 - P.sum(axis=1)])
    if P.shape[1] != 3:
        raise ValueError('Ternary plots need exactly three sources.')
    return P


def to_ternary(P):
    """Cartesian coordinates of proportions (P1 at left, P2 right, P3 top)."""
    P = _as3(P)
    P = P / P.sum(axis=1, keepdims=True)
    return np.column_stack([P[:, 1] + 0.5 * P[:, 2], _SQ3 * P[:, 2]])


def ternary_axes(ax, labels=('P1', 'P2', 'P3'), step=0.2):
    """Draw the triangle, a grid every `step` and the vertex labels."""
    corners = np.array([[0, 0], [1, 0], [0.5, _SQ3]])
    ax.add_patch(Polygon(corners, closed=True, fill=False, edgecolor=AXIS,
                         lw=1.2, zorder=5))
    levels = np.arange(step, 1, step)
    for k in range(3):
        for v in levels:
            a = np.zeros(3); b = np.zeros(3)
            a[k] = b[k] = v
            a[(k + 1) % 3] = 1 - v
            b[(k + 2) % 3] = 1 - v
            xy = to_ternary(np.vstack([a, b]))
            ax.plot(xy[:, 0], xy[:, 1], color=GRID, lw=0.8, zorder=0)
            # tick label at the end where the next component is zero
            ax.text(*xy[1], f'{v:.1f}', fontsize=7, color=INK2,
                    ha=['right', 'left', 'center'][k],
                    va=['bottom', 'top', 'bottom'][k])
    # axis titles: P1 is read on the left edge, P2 on the bottom edge and
    # P3 on the right edge (each value grows towards its own vertex)
    ax.text(0.25 - 0.09, _SQ3 / 2 + 0.03, f'{labels[0]} \u2192', rotation=60,
            ha='center', va='center', fontsize=8.5, color=INK2)
    ax.text(0.5, -0.085, f'{labels[1]} \u2192', ha='center', va='center',
            fontsize=8.5, color=INK2)
    ax.text(0.75 + 0.09, _SQ3 / 2 + 0.03, f'\u2190 {labels[2]}', rotation=-60,
            ha='center', va='center', fontsize=8.5, color=INK2)
    off = [(-0.04, -0.05), (1.04, -0.05), (0.5, _SQ3 + 0.05)]
    for (x, y), lab, ha in zip(off, labels, ('right', 'left', 'center')):
        ax.text(x, y, lab, fontsize=11, fontweight='bold', color=INK,
                ha=ha, va='center')
    ax.set_xlim(-0.14, 1.14)
    ax.set_ylim(-0.12, _SQ3 + 0.1)
    ax.set_aspect('equal')
    ax.axis('off')
    return ax


def plot_ternary(P, labels=('P1', 'P2', 'P3'), kind='density', region=None,
                 show_mean=True, gridsize=45, title=None, ax=None,
                 colorbar=True, vmax=None, normalize=False):
    """
    Ternary diagram of three-source proportions.

    P      : array (N x 3), or (N x 2) when P3 = 1 - P1 - P2.
    kind   : 'density' (hexagonal bins, recommended for thousands of
             solutions) or 'scatter'.
    region : optional array of points (e.g. stats.confidence_region output);
             its convex hull is drawn as the confidence region outline.
    normalize: color = % of the solutions in each cell instead of counts
             (makes sets of different sizes comparable).
    """
    P = _as3(P)
    xy = to_ternary(P)
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5.4))
    else:
        fig = ax.figure
    ternary_axes(ax, labels)
    if kind == 'density':
        extra = {}
        if normalize:
            extra = dict(C=np.full(len(xy), 100.0 / len(xy)),
                         reduce_C_function=np.sum)
        hb = ax.hexbin(xy[:, 0], xy[:, 1], gridsize=gridsize, cmap=SEQ_CMAP,
                       mincnt=1, linewidths=0.2, edgecolors='white',
                       extent=(0, 1, 0, _SQ3), vmin=0, vmax=vmax, zorder=1,
                       **extra)
        ax.hexbin_ = hb
        if colorbar:
            cb = fig.colorbar(hb, ax=ax, shrink=0.6, pad=0.02)
            cb.set_label('% of solutions per cell' if normalize
                         else 'solutions per cell', color=INK2)
            cb.ax.tick_params(colors=INK2)
    else:
        ax.scatter(xy[:, 0], xy[:, 1], s=2, color=SOURCE_COLORS[0],
                   alpha=0.3, linewidths=0, zorder=1)
    if region is not None and len(region) >= 3:
        rxy = to_ternary(region)
        h = ConvexHull(rxy)
        v = np.append(h.vertices, h.vertices[0])
        ax.plot(rxy[v, 0], rxy[v, 1], color=INK, lw=1.5, zorder=6,
                label='95% confidence region')
    if show_mean:
        m = to_ternary(P.mean(axis=0))[0]
        ax.scatter(*m, s=70, marker='o', color=CRITICAL_COLOR,
                   edgecolors='white', linewidths=1.5, zorder=7,
                   label='mean')
        pm = P.mean(axis=0)
        ax.annotate(' / '.join(f'{p:.2f}' for p in pm), m, xytext=(8, -12),
                    textcoords='offset points', fontsize=8, color=INK)
    if region is not None or show_mean:
        ax.legend(frameon=False, fontsize=8, loc='upper left')
    ax.set_title(title or f'{len(P)} solutions', color=INK, fontsize=11)
    return fig


def plot_ternary_grid(P_dict, labels=('P1', 'P2', 'P3'), regions=None,
                      ncols=3, gridsize=35):
    """
    Several ternary diagrams side by side, one per entry of P_dict
    (title -> proportions). Colors show the % of each set's solutions per
    cell, on one shared scale, so sets of different sizes are comparable.
    """
    n = len(P_dict)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 4.2 * nrows),
                             squeeze=False)
    for ax, (name, P) in zip(axes.ravel(), P_dict.items()):
        reg = None if regions is None else regions.get(name)
        plot_ternary(P, labels, region=reg, gridsize=gridsize,
                     title=f'{name}  ({len(P)} solutions)', ax=ax,
                     colorbar=False, normalize=True)
        if ax is not axes.ravel()[0] and ax.get_legend():
            ax.get_legend().remove()
    used = axes.ravel()[:n]
    vmax = max(np.nanmax(a.hexbin_.get_array()) for a in used)
    for a in used:
        a.hexbin_.set_clim(0, vmax)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    fig.tight_layout(rect=(0, 0, 0.93, 1))
    cax = fig.add_axes([0.94, 0.25, 0.012, 0.5])
    cb = fig.colorbar(used[0].hexbin_, cax=cax)
    cb.set_label('% of solutions per cell', color=INK2)
    cb.ax.tick_params(colors=INK2)
    return fig


def plot_props_histograms(Ps, feas, labels=('P1', 'P2', 'P3'), bins=60,
                          clip=(1, 99)):
    """
    Distribution of each proportion for all solutions (gray) and for the
    feasible ones only (color). Shows how much of the distribution the
    feasibility criterion removes and how it shifts the mean.

    Returns the Figure; a summary table is attached as ``fig.summary``.
    """
    Ps = np.asarray(Ps)
    feas = np.asarray(feas, dtype=bool)
    k = Ps.shape[1]
    fig, axes = plt.subplots(1, k, figsize=(4.2 * k, 3.4), squeeze=False)
    rows = []
    for j, ax in enumerate(axes[0]):
        p = Ps[:, j]
        lo, hi = np.percentile(p, clip)
        lo, hi = min(lo, -0.05), max(hi, 1.05)
        edges = np.linspace(lo, hi, bins)
        ax.axvspan(0, 1, color=NEUTRAL, zorder=0)
        ax.hist(np.clip(p, lo, hi), bins=edges, color=AXIS)
        ax.hist(p[feas], bins=edges, color=SOURCE_COLORS[j % 8])
        ax.axvline(p.mean(), color=INK2, ls='--', lw=1.2)
        ax.axvline(p[feas].mean(), color=INK, lw=1.5)
        below, above = 100 * np.mean(p < 0), 100 * np.mean(p > 1)
        ax.set_title(f'{labels[j]}:  mean {p.mean():.2f} (all) \u2192 '
                     f'{p[feas].mean():.2f} (feasible)\n'
                     f'{below:.0f}% below 0,  {above:.0f}% above 1',
                     fontsize=10)
        ax.set_xlabel('proportion (tails piled at the edges)')
        _style(ax)
        rows.append({'source': labels[j], 'mean_all': p.mean(),
                     'mean_feasible': p[feas].mean(),
                     'median_all': np.median(p),
                     'median_feasible': np.median(p[feas]),
                     'pct_below_0': below, 'pct_above_1': above})
    axes[0][0].set_ylabel('solutions')
    handles = [Patch(color=AXIS, label='all solutions'),
               Patch(color=INK2, alpha=0.6, label='feasible (source color)'),
               Line2D([], [], color=INK2, ls='--', label='mean of all'),
               Line2D([], [], color=INK, label='mean of feasible'),
               Patch(color=NEUTRAL, label='0 to 1')]
    fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.summary = pd.DataFrame(rows).set_index('source')
    return fig


def props_by_target(bd, feasible_only=True):
    """Long DataFrame (target, source, P) with the solutions of each target."""
    combs, Ps, feas = _check_props(bd)
    t = combs[:, _groups(bd).index('Y')]
    if feasible_only:
        t, Ps = t[feas], Ps[feas]
    frames = [pd.DataFrame({'target': t + 1, 'source': s, 'P': Ps[:, j]})
              for j, s in enumerate(bd.sources)]
    return pd.concat(frames, ignore_index=True)


def plot_props_by_target(bd, feasible_only=True):
    """
    Top: share of feasible solutions per target sample.
    Below: one panel per source with the distribution of its proportion
    for each target (boxes = interquartile range, whiskers = 5-95%).
    """
    combs, Ps, feas = _check_props(bd)
    colors = source_colors(bd)
    t = combs[:, _groups(bd).index('Y')]
    targets = np.arange(len(bd.df_dict['Y']))
    rate = np.array([feas[t == i].mean() for i in targets])
    if feasible_only:
        t, Ps = t[feas], Ps[feas]

    ns = len(bd.sources)
    fig, axes = plt.subplots(ns + 1, 1, figsize=(11, 1.6 + 2.2 * ns),
                             sharex=True,
                             gridspec_kw=dict(height_ratios=[0.7] + [1] * ns))
    axes[0].bar(targets + 1, 100 * rate, color=AXIS, width=0.7)
    axes[0].set_ylabel('% feasible')
    axes[0].set_title('Proportions by target sample', color=INK)
    _style(axes[0])
    for j, s in enumerate(bd.sources):
        ax = axes[j + 1]
        data = [Ps[t == i, j] for i in targets]
        pos = [i + 1 for i, d in zip(targets, data) if len(d) > 0]
        data = [d for d in data if len(d) > 0]
        bp = ax.boxplot(data, positions=pos, widths=0.6, showfliers=False,
                        whis=(5, 95), patch_artist=True,
                        medianprops=dict(color=INK, lw=1.5),
                        whiskerprops=dict(color=INK2),
                        capprops=dict(color=INK2))
        for b in bp['boxes']:
            b.set(facecolor=colors[s], edgecolor='white', alpha=0.85)
        ax.axhline(Ps[:, j].mean(), color=INK2, ls='--', lw=1)
        ax.set_ylabel(f'P ({s})')
        ax.set_ylim(-0.02, 1.02)
        _style(ax)
    axes[-1].set_xlabel('target sample')
    axes[-1].set_xticks(targets + 1)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Corner plot
# ---------------------------------------------------------------------------
def props_frame(bd, feasible_only=True, extras=()):
    """
    DataFrame with one row per solution and one column per source
    proportion (P_C, P_E, ...), ready for plot_corner.

    extras: any of
        'ssr'    - sum of squared relative residuals of the solution
                   (the quantity minimized by the 'ols' solver);
        'cond'   - condition number of the system X/y of the combination;
        'target' - index (1-based) of the target sample used.
    """
    combs, Ps, feas = _check_props(bd)
    df = pd.DataFrame(Ps, columns=[f'P_{s}' for s in bd.sources])
    if 'ssr' in extras:
        R = relative_residuals(bd)
        df['SSR'] = (R.values ** 2).sum(axis=1)
    if 'cond' in extras:
        df['cond'] = condition_numbers(bd, combs)
    if 'target' in extras:
        df['target'] = combs[:, _groups(bd).index('Y')] + 1
    if feasible_only:
        df = df[feas].reset_index(drop=True)
    return df


def dirichlet_correlation(means, labels=None):
    """
    Correlation between proportions expected from the sum-to-one
    constraint alone, for proportions with the given means.

    For a Dirichlet distribution the correlation between parts i and j
    depends only on their means:
        r_ij = -sqrt(m_i m_j / ((1 - m_i)(1 - m_j)))
    It is a reference value: an observed correlation much stronger (more
    negative) than this one means the data cannot tell those sources
    apart; a weaker one means they are better separated than closure
    alone would suggest.
    """
    m = np.asarray(means, dtype=float)
    m = m / m.sum()
    R = -np.sqrt(np.outer(m, m) / np.outer(1 - m, 1 - m))
    np.fill_diagonal(R, 1.0)
    labels = labels if labels is not None else [f'P{i + 1}' for i in range(len(m))]
    return pd.DataFrame(R, index=labels, columns=labels)


def _mass_levels(H, masses):
    """Density thresholds of the regions that hold the given mass shares."""
    h = np.sort(H.ravel())[::-1]
    c = np.cumsum(h)
    c /= c[-1]
    levels = [h[min(np.searchsorted(c, m), len(h) - 1)] for m in masses]
    return sorted(set(levels))


def plot_corner(data, labels=None, kind='hexbin', bins=40, gridsize=30,
                quantiles=(0.05, 0.5, 0.95), levels=(0.5, 0.9),
                ranges=None, log=(), truths=None, reference=None,
                show_corr=True, colors=None, max_points=5000, size=2.0):
    """
    Corner plot (scatterplot matrix in a triangle): the distribution of
    each variable on the diagonal and every pair of variables below it.

    data : array (N x k), DataFrame (its columns are the variables) or a
           dict {name: array or DataFrame} to compare several sets of
           solutions on the same axes. The first set is drawn filled, the
           others as outlines.
    labels : variable names (default: DataFrame columns or 'x1', 'x2'...).
    kind : how the first set is drawn in the pair panels: 'hexbin'
           (density, default), 'contour' (lines holding `levels` of the
           mass) or 'scatter' (at most `max_points` random points).
    quantiles : marked with dashed lines on the diagonal; with three
           values the middle one and the interval go in the panel title.
    levels : mass shares enclosed by the contour lines (0.5 = the densest
           half of the solutions).
    ranges : list of (min, max) per variable, or None for each one
           (default: 0.5-99.5 percentiles of all sets, so long tails do
           not squash the panels).
    log : names (or indices) of variables shown as log10.
    truths : known values (e.g. the proportions of a virtual mixture),
           drawn as lines and a cross; None entries are skipped.
    reference : DataFrame of reference correlations (e.g. from
           dirichlet_correlation); when given, each pair panel shows the
           observed r next to the reference value.
    show_corr : write Pearson's r of the first set in each pair panel.

    Returns the Figure with ``fig.summary`` (median, interval and mean of
    each variable per set) and ``fig.corr`` (correlations of the first
    set).
    """
    # --- normalize input to {name: DataFrame} ---------------------------
    if not isinstance(data, dict):
        data = {'data': data}
    sets = {}
    for name, d in data.items():
        if isinstance(d, pd.DataFrame):
            df = d.copy()
        else:
            arr = np.asarray(d, dtype=float)
            if arr.ndim == 1:
                arr = arr[:, None]
            cols = labels if labels is not None else \
                [f'x{i + 1}' for i in range(arr.shape[1])]
            df = pd.DataFrame(arr, columns=list(cols))
        sets[name] = df
    first = next(iter(sets.values()))
    labels = list(labels) if labels is not None else list(first.columns)
    k = len(labels)
    for name, df in sets.items():
        if isinstance(data[name], pd.DataFrame):
            df = df[labels] if set(labels) <= set(df.columns) else df
        df = df.iloc[:, :k].astype(float)
        df.columns = labels
        sets[name] = df

    log_idx = {labels.index(v) if isinstance(v, str) else int(v) for v in log}
    shown = list(labels)
    for i in log_idx:
        shown[i] = f'log10({labels[i]})'
        for df in sets.values():
            col = df.iloc[:, i].where(df.iloc[:, i] > 0)
            df.iloc[:, i] = np.log10(col)
    set_colors = colors or [SOURCE_COLORS[i % 8] for i in range(len(sets))]
    first = next(iter(sets.values()))

    if ranges is None:
        ranges = [None] * k
    rng_ = []
    for i in range(k):
        if ranges[i] is not None:
            rng_.append(tuple(ranges[i]))
            continue
        allv = np.concatenate([df.iloc[:, i].dropna().values
                               for df in sets.values()])
        lo, hi = np.percentile(allv, [0.5, 99.5])
        pad = 0.03 * (hi - lo if hi > lo else 1)
        rng_.append((lo - pad, hi + pad))

    tv = None
    if truths is not None:
        tv = [None if t is None else
              (np.log10(t) if i in log_idx else t)
              for i, t in enumerate(truths)]

    # --- figure ----------------------------------------------------------
    size_in = max(2.0, min(2.6, 9.0 / k))
    fig, axes = plt.subplots(k, k, figsize=(size_in * k, size_in * k),
                             squeeze=False)
    fig.subplots_adjust(hspace=0.06, wspace=0.06)
    corr = first.corr()
    rows = []

    for i in range(k):
        for j in range(k):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
            for side in ('left', 'bottom'):
                ax.spines[side].set_color(AXIS)
            ax.tick_params(colors=INK2, labelsize=8)

            if i == j:  # ---------------- diagonal: 1D distributions
                edges = np.linspace(*rng_[i], bins + 1)
                for s, (name, df) in enumerate(sets.items()):
                    v = df.iloc[:, i].dropna().values
                    v = v[(v >= rng_[i][0]) & (v <= rng_[i][1])]
                    if s == 0:
                        ax.hist(v, bins=edges, density=True,
                                color=set_colors[0], alpha=0.85,
                                edgecolor='white', linewidth=0.3)
                    else:
                        ax.hist(v, bins=edges, density=True,
                                histtype='step', color=set_colors[s], lw=1.8)
                q = np.nanquantile(first.iloc[:, i], quantiles)
                for qq in q:
                    ax.axvline(qq, color=INK, ls='--', lw=0.9)
                if len(q) == 3:
                    ax.set_title(f'{shown[i]}\n{q[1]:.2f}  '
                                 f'[{q[0]:.2f}, {q[2]:.2f}]',
                                 fontsize=8.5, color=INK, linespacing=1.3)
                if tv is not None and tv[i] is not None:
                    ax.axvline(tv[i], color=CRITICAL_COLOR, lw=1.6)
                ax.set_yticks([])
                ax.spines['left'].set_visible(False)
                ax.set_xlim(rng_[i])
                for name, df in sets.items():
                    v = df.iloc[:, i].dropna()
                    qs = np.quantile(v, quantiles)
                    row = {'set': name, 'variable': shown[i],
                           'mean': v.mean()}
                    for p, qq in zip(quantiles, qs):
                        row[f'q{int(round(100 * p)):02d}'] = qq
                    rows.append(row)
            else:  # --------------------- below: pairs
                for s, (name, df) in enumerate(sets.items()):
                    d = df.iloc[:, [j, i]].dropna().values
                    inside = ((d[:, 0] >= rng_[j][0]) & (d[:, 0] <= rng_[j][1]) &
                              (d[:, 1] >= rng_[i][0]) & (d[:, 1] <= rng_[i][1]))
                    d = d[inside]
                    if len(d) < 3:
                        continue
                    if s == 0 and kind == 'hexbin':
                        ax.hexbin(d[:, 0], d[:, 1], gridsize=gridsize,
                                  cmap=SEQ_CMAP, mincnt=1, linewidths=0.1,
                                  edgecolors='white',
                                  extent=(*rng_[j], *rng_[i]))
                    elif s == 0 and kind == 'scatter':
                        if len(d) > max_points:
                            d = d[np.random.default_rng(0).choice(
                                len(d), max_points, replace=False)]
                        ax.scatter(d[:, 0], d[:, 1], s=size,
                                   color=set_colors[0], alpha=0.35,
                                   linewidths=0)
                    if s > 0 or kind == 'contour':
                        H, xe, ye = np.histogram2d(
                            d[:, 0], d[:, 1], bins=bins,
                            range=[rng_[j], rng_[i]])
                        from scipy.ndimage import gaussian_filter
                        H = gaussian_filter(H, 1.0)
                        lv = _mass_levels(H, levels)
                        if len(lv) and H.max() > 0:
                            xc = 0.5 * (xe[1:] + xe[:-1])
                            yc = 0.5 * (ye[1:] + ye[:-1])
                            ax.contour(xc, yc, H.T, levels=lv,
                                       colors=[set_colors[s]],
                                       linewidths=[1.0, 1.8][:len(lv)])
                if tv is not None and tv[i] is not None and tv[j] is not None:
                    ax.axvline(tv[j], color=CRITICAL_COLOR, lw=1.2)
                    ax.axhline(tv[i], color=CRITICAL_COLOR, lw=1.2)
                    ax.plot(tv[j], tv[i], 's', color=CRITICAL_COLOR, ms=5)
                if show_corr:
                    r = corr.iloc[i, j]
                    txt = f'r = {r:.2f}'
                    if reference is not None:
                        try:
                            ref = reference.loc[labels[i], labels[j]]
                            txt += f'\nref = {ref:.2f}'
                        except KeyError:
                            pass
                    ax.text(0.97, 0.96, txt, transform=ax.transAxes,
                            ha='right', va='top', fontsize=8, color=INK,
                            bbox=dict(boxstyle='round,pad=0.2', fc='white',
                                      ec='none', alpha=0.75))
                ax.set_xlim(rng_[j])
                ax.set_ylim(rng_[i])

            # axis labels only on the outer panels
            if i == k - 1:
                ax.set_xlabel(shown[j], color=INK2)
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(shown[i], color=INK2)
            elif j > 0:
                ax.set_yticklabels([])
            ax.locator_params(nbins=4)

    handles = []
    if len(sets) > 1:
        for s, name in enumerate(sets):
            handles.append(Patch(color=set_colors[s], label=name) if s == 0
                           else Line2D([], [], color=set_colors[s], lw=1.8,
                                       label=name))
    if tv is not None:
        handles.append(Line2D([], [], color=CRITICAL_COLOR, lw=1.6,
                              marker='s', ms=5, label='known value'))
    handles.append(Line2D([], [], color=INK, ls='--', lw=0.9,
                          label='quantiles ' + ', '.join(
                              f'{q:g}' for q in quantiles)))
    if kind == 'contour' or len(sets) > 1:
        handles.append(Line2D([], [], color=INK2, lw=1.0,
                              label='contours: ' + ', '.join(
                                  f'{int(100 * m)}%' for m in levels)
                              + ' of solutions'))
    fig.legend(handles=handles, loc='upper right', frameon=False, fontsize=9,
               bbox_to_anchor=(0.98, 0.98))
    fig.summary = pd.DataFrame(rows).set_index(['set', 'variable'])
    fig.corr = corr
    return fig


# ===========================================================================
# 3. DIAGNOSTICS
# ===========================================================================
def feasibility_by_sample(bd):
    """
    Share of feasible solutions among all combinations that use each sample.
    Returns a dict: group name -> DataFrame(sample, n, feasible, rate).
    """
    combs, _, feas = _check_props(bd)
    out = {}
    for i, g in enumerate(_groups(bd)):
        idx = combs[:, i]
        n = np.bincount(idx, minlength=len(bd.df_dict[g]))
        f = np.bincount(idx, weights=feas, minlength=len(bd.df_dict[g]))
        out[g] = pd.DataFrame({'sample': np.arange(len(n)) + 1, 'n': n,
                               'feasible': f.astype(int), 'rate': f / n})
    return out


def plot_feasibility_by_sample(bd, threshold=0.5):
    """
    One panel per group (sources and targets): feasible share for each
    sample. The dashed line is the overall share; samples below
    `threshold` x overall are marked as suspicious.
    """
    _, _, feas = _check_props(bd)
    overall = feas.mean()
    fb = feasibility_by_sample(bd)
    colors = source_colors(bd)
    groups = list(fb)
    widths = [max(len(fb[g]), 6) for g in groups]
    fig, axes = plt.subplots(1, len(groups), figsize=(14, 3.2),
                             gridspec_kw=dict(width_ratios=widths), sharey=True)
    for ax, g in zip(axes, groups):
        d = fb[g]
        low = d.rate < threshold * overall
        c = np.where(low, CRITICAL_COLOR, colors[g])
        ax.bar(d['sample'], 100 * d.rate, color=c, width=0.75)
        for x, r in zip(d['sample'][low], d.rate[low]):
            ax.text(x, 100 * r + 1, '!', ha='center', fontsize=9,
                    color=CRITICAL_COLOR, fontweight='bold')
        ax.axhline(100 * overall, color=INK, ls='--', lw=1)
        ax.set_title(g if g != 'Y' else 'Y (targets)', color=INK)
        ax.set_xlabel('sample')
        ax.set_xticks(d['sample'][::2 if len(d) > 12 else 1])
        _style(ax)
    axes[0].set_ylabel('% feasible')
    handles = [Line2D([], [], color=INK, ls='--',
                      label=f'overall = {100 * overall:.1f}%'),
               Patch(color=CRITICAL_COLOR,
                     label=f'(!) below {threshold:.0%} of overall')]
    fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def plot_feasibility_matrix(bd, row_key, col_key='Y', ax=None):
    """
    Heatmap of the feasible share for each pair (sample of row_key,
    sample of col_key), averaged over all the other groups. Reveals
    interactions, e.g. a source sample that only fails with some targets.
    """
    combs, _, feas = _check_props(bd)
    g = _groups(bd)
    r, c = combs[:, g.index(row_key)], combs[:, g.index(col_key)]
    nr, nc = len(bd.df_dict[row_key]), len(bd.df_dict[col_key])
    tot = np.zeros((nr, nc))
    ok = np.zeros((nr, nc))
    np.add.at(tot, (r, c), 1)
    np.add.at(ok, (r, c), feas)
    M = ok / tot
    if ax is None:
        fig, ax = plt.subplots(figsize=(0.38 * nc + 2.5, 0.38 * nr + 1.6))
    else:
        fig = ax.figure
    im = ax.imshow(100 * M, cmap=SEQ_CMAP, vmin=0, vmax=100, aspect='auto')
    ax.set_xticks(range(nc))
    ax.set_xticklabels(range(1, nc + 1), fontsize=8)
    ax.set_yticks(range(nr))
    ax.set_yticklabels(range(1, nr + 1), fontsize=8)
    ax.set_xlabel(f'{col_key} sample')
    ax.set_ylabel(f'{row_key} sample')
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=INK2, length=0)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    ax.set_title(f'% feasible: {row_key} samples x {col_key} samples', color=INK)
    cb = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.02)
    cb.set_label('% feasible', color=INK2)
    cb.ax.tick_params(colors=INK2)
    fig.tight_layout()
    fig.matrix = pd.DataFrame(M, index=range(1, nr + 1),
                              columns=range(1, nc + 1))
    return fig


def relative_residuals(bd, Ps=None, combs=None):
    """
    Relative residual (y - X P) / y for each tracer and combination: the
    quantity whose sum of squares the 'ols' solver minimizes.
    Positive = the target has more of the tracer than the fitted mixture.
    Returns a DataFrame (N x tracers).
    """
    c0, P0, _ = _check_props(bd)
    combs = c0 if combs is None else np.asarray(combs)
    Ps = P0 if Ps is None else np.asarray(Ps)
    X, y = _design(bd, combs)
    pred = np.einsum('nts,ns->nt', X, Ps)
    return pd.DataFrame((y - pred) / y, columns=bd.tracers)


def plot_residuals_by_tracer(bd, feasible_only=True):
    """
    Left: relative residuals per tracer (boxes = IQR, whiskers = 5-95%).
    Right: share of the total sum of squared relative residuals carried by
    each tracer (which tracers the model fits worst).
    Summary table attached as ``fig.summary``.
    """
    _, _, feas = _check_props(bd)
    R = relative_residuals(bd)
    if feasible_only:
        R = R[feas]
    share = (R**2).sum() / (R**2).sum().sum() * 100
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8),
                                 gridspec_kw=dict(width_ratios=[1.6, 1]))
    a1.boxplot([100 * R[t] for t in R.columns],
               showfliers=False, whis=(5, 95), widths=0.55, patch_artist=True,
               boxprops=dict(facecolor=SOURCE_COLORS[0], edgecolor='white',
                             alpha=0.85),
               medianprops=dict(color=INK, lw=1.5),
               whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
    a1.set_xticks(range(1, len(R.columns) + 1))
    a1.set_xticklabels(R.columns)
    a1.axhline(0, color=INK, lw=0.8)
    a1.set_ylabel('relative residual (%)')
    a1.set_title('Residuals per tracer  (+ = target above fitted mixture)')
    _style(a1)
    order = share.sort_values()
    a2.barh(order.index, order.values, color=SOURCE_COLORS[0], height=0.6)
    for i, v in enumerate(order.values):
        a2.text(v + 0.5, i, f'{v:.0f}%', va='center', fontsize=9, color=INK)
    a2.set_xlabel('% of total squared residual')
    a2.set_title('Contribution to misfit')
    _style(a2, grid_axis='x')
    fig.tight_layout()
    fig.summary = pd.DataFrame({'median_%': 100 * R.median(),
                                'mean_%': 100 * R.mean(),
                                'share_of_SSR_%': share})
    return fig


def compute_props(bd, solver='ols', combs=None):
    """
    Proportions for a set of combinations with a chosen solver.

    solver: 'ols' (solvers.solve_ols_cm), 'gls' (solvers.solve_gls_4x4),
            'constrained' (solvers.solve_minimize2: bounds 0-1 and sum = 1)
            or any callable f(y, X) -> P.
    combs : array of combinations (default: bd.combs).
    """
    combs = _check_props(bd)[0] if combs is None else np.asarray(combs)
    X, y = _design(bd, combs)
    if callable(solver):
        f = solver
    elif solver == 'ols':
        f = solvers.solve_ols_cm
    elif solver == 'gls':
        f = lambda yy, XX: solvers.solve_gls_4x4(yy, XX, bd.S_inv)
    elif solver == 'constrained':
        f = solvers.solve_minimize2
    else:
        raise ValueError(f"Unknown solver '{solver}'.")
    return np.array([f(y[i], X[i]) for i in range(len(combs))])


def plot_solver_comparison(results, labels=('P1', 'P2', 'P3')):
    """
    Violin plots of each proportion for several solvers.
    results: dict solver name -> proportions array (N x sources).
    Summary attached as ``fig.summary`` (mean, std and % feasible).
    """
    names = list(results)
    k = np.asarray(results[names[0]]).shape[1]
    fig, axes = plt.subplots(1, k, figsize=(4.2 * k, 3.6), sharey=True,
                             squeeze=False)
    for j, ax in enumerate(axes[0]):
        data = [np.asarray(results[n])[:, j] for n in names]
        lo = min(np.percentile(d, 1) for d in data)
        hi = max(np.percentile(d, 99) for d in data)
        data = [np.clip(d, lo, hi) for d in data]
        vp = ax.violinplot(data, showmedians=True, showextrema=False)
        for b in vp['bodies']:
            b.set(facecolor=SOURCE_COLORS[j % 8], edgecolor='white', alpha=0.8)
        vp['cmedians'].set(color=INK, lw=1.5)
        ax.axhspan(0, 1, color=NEUTRAL, zorder=0)
        ax.set_xticks(range(1, len(names) + 1))
        ax.set_xticklabels(names)
        ax.set_title(labels[j])
        _style(ax)
    axes[0][0].set_ylabel('proportion  (shaded = 0 to 1)')
    fig.tight_layout()
    rows = []
    for n in names:
        P = np.asarray(results[n])
        row = {'solver': n,
               'pct_feasible': 100 * np.mean(np.all(P > 0, axis=1) &
                                             np.all(P < 1, axis=1))}
        for j in range(k):
            row[f'mean_{labels[j]}'] = P[:, j].mean()
            row[f'std_{labels[j]}'] = P[:, j].std()
        rows.append(row)
    fig.summary = pd.DataFrame(rows).set_index('solver')
    return fig


# ===========================================================================
# 4. SAMPLING DESIGN
# ===========================================================================
def repeat_subsampling(bd, key, reductions, repetitions=50, p=95,
                       target=None):
    """
    Same procedure as clarkeminella.run_repetitions_and_reduction, but
    returns every repetition (not only the averages), so that the spread
    of the results can be plotted.

    Returns a long DataFrame with columns: key, nSamp, rep, n_feas, area,
    and the mean feasible proportion of each source.
    """
    rows = []
    for n in reductions:
        for r in range(repetitions):
            _, Pfea = stats.randon_props_subsamples(bd, key, n,
                                                    only_feasebles=True,
                                                    target=target)
            row = {'key': key, 'nSamp': n, 'rep': r, 'n_feas': len(Pfea),
                   'area': np.nan}
            if len(Pfea) >= 4:
                Pcr = stats.confidence_region(Pfea[:, 0:2], p=p)
                row['area'] = ConvexHull(Pcr).volume
            means = Pfea.mean(axis=0) if len(Pfea) else [np.nan] * len(bd.sources)
            for s, m in zip(bd.sources, means):
                row[f'P_{s}'] = m
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_subsampling(df):
    """Mean, std and CV(%) of the area and of the proportions per nSamp."""
    pcols = [c for c in df.columns if c.startswith('P_')]
    g = df.groupby('nSamp')
    out = pd.DataFrame({'area_mean': g.area.mean(), 'area_std': g.area.std(ddof=0)})
    out['area_CV%'] = 100 * out.area_std / out.area_mean
    for c in pcols:
        out[f'{c}_mean'] = g[c].mean()
        out[f'{c}_std'] = g[c].std(ddof=0)
    out['n_feas_mean'] = g.n_feas.mean()
    return out


def plot_sampling_curves(dfs, bd=None, colors=None, population=None):
    """
    Effect of the sample size of each reduced group.

    dfs: dict label -> DataFrame returned by repeat_subsampling. When the
         label is a group name and `bd` is given, the group color is used.
    population: dict label -> total number of samples N of that group
         (default: the largest nSamp in its DataFrame).
    (a) mean area of the 95% region with a +-1 std band;
    (b) CV of the area in log-log axes. Dotted lines are the decay expected
        from simple random sampling without replacement, anchored at the
        first point: CV(n) ~ sqrt((N - n) / (N n)). It falls like 1/sqrt(n)
        for n << N and reaches 0 at n = N (all samples kept).
    """
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    gcol = source_colors(bd) if bd is not None else {}
    for i, (label, df) in enumerate(dfs.items()):
        s = summarize_subsampling(df)
        c = (colors or {}).get(label, gcol.get(label, SOURCE_COLORS[i % 8]))
        x = s.index.values
        a1.fill_between(x, s.area_mean - s.area_std, s.area_mean + s.area_std,
                        color=c, alpha=0.18, linewidth=0)
        a1.plot(x, s.area_mean, 'o-', color=c, lw=2, ms=6, label=label)
        ok = s['area_CV%'] > 0
        a2.plot(x[ok], s['area_CV%'][ok], 'o-', color=c, lw=2, ms=6,
                label=label)
        N = (population or {}).get(label, x.max())
        if ok.sum() > 1:
            x0, y0 = x[ok][0], s['area_CV%'][ok].iloc[0]
            xr = np.linspace(x0, x[ok][-1], 50)
            fpc = lambda n: np.sqrt((N - n) / (N * n))
            a2.plot(xr, y0 * fpc(xr) / fpc(x0), color=c, ls=':', lw=1.5,
                    label=f'{label}: expected (N = {N})')
    a1.set_xlabel('number of samples kept')
    a1.set_ylabel('area of 95% region (mean +- std)')
    a1.set_title('(a) Size of the confidence region')
    a1.legend(frameon=False, title='reduced group', fontsize=9)
    _style(a1)
    a2.set_xscale('log')
    a2.set_yscale('log')
    a2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:g}'))
    a2.yaxis.set_minor_formatter(plt.FuncFormatter(
        lambda v, _: f'{v:g}' if str(v)[0] in '25' else ''))
    a2.set_xlabel('number of samples kept (log)')
    a2.set_ylabel('CV of the area, % (log)')
    a2.set_title('(b) Variability between repetitions')
    a2.legend(frameon=False, fontsize=9)
    _style(a2, grid_axis='both')
    for ax in (a1, a2):
        ax.set_xticks(sorted(set(np.concatenate(
            [summarize_subsampling(d).index.values for d in dfs.values()]))))
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.xaxis.set_minor_locator(plt.NullLocator())
    fig.tight_layout()
    return fig


def plot_subsampling_props(df, bd, title=None):
    """
    Mean feasible proportion of each source (+-1 std between repetitions)
    as a function of the number of samples kept in the reduced group.
    """
    s = summarize_subsampling(df)
    colors = source_colors(bd)
    x = s.index.values
    fig, ax = plt.subplots(figsize=(7, 4))
    for src in bd.sources:
        m, sd = s[f'P_{src}_mean'], s[f'P_{src}_std']
        ax.fill_between(x, m - sd, m + sd, color=colors[src], alpha=0.18,
                        linewidth=0)
        ax.plot(x, m, 'o-', color=colors[src], lw=2, ms=6, label=src)
        ax.annotate(src, (x[-1], m.iloc[-1]), xytext=(8, 0),
                    textcoords='offset points', va='center', color=INK,
                    fontsize=10, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xlabel(f"number of samples kept in {df['key'].iloc[0]}")
    ax.set_ylabel('mean feasible proportion (+- std)')
    ax.set_title(title or f"Proportions when reducing {df['key'].iloc[0]}")
    ax.legend(frameon=False, title='source', fontsize=9, loc='center right',
              bbox_to_anchor=(1.18, 0.5))
    _style(ax)
    fig.tight_layout()
    return fig
