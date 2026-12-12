#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on jul 2024

@author: tiagoburiol
@coworker: buligonl; josue@sehnem.com
"""

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import os

from pysasf import stats

        
def _source_label(file):
    '''
    Source key from an output file name of run_repetitions_and_reduction,
    e.g. 'C9E9L20Y24_Y-2-4-8.csv' -> 'Y', 'target0_CB-2-5.csv' -> 'CB'.
    '''
    name = os.path.splitext(os.path.basename(file))[0]
    return name.split('-')[0].split('_')[-1]

def plot_cm_outputs(list_of_files, x_key, y_key,
                    savefig = False, path='../output', fname = None,
                    labels = None, xlabel = 'Sample size'):
    if fname==None:
        filename = 'plot_'+str(x_key)+'_'+str(y_key)
    else:
        filename = fname
    if labels is None:
        labels = [_source_label(file) for file in list_of_files]

    plt.figure(figsize=(8, 4))
    for file, label in zip(list_of_files, labels):
        df = pd.read_csv(file)
        plt.plot(df.get(x_key), df.get(y_key), "o-", label=label)
    plt.title('CV% plots: sediments')
    plt.xlabel(xlabel)
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.ylabel('CV%, 50 runs: 95% Confidence Region of P1,P2')
    plt.grid(True)
    plt.legend(title='Reduced source')

    if savefig:
        filepath = os.path.join(path, filename+'.png')
        plt.savefig(filepath)
        plt.close()
        print('Plot figure saved in:', filepath)
    return None
    
'''
Plot and save a convex hull figure from a list of points. 
If points is list or array mxn, m is de number of points and
n is de dimention of each point. Then, x_col and y_cols are 
the columns index corresponding of the x and y coordinates of 
points to be plotted.
'''
def draw_hull(P, x_col=0, y_col=1, savefig = False, 
              title='Convexhull', path=None, filename='convex_hull',fileformat='png'):
    if savefig and path==None:
        print('Please, set a path to save the convex hull figure.')
        savefig = False
    
    from scipy.spatial import ConvexHull
    plt.figure(figsize=(4, 4))  

    points = np.vstack((P[:,x_col],P[:,y_col])).T
    hull = ConvexHull(points)

    def _plot():
        for simplex in hull.simplices:
            plt.plot(points[simplex, 0], points[simplex, 1], 'k-',lw=1)
        #_ = convex_hull_plot_2d(hull)
        Pm = np.mean(points, axis=0)
        plt.plot(Pm[0],Pm[1], "ro")
        plt.scatter(points[:,0],points[:,1],  marker=".", color='blue',s=0.5)
        plt.plot(points[hull.vertices,0], points[hull.vertices,1], 'k-')
        plt.plot(points[hull.vertices[0],0], points[hull.vertices[0],1], 'k')
        plt.title(title)
        plt.xlabel('P'+str(x_col+1))
        plt.ylabel('P'+str(y_col+1))
        plt.xlim((-0.1,1.0))
        plt.ylim((-0.1,1.0))
    if savefig:
        _plot()
        filepath = os.path.join(path, filename+'.'+fileformat)
        plt.savefig(filepath)
        print('Plot figure saved in:', filepath)
        plt.close()
    else:
        _plot()
        plt.show()
        
    return None #plt.gca()

def props_histo(props):
    n = props.shape[0]
    dim = props.shape[1]
    plt.figure(figsize=(5*dim,3))

    for j in range(dim):
        plt.subplot(1,dim,j+1)
        n, bins, patches = plt.hist(props[:,j], bins=50)
        plt.title('P'+str(j+1))
    plt.show()


def data_histo(bd):
    for s in bd.sources:
        df = bd.df_dict[s]
        df.hist()


# RANGE (BRACKET) TEST ##########################################################
# A mixture with P >= 0 and sum(P) = 1 is a weighted average of the source
# values, so a target value outside the range of the sources cannot be
# reproduced by any combination of source samples.

_SOURCE_COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']
_INK, _INK_2, _GRID, _BAND = '#222222', '#6b6b6b', '#e6e6e6', '#f0f0f0'


def _show_or_save(fig, savefig, path, filename, fileformat):
    if savefig:
        filepath = os.path.join(path, filename+'.'+fileformat)
        fig.savefig(filepath, dpi=150)
        print('Plot figure saved in:', filepath)
        plt.close(fig)
    else:
        plt.show()


def _crit_label(criterion, k):
    return f'mean ± {k:g} sd' if criterion == 'mean_sd' else criterion


def plot_tracer_ranges(bd, key='Y', criterion='minmax', k=1.0, ncols=4, log_tracers=(),
                       savefig=False, path='../output', filename='tracer_ranges',
                       fileformat='png'):
    '''
    One panel per tracer. Each source is a row with its samples (dots), its
    min-max range (bar) and its mean (tick). The last row shows the samples
    of 'key', filled if inside the envelope and crossed if outside. The grey
    band is the envelope for 'criterion' and the dashed lines are the source
    means. k: number of standard deviations for criterion='mean_sd'.
    log_tracers: tracers drawn on a log axis.
    '''
    tracers = bd.tracers
    nrows = int(np.ceil(len(tracers) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6*ncols, 2.6*nrows))
    axes = np.atleast_1d(axes).ravel()
    env = stats.tracer_envelope(bd, criterion, k)
    env_means = stats.tracer_envelope(bd, 'means')
    ok = stats.inside_envelope(bd, criterion, key, k)
    rows = bd.sources + [key]
    rng = np.random.default_rng(0)  # vertical jitter only, deterministic

    for ax, t in zip(axes, tracers):
        ax.axvspan(env.loc['low', t], env.loc['high', t], color=_BAND, zorder=0)
        for x in env_means[t]:
            ax.axvline(x, color=_INK_2, lw=0.8, ls='--', zorder=1)
        for i, s in enumerate(bd.sources):
            v = bd.df_dict[s][t].values
            y = len(rows) - 1 - i
            c = _SOURCE_COLORS[i % len(_SOURCE_COLORS)]
            ax.plot([v.min(), v.max()], [y, y], color=c, lw=4, alpha=0.35,
                    solid_capstyle='round', zorder=2)
            ax.scatter(v, y + rng.uniform(-0.15, 0.15, len(v)), s=14, color=c,
                       edgecolor='white', linewidth=0.5, zorder=3)
            ax.plot([v.mean()]*2, [y-0.3, y+0.3], color=c, lw=2, zorder=4)
        v, m = bd.df_dict[key][t].values, ok[t].values
        jy = rng.uniform(-0.15, 0.15, len(v))
        ax.scatter(v[m], jy[m], s=18, color=_INK, zorder=3)
        ax.scatter(v[~m], jy[~m], s=30, color=_INK, marker='x', linewidth=1.2, zorder=3)
        ax.set_title(f'{t}   {m.sum()}/{len(m)} inside', fontsize=10, color=_INK, loc='left')
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(rows[::-1], fontsize=9)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        if t in log_tracers:
            ax.set_xscale('log')
        ax.grid(axis='x', color=_GRID, lw=0.6)
        ax.tick_params(colors=_INK_2, labelsize=8)
        for sp in ['top', 'right', 'left']:
            ax.spines[sp].set_visible(False)
        ax.spines['bottom'].set_color(_GRID)
    for ax in axes[len(tracers):]:
        ax.axis('off')

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Patch(color=_BAND, label=f'envelope ({_crit_label(criterion, k)})'),
               Line2D([], [], color=_INK_2, ls='--', lw=0.8, label='source means'),
               Line2D([], [], color=_INK, marker='o', ls='', label=f'{key} inside'),
               Line2D([], [], color=_INK, marker='x', ls='', label=f'{key} outside')]
    fig.legend(handles=handles, loc='lower right', frameon=False, fontsize=9,
               bbox_to_anchor=(0.98, 0.04) if len(axes) > len(tracers) else None)
    fig.tight_layout()
    _show_or_save(fig, savefig, path, filename, fileformat)
    return None


def plot_bracket_heatmap(bd, key='Y', criterion='minmax', k=1.0,
                         savefig=False, path='../output', filename='bracket_heatmap',
                         fileformat='png'):
    '''
    Range test read by sample: one row per sample of 'key', one column per
    tracer. Blue cells are inside the envelope, crosses are outside.
    k: number of standard deviations for criterion='mean_sd'.
    '''
    from matplotlib.colors import ListedColormap
    ok = stats.inside_envelope(bd, criterion, key, k)
    fig, ax = plt.subplots(figsize=(0.6*len(bd.tracers) + 2, 0.22*len(ok) + 1))
    ax.imshow(ok.values, cmap=ListedColormap(['#ffffff', '#9dc8f7']),
              vmin=0, vmax=1, aspect='auto')
    for i, j in zip(*np.where(~ok.values)):
        ax.text(j, i, '×', ha='center', va='center', fontsize=10, color=_INK)
    ax.set_xticks(range(len(bd.tracers)))
    ax.set_xticklabels(bd.tracers)
    ax.set_yticks(range(len(ok)))
    ax.set_yticklabels([f'{key}{i}  ({ok.iloc[i].sum()}/{ok.shape[1]})'
                        for i in range(len(ok))], fontsize=8)
    ax.set_xticks(np.arange(-.5, len(bd.tracers)), minor=True)
    ax.set_yticks(np.arange(-.5, len(ok)), minor=True)
    ax.grid(which='minor', color='#d0d0d0', lw=0.5)
    ax.tick_params(which='minor', length=0)
    ax.set_title(f'Range test ({_crit_label(criterion, k)}): blue = inside, × = outside',
                 fontsize=10, loc='left')
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout()
    _show_or_save(fig, savefig, path, filename, fileformat)
    return None


def _pct_heatmap(df, key, title, cbar_label, savefig, path, filename, fileformat):
    '''Heatmap of a samples x tracers table of percentages (0-100).'''
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('pct', ['#ffffff', '#257de0'])
    tracers = list(df.columns)
    fig, ax = plt.subplots(figsize=(0.75*len(tracers) + 2.4, 0.24*len(df) + 1.2))
    im = ax.imshow(df.values, cmap=cmap, vmin=0, vmax=100, aspect='auto')
    for i, j in np.ndindex(df.shape):
        v = df.values[i, j]
        if v == 0:
            ax.text(j, i, '×', ha='center', va='center', fontsize=10, color=_INK)
        else:
            ax.text(j, i, '<1' if v < 1 else f'{v:.0f}', ha='center', va='center',
                    fontsize=7, color='white' if v > 60 else _INK)
    ax.set_xticks(range(len(tracers)))
    ax.set_xticklabels([f'{t}\n{df[t].mean():.0f}%' for t in tracers], fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels([f'{key}{i}' for i in df.index], fontsize=8)
    ax.set_xticks(np.arange(-.5, len(tracers)), minor=True)
    ax.set_yticks(np.arange(-.5, len(df)), minor=True)
    ax.grid(which='minor', color='#d0d0d0', lw=0.5)
    ax.tick_params(which='both', length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.set_label(cbar_label, fontsize=8)
    cb.outline.set_visible(False)
    ax.set_title(title, fontsize=10, loc='left', pad=28)
    fig.tight_layout()
    _show_or_save(fig, savefig, path, filename, fileformat)


def plot_bracket_index(bd, key='Y', savefig=False, path='../output',
                       filename='bracket_index', fileformat='png'):
    '''
    Probabilistic range test (stats.bracket_index): one row per sample of
    'key', one column per tracer. Each cell is the percentage of source
    combinations whose range contains the target value; darker is higher.
    Cells at 0 % (outside the min-max envelope) are marked with a cross.
    Column labels show the mean index of each tracer.
    '''
    _pct_heatmap(stats.bracket_index(bd, key), key,
                 'Bracket index (column label: mean per tracer)',
                 '% of source combinations containing the target',
                 savefig, path, filename, fileformat)
    return None


def plot_ci_heatmap(bd, key='Y', ci=None, savefig=False, path='../output',
                    filename='ci_heatmap', fileformat='png', **kwargs):
    '''
    Consistency index (stats.consistency_index) per sample of 'key' (rows)
    and tracer (columns). ci: a table already computed; otherwise it is
    computed with **kwargs (method, n_iter, variability, seed).
    '''
    ci = stats.consistency_index(bd, key, **kwargs) if ci is None else ci
    _pct_heatmap(ci, key, 'Consistency index, CI (column label: mean per tracer)',
                 'CI (%)', savefig, path, filename, fileformat)
    return None


_SQ3 = np.sqrt(3) / 2


def _ternary_xy(P):
    '''Proportions (n x 3) to 2-D points; vertices: source 1 (0, 0),
    source 2 (1, 0), source 3 (0.5, sqrt(3)/2).'''
    P = np.atleast_2d(P)
    return P[:, 1] + P[:, 2] / 2, P[:, 2] * _SQ3


def plot_ternary_ci(bd, target=0, key='Y', tracers=None, ncols=4, max_points=1500,
                    savefig=False, path='../output', filename='ternary_ci',
                    fileformat='png', **kwargs):
    '''
    Ternary diagram per tracer (three sources only) with the solution cloud
    of stats.individual_tracer_analysis for one sample of 'key'. Blue points
    are solutions inside the triangle (all P between 0 and 1), grey points
    are outside. The dark line is where the tracer equation holds with the
    source means; the cross is the centroid used by the CI. The title gives
    the tracer's CI, the same value as stats.consistency_index gives for
    this sample with the same arguments. **kwargs go to
    individual_tracer_analysis (method, n_iter, variability, seed).
    '''
    if len(bd.sources) != 3:
        raise ValueError('the ternary diagram needs exactly three sources')
    # same seed as stats.consistency_index uses for this sample
    kwargs['seed'] = kwargs.get('seed', 0) + target
    sol = stats.individual_tracer_analysis(bd, target, key, **kwargs)
    tracers = bd.tracers if tracers is None else list(tracers)
    mean, _, _ = stats._source_stats(bd)
    y = bd.df_dict[key][bd.tracers].astype(float).values[target]
    nrows = int(np.ceil(len(tracers) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3*ncols, 3.2*nrows))
    axes = np.atleast_1d(axes).ravel()
    rng = np.random.default_rng(0)
    tri = np.array([[0, 0], [1, 0], [0.5, _SQ3], [0, 0]])
    for ax, tr in zip(axes, tracers):
        W = sol[tr]
        W = W[~np.isnan(W).any(axis=1)]
        ci = stats.ci_from_solutions(sol[tr])
        if len(W) > max_points:
            W = W[rng.choice(len(W), max_points, replace=False)]
        inside = np.all((W >= 0) & (W <= 1), axis=1)
        x, yy = _ternary_xy(W)
        ax.scatter(x[~inside], yy[~inside], s=3, color='#c8c8c8', lw=0, zorder=1)
        ax.scatter(x[inside], yy[inside], s=3, color='#257de0', alpha=0.5, lw=0, zorder=2)
        ax.plot(tri[:, 0], tri[:, 1], color=_INK, lw=1, zorder=3)
        # tracer line with the source means: sum_j P_j m_j = y, sum_j P_j = 1
        j = bd.tracers.index(tr)
        m = mean[:, j]
        p1 = np.linspace(-0.5, 1.5, 400)
        if abs(m[2] - m[1]) > 1e-12:
            p3 = (y[j] - m[1] - p1 * (m[0] - m[1])) / (m[2] - m[1])
            L = np.column_stack([p1, 1 - p1 - p3, p3])
            lx, ly = _ternary_xy(L)
            ax.plot(lx, ly, color=_INK, lw=1.2, zorder=4)
        win = W[np.all((W > -0.1) & (W < 1.1), axis=1)]
        if len(win):
            cx, cy = _ternary_xy(win.mean(axis=0))
            ax.scatter(cx, cy, marker='x', s=50, color='#f47230', lw=2, zorder=5)
        for (vx, vy), s, ha, va in zip(tri[:3], bd.sources, ['right', 'left', 'center'],
                                       ['top', 'top', 'bottom']):
            ax.text(vx, vy + (0.03 if va == 'bottom' else -0.03), s, ha=ha, va=va,
                    fontsize=9, color=_INK)
        ax.set_xlim(-0.35, 1.35)
        ax.set_ylim(-0.3, _SQ3 + 0.3)
        in_view = (x > -0.35) & (x < 1.35) & (yy > -0.3) & (yy < _SQ3 + 0.3)
        if in_view.mean() < 0.02:
            ax.text(0.5, _SQ3 / 3, 'solutions far\noutside the triangle', ha='center',
                    va='center', fontsize=8, color=_INK_2)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(f'{tr}   CI = {ci:.0f}%', fontsize=10, color=_INK, loc='left')
    for ax in axes[len(tracers):]:
        ax.axis('off')
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color='#257de0', marker='o', ls='', ms=4, label='solution inside'),
               Line2D([], [], color='#c8c8c8', marker='o', ls='', ms=4, label='solution outside'),
               Line2D([], [], color=_INK, lw=1.2, label='tracer equation (means)'),
               Line2D([], [], color='#f47230', marker='x', ls='', ms=7, mew=2, label='centroid')]
    fig.suptitle(f'Individual tracer analysis, {key}{target}', fontsize=11, x=0.01, ha='left')
    if len(axes) > len(tracers):
        fig.tight_layout()
        fig.legend(handles=handles, loc='lower right', frameon=False, fontsize=9,
                   bbox_to_anchor=(0.98, 0.08))
    else:
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.legend(handles=handles, loc='lower center', frameon=False, fontsize=9,
                   ncol=4, bbox_to_anchor=(0.5, 0))
    _show_or_save(fig, savefig, path, filename, fileformat)
    return None
