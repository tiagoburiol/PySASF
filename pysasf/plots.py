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


def plot_tracer_ranges(bd, key='Y', criterion='minmax', ncols=4, log_tracers=(),
                       savefig=False, path='../output', filename='tracer_ranges',
                       fileformat='png'):
    '''
    One panel per tracer. Each source is a row with its samples (dots), its
    min-max range (bar) and its mean (tick). The last row shows the samples
    of 'key', filled if inside the envelope and crossed if outside. The grey
    band is the envelope for 'criterion' and the dashed lines are the source
    means. log_tracers: tracers drawn on a log axis.
    '''
    tracers = bd.tracers
    nrows = int(np.ceil(len(tracers) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6*ncols, 2.6*nrows))
    axes = np.atleast_1d(axes).ravel()
    env = stats.tracer_envelope(bd, criterion)
    env_means = stats.tracer_envelope(bd, 'means')
    ok = stats.inside_envelope(bd, criterion, key)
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
    handles = [Patch(color=_BAND, label=f'envelope ({criterion})'),
               Line2D([], [], color=_INK_2, ls='--', lw=0.8, label='source means'),
               Line2D([], [], color=_INK, marker='o', ls='', label=f'{key} inside'),
               Line2D([], [], color=_INK, marker='x', ls='', label=f'{key} outside')]
    fig.legend(handles=handles, loc='lower right', frameon=False, fontsize=9,
               bbox_to_anchor=(0.98, 0.04) if len(axes) > len(tracers) else None)
    fig.tight_layout()
    _show_or_save(fig, savefig, path, filename, fileformat)
    return None


def plot_bracket_heatmap(bd, key='Y', criterion='minmax',
                         savefig=False, path='../output', filename='bracket_heatmap',
                         fileformat='png'):
    '''
    Range test read by sample: one row per sample of 'key', one column per
    tracer. Blue cells are inside the envelope, crosses are outside.
    '''
    from matplotlib.colors import ListedColormap
    ok = stats.inside_envelope(bd, criterion, key)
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
    ax.set_title(f'Range test ({criterion}): blue = inside, × = outside',
                 fontsize=10, loc='left')
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout()
    _show_or_save(fig, savefig, path, filename, fileformat)
    return None
