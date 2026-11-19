#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on jul 2024

@author: tiagoburiol
@coworker: buligonl; josue@sehnem.com
"""

import pandas as pd
import numpy as np
from IPython.display import clear_output
from scipy.spatial import ConvexHull
import concurrent.futures
import time
import os


#PySASF imports
from pysasf import solvers
from pysasf import stats

def run_repetitions_and_reduction (bd, key, reductions, percents = False,
                                   repetitions = 50, target = None):
    inicio = time.time()
    cv = lambda x: np.std(x) / np.mean(x) *100
    filename = bd.filename+'_'+str(key)
    
    # create the columns names for return dataframe
    df_out_cols = ['nSamp','CV','Mean','Std', 'Total', 'Feas']
    nSources = len(bd.sources)
    for i in range(nSources):
        df_out_cols.append('MeanP'+str(i+1))
    df_out_data = []


    # number of combinations for one sample of 'key' (product of the sizes
    # of all the other groups, targets 'Y' included)
    prod = 1
    for k in bd.df_dict:
        if k != key:
            if k == 'Y' and target is not None:
                prod = prod*np.size(target)  # only the chosen target(s)
            else:
                prod = prod*len(bd.df_dict[k])

    # sample sizes computed from the percentages
    if percents == True:
        percents_reductions = list(reductions)
        ssize = len(bd.df_dict[key])
        reductions = np.round(ssize/100*np.array(reductions)).astype(int)
        reductions = list(reductions)
        print ("Number of samples:", key, reductions)
    labels = percents_reductions if percents == True else reductions

    def compute_area(pts):
        hull = ConvexHull(pts)
        area = hull.volume # area for 2d points
        return area

    # loop over the sample-size reductions
    for n, nSamp in zip(reductions, labels):
        points_set = []
        areas = []
        feas_counts = []   # number of feasible solutions in each repetition
        feas_means = []    # mean feasible proportions in each repetition
        filename = filename+'-'+str(n)

        t1 = time.time()
        for i in range(repetitions):
            t2 = time.time()
            if t2-t1>0.5:
                print ('Processing for', n, 'subsamples of',key,
                   ', repetition number', i+1,end='\r', flush=True)
                t1=t2

            _,Pfea = stats.randon_props_subsamples(bd, key, n,
                                                   only_feasebles=True, target=target)

            feas_counts.append(Pfea.shape[0])
            if Pfea.shape[0]>0:
                feas_means.append(np.mean(Pfea, axis=0))

            if Pfea.shape[0]>=4:
                Pcr = stats.confidence_region(Pfea[:,0:2], p = 95)
                points_set.append(Pcr)

        # areas of the confidence regions, computed in parallel
        with concurrent.futures.ThreadPoolExecutor() as executor:
             areas = list(executor.map(compute_area, points_set))


        # insert data for df_out (averages over the repetitions)
        if len(areas) > 0:
            CV = np.round(cv(areas),4)
            Mean = np.round(np.mean(areas),4)
            Std = np.round(np.std(areas),4)
        else:
            CV = Mean = Std = np.nan
        Total = prod*n
        Feas = int(np.round(np.mean(feas_counts)))
        if len(feas_means) > 0:
            MeanPs = list(np.mean(feas_means, axis=0))
        else:
            MeanPs = [np.nan]*nSources
        df_out_data.append([nSamp,CV,Mean,Std,Total,Feas] + MeanPs)

    # Clean the terminal and print some infos
    clear_output(wait=True)
    fim = time.time()
    print ("Time for all runs:",fim-inicio)

    # create return dataframe
    df_out = pd.DataFrame(df_out_data, columns=df_out_cols)
    bd.cm_df = df_out

    # Saving file in cvs
    filepath = os.path.join(bd.output_folder, filename+'.csv')
    print ('Saving in', filepath)
    df_out.to_csv(filepath)
    return (df_out)
