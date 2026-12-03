#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on jul 2024

@author: tiagoburiol
@coworker: buligonl; josue@sehnem.com
"""
import pandas as pd
import numpy as np
import time
import os


# PySASF imports
from pysasf.utils import clear_output
from pysasf import readers
from pysasf import stats
from pysasf import solvers

SOLVER_OPTIONS = ('ols', 'ols0', 'gls', 'opt')
FEASIBILITY_OPTIONS = (1, 2, 3)
FILE_FORMATS = ('txt', 'gzip')


def _check_option(name, value, valid):
    if value not in valid:
        raise ValueError(f"Invalid {name} {value!r}. Valid options are: "
                         + ", ".join(repr(v) for v in valid) + ".")


def _check_same_format(*files):
    exts = {os.path.splitext(str(f))[1].lstrip('.') for f in files}
    if len(exts) != 1 or not exts <= set(FILE_FORMATS):
        raise ValueError("Files must all be '.txt' or all be '.gzip', got: "
                         + ", ".join(map(str, files)))


class BasinData:
    """
    A class to store and process a basin sediments dataset. 

    Attributes:
    ----------
    df_dict: str
        Dictionary of Pandas dataframes for store sources and suspended sediments data.
    tracers: str list
        List of tracer names.   
    sources: str list
        List of sediment sources names. 
    combs: numpy.array
        Array of indexes (int) for all possible combinations of data samples.
    props: numpy.array
        Array of all proportions solutions for all combinations (combs) of data samples.
    feas: boolean list
        List of feaseble propportions ('props[feas]' return only feasebles). 
    solver_option = srt
        Solver options ('ols' or 'gls') to calculate the proportions. Default is 'ols'.
    cm_df: pandas DataFrame
        The dataframe containing the results from clarkeminella analysis scheme.
        
    Methods:
    -------
    infos():
        Returns a dataframe whith basic dataset infos (names, sources and sample sizes).
    means():
        Returns a dataframe whith means of dataset.
    std():
        Returns a dataframe whith std of dataset.
    set_solver_option(opt):
        To set the solver option for overdeterminated system. Options are 'ols'(default) and 'gls'.
    set_output_folder(path):
        Set the output folder (str) to save files. 
    load_combs_and_props_from_files(fc,fp):
        Function to load the combinations and the proportions saved files.
    
    
    Internal Methods:
    -----------------
    _save_array_in_file(self,array,output_folder,filename,fileformat,numberformat):
        Used to save a array in a output file.
        
    """
    def __init__(self, filename):
        df = readers.read_datafile(filename)
        
        self.df_dict = {}
        self.tracers = list(df.columns[1:])
        self.sources = []
        self.combs = np.array([])
        self.props = np.array([])
        self.feas = None
        self.S_inv = None
        self.solver_option = 'ols'
        self.output_folder= os.path.join(os.path.expanduser("~"), "PySASF/output")
        self.cm_df = None
        self.cm_all_Pfea = None

        
        # split data on a dataframes dictionary
        names = df[df.columns[0]].unique()
        df_temp2 = pd.DataFrame()
        for name in names:
            data = df[df[df.columns[0]]==name].values[:,1:]
            if name[0:6]!='Target':
                df_temp = pd.DataFrame(data.astype(float), columns=self.tracers)
                self.df_dict[name]=df_temp
                self.sources.append(name)
            else:
                df_temp = pd.DataFrame(data.astype(float),columns=self.tracers)
                df_temp2 = pd.concat((df_temp2, df_temp))
        self.df_dict['Y']=df_temp2.reset_index(drop=True)

        Y = self.df_dict['Y'].values.astype(float)
        
        self.S_inv = np.linalg.inv(np.cov(Y.T))
        return None

    def infos(self):
        return (stats.infos(self))
        
    def means(self):
        return (stats.means(self))
    
    def std(self):
        return (stats.std(self))
        
    def set_solver_option(self,solver_option):
        _check_option('solver_option', solver_option, SOLVER_OPTIONS)
        self.solver_option = solver_option

    @staticmethod
    def _feasible_ids(Ps, option):
        _check_option('option', option, FEASIBILITY_OPTIONS)
        Ps = np.asarray(Ps)
        positive = np.all(Ps>0, axis=1)
        if option==1:
            return positive
        if option==2:
            return positive & (Ps.sum(axis=1)<1)
        return positive & (Ps.sum(axis=1)<=1)

    def get_feasebles(self,Ps, option=1):
        return Ps[self._feasible_ids(Ps, option)]

    '''
    Identify feasebles ans store in the 'self.feas' boolean array  
    '''
    def set_feasebles(self, Ps, option=1):
        self.feas = self._feasible_ids(Ps, option)
        


    # SET OUTPUT SOLVER ##############################################################
    def set_output_folder(self, path):
      
        if path!=self.output_folder:
            self.output_folder = path
            print ('Setting output folder as:', path)
            # Setting the folder for output saves
            if not os.path.exists(self.output_folder):
                os.makedirs(self.output_folder)
                print(f"Folder '{self.output_folder}' criated succesfully.")
            else:
                print(f"Folder to save output files is: '{self.output_folder}'.")

    # SAVE FILE ########################################################################
    def _save_array_in_file(self,array,output_folder,filename,fileformat,numberformat):
        _check_option('format', fileformat, FILE_FORMATS)
        self.set_output_folder(output_folder)
        if fileformat == 'txt':          
            if numberformat =='int':
                np.savetxt(self.output_folder+'/'+filename+'.'+fileformat,array, fmt='%1.0f')
            if numberformat =='float32':
                np.savetxt(self.output_folder+'/'+filename+'.'+fileformat,array, fmt='%1.4f')
        if fileformat == 'gzip':
            import pyarrow as pa
            import pyarrow.parquet as pq
            if numberformat =='int':
                array = np.array(array).astype(np.uint16)
            if numberformat =='float32':
                array = np.array(array).astype(np.float32)
            t = pa.Table.from_arrays([array.ravel()],['col0'])
            pq.write_table(t, self.output_folder+'/'+filename+'.'+fileformat,
                           compression='gzip')
            
    # LOAD FILES ########################################################################
    def load_combs_and_props_from_files(self,fc,fp):
        print('Loading combs and props files from:', self.output_folder)
        _check_same_format(fc, fp)
        if fc[-3:]=='txt' and fp[-3:]=='txt':
            combs = np.loadtxt(fc).astype(int)
            Ps = np.loadtxt(fp)
            self.combs = combs
            self.props = Ps
            self.filename = os.path.basename(fc)[:-len('_combs.txt')]
        if fc[-4:]=='gzip' and fp[-4:]=='gzip':
            import pyarrow.parquet as pq
            # gzip files store the arrays flattened: one column per group
            # (sources + 'Y') for combs and one column per source for props
            combs = np.array(pq.read_table(fc)).astype(int)
            combs = combs.reshape(-1, len(self.df_dict))
            self.combs = combs
            Ps = np.array(pq.read_table(fp))
            Ps = Ps.reshape(-1, len(self.sources))
            self.props = Ps
            self.filename = os.path.basename(fc)[:-len('_combs.gzip')]
        self.set_feasebles(Ps) 
        return self.combs, self.props

    def load_feasebles_from_file(self,ff):
        print('Loading feasebles proportion indexes from:', self.output_folder)
        _check_same_format(ff)
        if ff[-3:]=='txt':
            feas = np.loadtxt(ff)
            self.feas = feas.ravel().astype(bool)
        if ff[-4:]=='gzip':
            import pyarrow.parquet as pq
            feas = np.array(pq.read_table(ff))
            #array_shape = (int(len(feas)))
            #feas = feas.reshape(array_shape)
            self.feas = feas.ravel().astype(bool)
        return self.feas

    def _save_feasebles(self, feas, output_folder,filename,format):
        #booleans = [np.all(P>0) for P in Ps]
        self._save_array_in_file(self.feas,output_folder,filename,format,'int')
        print ('Feasebles boolean array is saded in:',output_folder+'/'+filename+'.'+format)
        #self.feas=booleans
        return None

    
   ################################################################################
    def calcule_all_props(self, solve_opt='ols', chunk_size=100_000):
        '''
        Calculate the proportions for all combinations of samples (one sample
        of each source and one target sample).

        Returns the combinations as an (N, n_sources+1) int array of sample
        indexes (the last column is the target 'Y') and the proportions as an
        (N, n_sources) array. The 'ols', 'ols0' and 'gls' options are solved
        in vectorized batches of 'chunk_size' combinations; 'opt' solves one
        optimization problem per combination.
        '''
        _check_option('solve_opt', solve_opt, SOLVER_OPTIONS)
        df_dict = self.df_dict
        S_inv = self.S_inv

        keys = list(df_dict.keys())
        sizes = [len(df_dict[key]) for key in keys]
        self.filename = ''.join(key+str(size) for key, size in zip(keys, sizes))

        # All possible combinations of sample indexes, in the same order as
        # itertools.product (the last group, 'Y', varies fastest)
        combs = np.indices(sizes).reshape(len(keys), -1).T

        # Data of each group as float arrays
        sources_data = [df_dict[key].values.astype(float) for key in keys[:-1]]
        y_data = df_dict['Y'].values.astype(float)

        Ps = np.empty((len(combs), len(keys)-1))

        t1 = time.time()
        for start in range(0, len(combs), chunk_size):
            t2 = time.time()
            if t2-t1>0.5:
                clear_output(wait=True)
                percent = np.round(100*start/len(combs),2)
                print('Calculating proportion:', start, 'of', len(combs),
                      '(', percent ,'%)', end='\r', flush=True)
                t1=t2

            c = combs[start:start+chunk_size]
            # X[k] is the (tracers x sources) matrix of combination k
            X = np.stack([data[c[:, i]] for i, data in enumerate(sources_data)],
                         axis=-1)
            Y = y_data[c[:, -1]]
            #SOLVE
            if solve_opt == 'ols':
                P = solvers.solve_ols_cm_batch(Y, X)
            elif solve_opt == 'ols0':
                P = solvers.solve_ols_batch(Y, X)
            elif solve_opt == 'gls':
                P = solvers.solve_gls_batch(Y, X, S_inv)
            else:  # 'opt'
                P = np.array([solvers.solve_minimize(y, x) for y, x in zip(Y, X)])
            Ps[start:start+len(c)] = P
        self.set_feasebles(Ps)
        clear_output(wait=True)
        return combs, Ps
    ###############################################################################

    
    
    '''
    calculate_and_save_all_proportions
    '''
    def calculate_and_save_all_proportions(self, format='txt', key='Y', load=True):
        _check_option('format', format, FILE_FORMATS)
        if key!='Y':
            data=self.df_dict[key].values.astype(float)
            self.S_inv = np.linalg.inv(np.cov(data.T))
        
        inicio = time.time()
        # Calculating...
        combs, Ps = self.calcule_all_props(solve_opt = self.solver_option)
        
        
        fim = time.time()
        print ("Done! Time processing:",fim-inicio)
        print('Total combinations:',len(combs),', shape of proportions:', Ps.shape)
        inicio = time.time()

        # Saving
        if not os.path.exists(self.output_folder):
           os.makedirs(self.output_folder)
           print(f"Folder '{self.output_folder}' criated succesfully.")
        filename = ''
        for key in self.df_dict.keys():
            filename = filename+key+str(len(self.df_dict[key]))
        self.combs_filename = filename+'_combs'      
        self.props_filename = filename+'_props'
        self.feas_filename = filename+'_feas'
        print('Saving combinations indexes in:',
              self.output_folder+'/'+self.combs_filename+'.'+format)
        print('Saving proportions calculated in:',
              self.output_folder+'/'+self.props_filename+'.'+format)
        self._save_array_in_file(combs, self.output_folder, self.combs_filename, format,'int')
        self._save_array_in_file(Ps, self.output_folder, self.props_filename, format,'float32')
        self._save_feasebles(self.feas,self.output_folder,self.feas_filename, format)
        fim = time.time()
        print ("Time for save files:",fim-inicio)

        
        # Loading if load option is choosed
        if load:
            c_name = self.output_folder+'/'+self.combs_filename+'.'+format
            p_name = self.output_folder+'/'+self.props_filename+'.'+format
            c,p = self.load_combs_and_props_from_files(c_name,p_name)
            self.combs = c
            self.props = p
        return None




    
