![png](https://github.com/tiagoburiol/PySASF/blob/main/images/Logo_principal_horizontal_small.png?raw=true)

[![PyPI version](https://badge.fury.io/py/PySASF.svg)](https://pypi.org/project/PySASF/) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.13260171.svg)](https://doi.org/10.5281/zenodo.13260171) 



# PySASF
**A Python package for Source Apportionment with Sediment Fingerprinting.**

PySASF package version running on Python Software has been developed for reproducing the results published in [Clarke and Minella
(2016)](https://onlinelibrary.wiley.com/doi/abs/10.1002/hyp.10866). This initiative originated from a collaboration between the Department of Soil and the Department of Mathematics at Federal University of Santa Maria ([UFSM](https://www.ufsm.br/)).

The first version of PySASF was tested mainly on the data set available by the Interdisciplinary Research Group on Erosion and Surface Hydrology -
[GIPEHS](https://www.ufsm.br/laboratorios/lapehs). However, it can be used in different data sets. A revised description emphasizing a step-by-step mathematical formulation used in the research, and an updated algorithm with the instruction sequence that operationalizes the alternative mixture
model can be found in [COAM](https://link.springer.com/journal/40314).

The PySASF package is available in this [Github]( https://github.com/tiagoburiol/PySASF) repository
and archived on [PyPi](https://pypi.org/project/PySASF/). This package is free and new versions can be prepared to increase access to new methods related to sediment tracing.


## Installation

Install from [PyPI](https://pypi.org/project/PySASF/) by typing the following command line in a terminal

    $ pip install PySASF

This also installs the required dependencies ([NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [Matplotlib](https://matplotlib.org/), [Pandas](https://pandas.pydata.org/) and [openpyxl](https://openpyxl.readthedocs.io/), used to read `.xlsx` files). Optional features need extra packages, which can be installed with

    $ pip install "PySASF[extras]"

This adds [pyarrow](https://arrow.apache.org/docs/python/), needed to save and load results in the compressed `gzip` format, [IPython](https://ipython.org/), used to refresh progress messages inside Jupyter, and [seaborn](https://seaborn.pydata.org/).

The source and wheel files of each version are also attached to the [GitHub Releases](https://github.com/tiagoburiol/PySASF/releases) page.


You can download a Python script for testing from [here](https://github.com/tiagoburiol/PySASF/blob/main/tests/cm.py). You need to download the data file from [here](https://github.com/tiagoburiol/PySASF/blob/main/data/arvorezinha_database.xlsx) and store it in a folder named `data` in the same directory as the script. Then you can run it using the terminal command:


    $ python3 cm.py


This script runs a terminal version of the example of usage in the
[quick start](https://github.com/tiagoburiol/PySASF/blob/main/notebooks/quick_start.ipynb) notebook.


Alternatively you can download the full project sources [here](https://github.com/tiagoburiol/PySASF/archive/refs/heads/main.zip), unzip and go to notebooks directory. Open `quick_start.ipynb` using [Jupyter Notebook](https://jupyter.org/) or [Jupyter Lab](https://jupyter.org/).

If you receive a `No module named 'pysasf'` error message, try including the following lines in the beginning of your notebook:

```python
import sys
sys.path.append('/your_path_to/PySASF-main')
```

Replace `your_path_to` with the path to the directory where PySASF-main was extracted.


## Example of usage

(*) *The methodology used in the selection of potential sources and discriminatory analysis, which defines the best set of tracers, are described in [Minella et al. (2008)]( https://doi.org/10.1016/j.jhydrol.2007.10.026)*

### 1. Uploading data

A good starting point is to import the `BasinData` class, which stores the data of a basin's sediment sources. Create an instance of `BasinData` and load the data from a file. Here the data files are kept in the `data` directory one level above the notebooks. The import and the creation of a `BasinData` instance are shown below.


```python
# If you don't have PySASF installed, add the project root to the path:
import sys
sys.path.append('..')
```

```python
from pysasf.basindata import BasinData
```

The subsampling routines draw samples at random. A fixed seed is set below so that the results shown here can be reproduced exactly.

```python
# Fixed seed for reproducible results.
# Remove (or comment out) the line below to get a different random sampling on each run.
import numpy as np
np.random.seed(42)
```

```python
arvorezinha = BasinData("../data/arvorezinha_database.xlsx")
```

Once the file is loaded, some information and statistics can be visualized, as shown in the following examples.


```python
arvorezinha.infos()
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Sample Sizes</th>
      <th>Fe</th>
      <th>Mn</th>
      <th>Cu</th>
      <th>Zn</th>
      <th>Ca</th>
      <th>K</th>
      <th>P</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>C</th>
      <td>9</td>
      <td>9</td>
      <td>9</td>
      <td>9</td>
      <td>9</td>
      <td>9</td>
      <td>9</td>
    </tr>
    <tr>
      <th>E</th>
      <td>9</td>
      <td>9</td>
      <td>9</td>
      <td>9</td>
      <td>9</td>
      <td>9</td>
      <td>9</td>
    </tr>
    <tr>
      <th>L</th>
      <td>20</td>
      <td>20</td>
      <td>20</td>
      <td>20</td>
      <td>20</td>
      <td>20</td>
      <td>20</td>
    </tr>
    <tr>
      <th>Y</th>
      <td>24</td>
      <td>24</td>
      <td>24</td>
      <td>24</td>
      <td>24</td>
      <td>24</td>
      <td>24</td>
    </tr>
  </tbody>
</table>




```python
arvorezinha.means()
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Means</th>
      <th>Fe</th>
      <th>Mn</th>
      <th>Cu</th>
      <th>Zn</th>
      <th>Ca</th>
      <th>K</th>
      <th>P</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>C</th>
      <td>6.21</td>
      <td>1470.45</td>
      <td>18.23</td>
      <td>79.71</td>
      <td>165.23</td>
      <td>3885.12</td>
      <td>0.03</td>
    </tr>
    <tr>
      <th>E</th>
      <td>6.76</td>
      <td>811.95</td>
      <td>23.28</td>
      <td>86.02</td>
      <td>76.10</td>
      <td>3182.27</td>
      <td>0.01</td>
    </tr>
    <tr>
      <th>L</th>
      <td>6.63</td>
      <td>1854.05</td>
      <td>20.05</td>
      <td>88.28</td>
      <td>159.17</td>
      <td>6572.31</td>
      <td>0.06</td>
    </tr>
    <tr>
      <th>Y</th>
      <td>6.16</td>
      <td>1119.02</td>
      <td>30.92</td>
      <td>99.66</td>
      <td>276.47</td>
      <td>9445.76</td>
      <td>0.07</td>
    </tr>
  </tbody>
</table>




```python
arvorezinha.std()
```


<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>STD</th>
      <th>Fe</th>
      <th>Mn</th>
      <th>Cu</th>
      <th>Zn</th>
      <th>Ca</th>
      <th>K</th>
      <th>P</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>C</th>
      <td>0.48</td>
      <td>548.49</td>
      <td>2.41</td>
      <td>7.84</td>
      <td>82.19</td>
      <td>1598.45</td>
      <td>0.01</td>
    </tr>
    <tr>
      <th>E</th>
      <td>0.98</td>
      <td>399.90</td>
      <td>1.98</td>
      <td>6.96</td>
      <td>26.21</td>
      <td>948.95</td>
      <td>0.01</td>
    </tr>
    <tr>
      <th>L</th>
      <td>1.07</td>
      <td>399.77</td>
      <td>3.86</td>
      <td>15.70</td>
      <td>79.33</td>
      <td>2205.99</td>
      <td>0.01</td>
    </tr>
    <tr>
      <th>Y</th>
      <td>1.01</td>
      <td>294.13</td>
      <td>10.13</td>
      <td>8.40</td>
      <td>79.37</td>
      <td>2419.21</td>
      <td>0.02</td>
    </tr>
  </tbody>
</table>



### 2. The clarkeminella module (cm.py)

We can easily reproduce the Clarke and Minella (2016) method for measuring the increase in uncertainty when sampling sediment fingerprinting. A full explanation of this method is available in the paper 'Evaluating sampling efficiency when estimating sediment source contributions to suspended sediment in rivers by fingerprinting.' DOI: 10.1002/hyp.10866. The steps required to achieve the same results described in the paper can be executed with a few function calls, as shown below.

First, we need to import the `clarkeminella` analysis module. We will refer to it as `cm`.


```python
import pysasf.clarkeminella as cm
```

Now we will calculate all the possible combinations of proportions contributed by the sediment sources and save them to files. The routine `calculate_and_save_all_proportions()` creates two files: one with the indexes of all possible sample combinations in the database, and another with the corresponding proportions. The default calculation method is ordinary least squares; other methods can be chosen with `arvorezinha.set_solver_option(option)`.

To set your output folder, use `arvorezinha.set_output_folder(path='/yourpath/folder')`.


```python
arvorezinha.set_output_folder('../output')
```

    Setting output folder as: ../output
    Folder to save output files is: '../output'.



```python
arvorezinha.calculate_and_save_all_proportions(load=False)
```

    Done! Time processing: 1.9841647148132324
    Total combinations: 38880 , shape of proportions: (38880, 3)
    Saving combinations indexes in: ../output/C9E9L20Y24_combs.txt
    Saving proportions calculated in: ../output/C9E9L20Y24_props.txt
    Feasebles boolean array is saded in: ../output/C9E9L20Y24_feas.txt
    Time for save files: 0.18823671340942383


If you want to keep the proportion solutions and the combination indexes in memory, use `load=True` (the default option) when calling the routine above. They will then be stored in the `BasinData` object.

To read the created files and load the proportion solutions and combination indexes, use the `load_combs_and_props_from_files(combs_file, props_file)` function, as shown below.


```python
combs, Ps = arvorezinha.load_combs_and_props_from_files(arvorezinha.output_folder+'/C9E9L20Y24_combs.txt',
                                                        arvorezinha.output_folder+'/C9E9L20Y24_props.txt')
```

    Loading combs and props files from: ../output


We can verify the loaded array data as follows:


```python
display(combs, Ps)
```


    array([[ 0,  0,  0,  0],
           [ 0,  0,  0,  1],
           [ 0,  0,  0,  2],
           ...,
           [ 8,  8, 19, 21],
           [ 8,  8, 19, 22],
           [ 8,  8, 19, 23]])



    array([[ 0.445 , -0.2977,  0.8526],
           [ 0.3761,  0.128 ,  0.4959],
           [ 0.3454,  0.1248,  0.5298],
           ...,
           [ 0.4963, -0.0081,  0.5118],
           [ 0.4212, -0.6676,  1.2464],
           [-0.0679, -0.138 ,  1.206 ]])


Clarke and Minella's criterion for a feasible solution is that the proportion contributed by each source is greater than 0 and less than 1. The feasible solutions are flagged by the boolean array `arvorezinha.feas`, as shown below.


```python
Pfea = Ps[arvorezinha.feas]
print("The total number of feasible solution is:", len(Pfea))
```

    The total number of feasible solution is: 8132


A confidence region can be calculated in 2 dimensions by keeping the 95% of feasible proportions closest to their mean, measured by the Mahalanobis distance. A more detailed explanation can be found in Clarke and Minella's paper.

The `stats` module implements a function to get a confidence region, as shown in the example below.


```python
from pysasf import stats
```


```python
Pcr = stats.confidence_region(Pfea[:,0:2], space_dist='mahalanobis')
print("The total number of points in 95% confidence region is:", len(Pcr))
```

    The total number of points in 95% confidence region is: 7725


Let's draw the confidence region using the `draw_hull(pts)` function from the `plots` module.


```python
from pysasf import plots
plots.draw_hull(Pcr, title = 'Confidence region')
```

    Please, set a path to save the convex hull figure.



    
![png](https://github.com/tiagoburiol/PySASF/blob/main/images/output_25_1.png?raw=true)
    


To randomly take a subset of the solutions, with a sample size of 4 for source Y, for example, we can do as shown below.


```python
n = 4
combs, Ps = stats.randon_props_subsamples(arvorezinha, 'Y', n)
print("Subset Ps of size:", Ps.shape[0])
```

    Subset Ps of size: 6480


To plot the points of the 95% confidence region for this subset and save the figure to a file, we proceed as follows:


```python
P_feas = arvorezinha.get_feasebles(Ps)
P_cr = stats.confidence_region(P_feas, space_dist='mahalanobis2d')
```


```python
plots.draw_hull(P_cr, savefig = True, path=arvorezinha.output_folder,
                title = f'Confidence region 95% with Y size = {n}')
```

    Plot figure saved in: ../output/convex_hull.png


A figure will be saved in the output folder. To create several plots for a sequence of reductions in the number of samples of a given source, we can proceed as follows.


```python
for n in [2,4,8,12,16,20,24]:
    combs,Ps = stats.randon_props_subsamples(arvorezinha, 'Y', n)
    P_feas = arvorezinha.get_feasebles(Ps)
    P_cr = stats.confidence_region(P_feas,space_dist='mahalanobis2d')
    name = 'confidence_region_Y'+str(n)
    ax = plots.draw_hull(P_cr, savefig = True, 
                         path = arvorezinha.output_folder,filename = name)
    print('Saving figure named:', name)
    
```

    Plot figure saved in: ../output/confidence_region_Y2.png
    Saving figure named: confidence_region_Y2
    Plot figure saved in: ../output/confidence_region_Y4.png
    Saving figure named: confidence_region_Y4
    Plot figure saved in: ../output/confidence_region_Y8.png
    Saving figure named: confidence_region_Y8
    Plot figure saved in: ../output/confidence_region_Y12.png
    Saving figure named: confidence_region_Y12
    Plot figure saved in: ../output/confidence_region_Y16.png
    Saving figure named: confidence_region_Y16
    Plot figure saved in: ../output/confidence_region_Y20.png
    Saving figure named: confidence_region_Y20
    Plot figure saved in: ../output/confidence_region_Y24.png
    Saving figure named: confidence_region_Y24


The figure below shows an example of three images generated in the loop above. The images correspond to the confidence regions for random subsamples of Y with sizes 2, 8, and 20.

![png](https://github.com/tiagoburiol/PySASF/blob/main/images/regions_small.png?raw=true)


### 3. Processing data from reductions and repetitions 

Clarke and Minella's article presents tables and graphs of average values for 50 repetitions, taking subsamples of different sizes drawn from each sample set. For each sample reduction, the 95% confidence regions are calculated, along with the mean proportions $P_1$ and $P_2$ and their standard deviations.

The full analysis can be reproduced and customized using the routine `run_repetitions_and_reduction(basindata, source_key, list_of_reductions, repetitions=50)`. The results are saved in a `csv` file, which can be loaded later. An example is shown below.


```python
reductions_L = [2,4,8,12,16,20]
cm.run_repetitions_and_reduction(arvorezinha, 'L', reductions_L)
```

    Time for all runs: 5.575263977050781
    Saving in ../output/C9E9L20Y24_L-2-4-8-12-16-20.csv

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>nSamp</th>
      <th>CV</th>
      <th>Mean</th>
      <th>Std</th>
      <th>Total</th>
      <th>Feas</th>
      <th>MeanP1</th>
      <th>MeanP2</th>
      <th>MeanP3</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2</td>
      <td>12.0827</td>
      <td>0.3531</td>
      <td>0.0427</td>
      <td>3888</td>
      <td>808</td>
      <td>0.333465</td>
      <td>0.242735</td>
      <td>0.423799</td>
    </tr>
    <tr>
      <th>1</th>
      <td>4</td>
      <td>7.4254</td>
      <td>0.3846</td>
      <td>0.0286</td>
      <td>7776</td>
      <td>1649</td>
      <td>0.340765</td>
      <td>0.250231</td>
      <td>0.409004</td>
    </tr>
    <tr>
      <th>2</th>
      <td>8</td>
      <td>3.3650</td>
      <td>0.3955</td>
      <td>0.0133</td>
      <td>15552</td>
      <td>3232</td>
      <td>0.341881</td>
      <td>0.246241</td>
      <td>0.411877</td>
    </tr>
    <tr>
      <th>3</th>
      <td>12</td>
      <td>2.3397</td>
      <td>0.3988</td>
      <td>0.0093</td>
      <td>23328</td>
      <td>4913</td>
      <td>0.338964</td>
      <td>0.244767</td>
      <td>0.416267</td>
    </tr>
    <tr>
      <th>4</th>
      <td>16</td>
      <td>1.2862</td>
      <td>0.4010</td>
      <td>0.0052</td>
      <td>31104</td>
      <td>6530</td>
      <td>0.338946</td>
      <td>0.245149</td>
      <td>0.415905</td>
    </tr>
    <tr>
      <th>5</th>
      <td>20</td>
      <td>0.0000</td>
      <td>0.4024</td>
      <td>0.0000</td>
      <td>38880</td>
      <td>8132</td>
      <td>0.339917</td>
      <td>0.245394</td>
      <td>0.414688</td>
    </tr>
  </tbody>
</table>

```python
reductions_Y = [2,4,8,12,16,20,24]
cm.run_repetitions_and_reduction(arvorezinha, 'Y', reductions_Y)
```

    Time for all runs: 6.735484600067139
    Saving in ../output/C9E9L20Y24_Y-2-4-8-12-16-20-24.csv

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>nSamp</th>
      <th>CV</th>
      <th>Mean</th>
      <th>Std</th>
      <th>Total</th>
      <th>Feas</th>
      <th>MeanP1</th>
      <th>MeanP2</th>
      <th>MeanP3</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2</td>
      <td>12.0436</td>
      <td>0.3512</td>
      <td>0.0423</td>
      <td>3240</td>
      <td>685</td>
      <td>0.325637</td>
      <td>0.252323</td>
      <td>0.422040</td>
    </tr>
    <tr>
      <th>1</th>
      <td>4</td>
      <td>6.7030</td>
      <td>0.3873</td>
      <td>0.0260</td>
      <td>6480</td>
      <td>1342</td>
      <td>0.343881</td>
      <td>0.253648</td>
      <td>0.402470</td>
    </tr>
    <tr>
      <th>2</th>
      <td>8</td>
      <td>3.9248</td>
      <td>0.3947</td>
      <td>0.0155</td>
      <td>12960</td>
      <td>2681</td>
      <td>0.347318</td>
      <td>0.244009</td>
      <td>0.408672</td>
    </tr>
    <tr>
      <th>3</th>
      <td>12</td>
      <td>3.0672</td>
      <td>0.3981</td>
      <td>0.0122</td>
      <td>19440</td>
      <td>3969</td>
      <td>0.338961</td>
      <td>0.247091</td>
      <td>0.413947</td>
    </tr>
    <tr>
      <th>4</th>
      <td>16</td>
      <td>1.8550</td>
      <td>0.4016</td>
      <td>0.0075</td>
      <td>25920</td>
      <td>5451</td>
      <td>0.339708</td>
      <td>0.248276</td>
      <td>0.412016</td>
    </tr>
    <tr>
      <th>5</th>
      <td>20</td>
      <td>1.1008</td>
      <td>0.4013</td>
      <td>0.0044</td>
      <td>32400</td>
      <td>6757</td>
      <td>0.339697</td>
      <td>0.244445</td>
      <td>0.415857</td>
    </tr>
    <tr>
      <th>6</th>
      <td>24</td>
      <td>0.0000</td>
      <td>0.4024</td>
      <td>0.0000</td>
      <td>38880</td>
      <td>8132</td>
      <td>0.339917</td>
      <td>0.245394</td>
      <td>0.414688</td>
    </tr>
  </tbody>
</table>

```python
def output_csv(key, reductions):
    name = arvorezinha.filename + '_' + key + ''.join('-' + str(n) for n in reductions)
    return arvorezinha.output_folder + '/' + name + '.csv'

files = [output_csv('Y', reductions_Y), output_csv('L', reductions_L)]
plots.plot_cm_outputs(files, 'nSamp', 'CV', savefig=False)
```


    
![png](https://github.com/tiagoburiol/PySASF/blob/main/images/output_39_0.png?raw=true)
    


## Development

To work on PySASF, clone the repository and install it in editable mode with the test dependencies:

    $ git clone https://github.com/tiagoburiol/PySASF.git
    $ cd PySASF
    $ pip install -e ".[test]"

Run the test suite with

    $ pytest

The tests check, among other things, the known results for the Arvorezinha dataset (38880 combinations, 8132 feasible solutions and 7725 points in the 95% confidence region). They run automatically on GitHub for every push to `main` and every pull request.

### Releasing a new version

New versions are published to [PyPI](https://pypi.org/project/PySASF/) automatically by the `Release` workflow when a version tag is pushed:

1. Update `version` in `pyproject.toml` (for example, `0.0.6`) and merge the change into `main`.
2. Create and push a tag with the same version, prefixed by `v`:

        $ git tag v0.0.6
        $ git push origin v0.0.6

The workflow runs the tests, checks that the tag matches the version in `pyproject.toml`, builds the package, uploads it to PyPI and creates a GitHub Release with the package files. A version number can only be uploaded to PyPI once, so each release needs a new version.
