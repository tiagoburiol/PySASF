print ('Running cm.py')
import sys
import os

# Directory of this script. If PySASF is not installed, the project root
# (one level above 'tests') is added to the path.
here = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(here))

from pysasf.basindata import BasinData
import pysasf.clarkeminella as cm
from pysasf import plots
from pysasf import stats


# The data file is looked for in a 'data' folder next to this script,
# or in the project's 'data' folder.
datafile = os.path.join(here, "data", "arvorezinha_database.xlsx")
if not os.path.exists(datafile):
    datafile = os.path.join(os.path.dirname(here), "data", "arvorezinha_database.xlsx")
data = BasinData(datafile)

print(data.infos())
print(data.means())
print(data.std())

data.set_output_folder(os.path.join(here, 'output_test'))

data.calculate_and_save_all_proportions(load=False)

combs, Ps = data.load_combs_and_props_from_files(
    os.path.join(data.output_folder, data.filename+'_combs.txt'),
    os.path.join(data.output_folder, data.filename+'_props.txt'))

print('All combinations indexes:', combs)
print('All proportions calculated:', Ps)

Pfea = Ps[data.feas]
print("The total number of feasible solution is:", len(Pfea))

Pcr = stats.confidence_region(Pfea[:,0:2], space_dist='mahalanobis')
print("The total number of points in 95% confidence region is:", len(Pcr))

plots.draw_hull(Pcr, path = data.output_folder,
                filename='convex_hull', savefig = True)

for n in [2,4,8,12,16,20,24]:
    combs,Ps = stats.randon_props_subsamples(data, 'Y', n)
    P_feas = data.get_feasebles(Ps)
    P_cr = stats.confidence_region(P_feas,space_dist='mahalanobis2d')
    name = 'confidence_region_Y'+str(n)
    ax = plots.draw_hull(P_cr, savefig = True,
                         path = data.output_folder, filename = name)

reductions_Y = [2,4,8,12,16,20,24]
reductions_L = [2,4,8,12,16,20]
print(cm.run_repetitions_and_reduction(data, 'Y', reductions_Y))
print(cm.run_repetitions_and_reduction(data, 'L', reductions_L))

def output_csv(key, reductions):
    name = data.filename + '_' + key + ''.join('-' + str(n) for n in reductions)
    return os.path.join(data.output_folder, name + '.csv')

files = [output_csv('Y', reductions_Y), output_csv('L', reductions_L)]
plots.plot_cm_outputs(files, 'nSamp', 'CV', savefig=True, path=data.output_folder)
