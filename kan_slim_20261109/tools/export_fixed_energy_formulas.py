"""Fold the fitted energy gain into a standalone exact analytic graph."""
from pathlib import Path
import sys
import json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline/src'))
import numpy as np
import pandas as pd
import torch
from interpretability.modified_edges import NumericalSource,export_standalone,numpy_predict
from interpretability.split_grid_source import SplitGridSource
from probe_modified_edge_failures import FrozenEnergy


def main():
    checks=[]
    for seed in [1,2,3]:
        for repaired in [False,True]:
            name=f'modified_edge_split_grid_s{seed}_20261019_01' if repaired else f'modified_edge_diagnostic_s{seed}_20261019_01'
            folder=ROOT/'pipeline/output/interpretability'/name
            if repaired:folder=folder/'fixed_energy'
            saved=torch.load(folder/'selected.pth',weights_only=False)
            source=(SplitGridSource if repaired else NumericalSource)(**saved['source_config'])
            model=FrozenEnergy(source,seed);model.load_state_dict(saved['state'])
            formula=model.model.export();gain=float(model.gain.detach())
            last=formula['energy'][-1]
            last['a']=(np.asarray(last['a'])*gain).tolist()
            last['bias']=(np.asarray(last['bias'])*gain).tolist()
            formula['energy_gain_folded_into_last_layer']=gain
            formula['interpretation']='Exact piecewise cubic plus SiLU graph; not a compact physical law.'
            export_standalone(folder,formula)
            frame=pd.read_csv(folder/'dense_predictions.csv')
            y=numpy_predict(formula,frame.Z,frame.E)
            error=float(np.max(abs(y-frame.prediction)))
            np.testing.assert_allclose(y,frame.prediction,atol=1e-8,rtol=1e-9)
            (folder/'formula_description.txt').write_text(
                'Y(Z,E) = 20 * softplus(B_theta(Z,14) + alpha * (F_G(Z,E)-F_G(Z,14)))\n'
                f'alpha = {gain:.17g}\n'
                'B_theta is a KAN with GEF-trained edge shapes and trainable edge affine adapters.\n'
                'F_G is the frozen complete source KAN in the pre-softplus coordinate.\n'
                'Every spline has been replaced by explicit piecewise cubic coefficients plus SiLU.\n'
                'On interval [t_j,t_(j+1)), u=(x-t_j)/(t_(j+1)-t_j), spline=sum_(k=0)^3 c_jk*u^k.\n'
                'Outside the extended spline support the spline term is zero; the SiLU term remains.\n'
                'The last energy layer in formula.json already includes alpha. Do not multiply it again.\n'
                'The independent formula_numpy.py needs only NumPy and the adjacent formula.json.\n'
                'Reference anchoring and the frozen energy core are imposed diagnostic restrictions, not discovered laws.\n',encoding='utf-8')
            checks.append(dict(seed=seed,repaired=repaired,max_error=error,folder=str(folder)))
    out=ROOT/'pipeline/output/interpretability/modified_edge_transfer_final_20261019_01/fixed_formula_export_audit.json'
    out.write_text(json.dumps(dict(status='complete',checks=checks),indent=2),encoding='utf-8')
    print(out.read_text())


if __name__=='__main__':
    torch.set_num_threads(1);main()
