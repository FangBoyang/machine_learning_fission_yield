"""Recompute the six current formula candidates without training (NumPy only)."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'pipeline/output/interpretability/jendl_z_capacity_20261025_01'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_formula(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Optional new verification JSON; refuses overwrite.')
    args = parser.parse_args()
    recommendation = read(RUN / 'report/recommendation.json')
    with (RUN / 'target.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    z, e, y = (np.array([float(r[k]) for r in rows]) for k in ['Z', 'E', 'Yield'])
    charges = np.unique(z)
    assert len(y) == 147 and len(charges) == 49 and len(np.unique(e)) == 3
    dense_e = np.unique(np.r_[np.linspace(0, 14, 1123), np.unique(e)])
    zz, ee = np.meshgrid(charges, dense_e)
    output = {'scope': 'Read-only recomputation; no fitting or new scientific validation',
              'data_rows': len(y), 'charge_domain': [23, 71], 'energies': np.unique(e).tolist(),
              'numpy_version': np.__version__, 'models': {}}
    for name, expected in recommendation['comparison'].items():
        model_path = RUN / expected['model_path']
        formula = load_formula(model_path.with_name('formula_numpy.py'), name)
        model = formula.MODEL
        prediction = formula.yield_ze(z, e)
        rmse = float(np.sqrt(np.mean((prediction-y)**2)))
        assert abs(rmse-expected['rmse']) < 1e-8, (name, rmse)
        design = formula.design(model, np.column_stack([z,e]))
        rank = int(np.linalg.matrix_rank(design))
        assert rank == len(model['weights']) == expected['target_rank']
        a, b = formula.components_ze(zz, ee)
        pred = formula.yield_ze(zz, ee)
        difference = float(np.max(np.abs(a+b-pred)))
        assert difference < 1e-8
        # Independent algebraic collapse into Y=A(Z)+B(Z)*E/14+C(Z)*exp(-kE).
        shape = model['source']['energy_by_group']
        assert shape[0] == shape[1] and shape[0]['family'] == 'linear_exp'
        k = float(np.exp(shape[0]['parameters'][0])/14)
        matrices = []; offset = 0
        for bank in model['z_banks']:
            bank = np.asarray(bank); count = bank.shape[1]*3
            weight = np.asarray(model['weights'][offset:offset+count]).reshape(-1,3)
            matrices.append(bank@weight); offset += count
        phi = formula.matrix(model['source']['z'], (charges-47)/24)
        abc = phi@(matrices[0]+matrices[1])
        collapsed = abc[:,0][None,:]+abc[:,1][None,:]*ee/14+abc[:,2][None,:]*np.exp(-k*ee)
        collapsed_error = float(np.max(np.abs(collapsed-pred)))
        assert collapsed_error < 1e-8
        # Every continuous-E extremum for each integer Z is an endpoint or derivative root.
        minimum = float('inf'); minimum_location = None
        for charge, (av,bv,cv) in zip(charges,abc):
            candidates = [0.,14.]
            if bv != 0 and cv != 0:
                ratio = bv/(14*k*cv)
                if ratio > 0:
                    stationary = -np.log(ratio)/k
                    if 0 < stationary < 14: candidates.append(float(stationary))
            for energy in candidates:
                value = float(av+bv*energy/14+cv*np.exp(-k*energy))
                if value < minimum: minimum, minimum_location = value,[int(charge),energy]
        assert abs(minimum-expected['min_yield']) < 1e-8
        per_energy = [float(np.sqrt(np.mean((prediction[e==en]-y[e==en])**2))) for en in np.unique(e)]
        output['models'][name] = dict(path=str(model_path.relative_to(ROOT)).replace('\\','/'),
            rmse=rmse, per_energy_rmse=per_energy, target_weights=len(model['weights']), rank=rank,
            dense_query_points=int(zz.size), component_sum_max_error=difference,
            collapsed_formula_max_error=collapsed_error, continuous_E_minimum=minimum,
            minimum_Z_E=minimum_location, passed=True)
    output['all_passed'] = True
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x',encoding='utf-8') as f:
            json.dump(output,f,ensure_ascii=False,indent=2)
    print(json.dumps(output,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
