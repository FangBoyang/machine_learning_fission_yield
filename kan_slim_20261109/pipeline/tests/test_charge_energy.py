from pathlib import Path
import importlib.util
import json
import sys
import tempfile
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from interpretability.charge_pilot import make_model
from interpretability.charge_energy import hidden_origin,native_shifts,tail,EnergyFormula,numpy_shifts,section_yield,export_numpy


class ChargeEnergyTests(unittest.TestCase):
    def test_anchored_native_graph_reconstructs_full_kan(self):
        torch.set_num_threads(2);model=make_model(3,[5,4])
        x=torch.tensor(np.random.default_rng(7).uniform(-1,1,(97,2)),dtype=torch.float64)
        with torch.no_grad():
            expected=model(x)[:,0]
            actual=tail(model,hidden_origin(model,x[:,0])+native_shifts(model,x[:,1]))
        torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-12)

    def test_thermal_anchor_survives_energy_constant_changes(self):
        model=make_model(2,[5,4]);poly=dict(kind='polynomial',degree=2,coefficients=[7.,-.4,.3],parameters=[],center=.1,scale=1.3)
        approximate=EnergyFormula(model,[poly,poly]);z=torch.linspace(-1,1,29,dtype=torch.float64);e=torch.full_like(z,-1.)
        with torch.no_grad():
            original=model(torch.column_stack([z,e]))[:,0]
            symbolic=approximate(hidden_origin(model,z),e)
        torch.testing.assert_close(original,symbolic,atol=1e-12,rtol=1e-12)
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))

    def test_standalone_fixed_z_formula_and_missing_z_guard(self):
        polynomial=dict(kind='polynomial',degree=2,coefficients=[.1,.4,.2],parameters=[],center=0.,scale=1.)
        spec=dict(energy_edges=[polynomial],hidden_scale=[.8],lower_energy=0.,upper_energy=14.,yield_scale=3.,
            output_scale=1.2,output_bias=-.1,sections={'46':dict(hidden_origin=[.3],output_edges=[polynomial],output_bias=.05)})
        e=np.linspace(0,14,53);expected=section_yield(spec,46,e)
        np.testing.assert_allclose(numpy_shifts(spec,[-1]),0,atol=1e-14)
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);(folder/'energy_formula.json').write_text(json.dumps(spec));export_numpy(folder)
            module_spec=importlib.util.spec_from_file_location('energy_export',folder/'energy_formula_numpy.py')
            module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
            np.testing.assert_allclose(module.yield_at_z(46,e),expected,atol=1e-12)
            self.assertTrue(np.isfinite(module.yield_at_z(46,4.)))
            with self.assertRaises(ValueError):module.yield_at_z(45,4.)
            with self.assertRaises(ValueError):module.yield_at_z(46.5,4.)


if __name__=='__main__':unittest.main()
