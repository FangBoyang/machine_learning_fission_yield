from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np
import pandas as pd
import torch
from kan import KAN
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from interpretability.native_mechanisms import (mask_sensitivities, physical_torch, objective_tensors,
    descriptors, capture, native_curve, module_expression, components)
from interpretability.interventions import masked_edges
from interpretability.symbolic import replace_edges, evaluate
from interpretability.native_perturbation import add_edge_terms


class NativeMechanismTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def fixture(self):
        model = KAN(width=[3, 2, 1], grid=3, k=2, seed=5, auto_save=False, save_act=False).double()
        with torch.no_grad():
            model.node_bias[-1].fill_(2.)
        frame = pd.DataFrame(dict(Z=list(range(35, 57))*2, A=list(range(115, 137))*2,
                                  E=[0.]*22+[1.]*22, split=['train']*44, Yield_ref=[1.]*44))
        frame['N'] = frame.A-frame.Z
        scalers = {'Y': MinMaxScaler().fit(np.array([[0.], [10.]]))}
        for name, values in [('Z', [30., 60.]), ('A', [110., 145.]), ('E', [0., 1.])]:
            scalers[f'standard_{name}'] = MinMaxScaler(feature_range=(-1, 1)).fit(np.array(values).reshape(-1, 1))
        adapter = SimpleNamespace(model=model, dtype=torch.float64, device=torch.device('cpu'),
                                  scalers=scalers, target_key='Y', power=1., space='raw', clip_min=0.,
                                  features=['Z_norm', 'A_norm', 'E_norm'])
        adapter.encode = lambda f: np.column_stack([scalers[f'standard_{c}'].transform(f[[c]].to_numpy()).ravel() for c in ['Z', 'A', 'E']])
        return adapter, frame

    def test_mask_gradient_matches_native_attenuation_and_restores_flags(self):
        a, f = self.fixture()
        flags = [layer.mask.requires_grad for layer in a.model.act_fun]
        sensitivity = mask_sensitivities(a, f)
        actual = sensitivity[(sensitivity.layer==0)&(sensitivity.input==0)&(sensitivity.output==0)&
                             (sensitivity.metric=='charge_odd_even')&(sensitivity.E==0)].derivative.item()
        def value():
            output = a.model(torch.tensor(a.encode(f), dtype=a.dtype))[:, 0]
            return float(objective_tensors(f, physical_torch(a, output))[('charge_odd_even', 0)].detach())
        before = value()
        with masked_edges(a.model, [(0, 0, 0)], dose=1e-5):
            difference = (value()-before)/1e-5
        self.assertAlmostEqual(actual, difference, places=6)
        self.assertEqual(flags, [layer.mask.requires_grad for layer in a.model.act_fun])
        self.assertEqual(value(), before)

    def test_uniform_rescaling_changes_total_not_shape(self):
        _, f = self.fixture()
        f = f.reset_index(drop=True)
        y = np.linspace(.1, 2., len(f))
        d = descriptors(f, y).merge(descriptors(f, .7*y), on=['metric', 'E'], suffixes=('_a', '_b'))
        shape = d[~d.metric.isin(['log_total', 'total_yield', 'total_over_reference'])]
        np.testing.assert_allclose(shape.value_a, shape.value_b, atol=1e-12)
        log = d[d.metric=='log_total']
        np.testing.assert_allclose(log.value_b-log.value_a, np.log(.7), atol=1e-12)
        self.assertFalse(d.metric.str.contains('odd_even_N').any())

    def test_native_curve_is_the_actual_combined_edge(self):
        a, f = self.fixture()
        acts, edges, _ = capture(a, f)
        grid, values = native_curve(a, acts, (1, 0, 0), n=31)
        inputs = np.tile(acts[1][0], (31, 1)); inputs[:, 0] = grid
        with torch.no_grad():
            expected = a.model.act_fun[1](torch.tensor(inputs, dtype=a.dtype))[2][:, 0, 0]
        np.testing.assert_allclose(values, expected.numpy(), atol=1e-12)
        self.assertFalse(a.model.save_act)

    def test_composed_path_includes_both_node_affines(self):
        a, f = self.fixture()
        with torch.no_grad():
            a.model.node_scale[0][0] = 1.7
            a.model.node_bias[0][0] = -.2
            a.model.subnode_scale[0][0] = .8
            a.model.subnode_bias[0][0] = .3
        spec = lambda c: dict(kind='polynomial', degree=1, center=0., scale=1., parameters=[], coefficients=c)
        specs = {(0, 0, 0):spec([.1, .2]), (0, 1, 0):spec([.2, -.1]),
                 (0, 2, 0):spec([-.3, .4]), (1, 0, 0):spec([.5, 1.2])}
        record = module_expression(a, (1, 0, 0), specs)
        self.assertEqual(len(record['edges']), 4)
        with replace_edges(a.model, specs):
            acts, edges, _ = capture(a, f)
        x = a.encode(f)
        h = 1.7*(.8*sum(evaluate(specs[(0, i, 0)], x[:, i]) for i in range(3))+.3)-.2
        np.testing.assert_allclose(acts[1][:, 0], h, atol=1e-12)
        np.testing.assert_allclose(edges[1][:, 0, 0], .5+1.2*h, atol=1e-12)

    def test_component_edit_removes_only_selected_native_term(self):
        spec = dict(kind='harmonic_gaussian', degree=1, center=0., scale=1., parameters=[3., .2, .5], coefficients=[1., .2, .5, .8, .9])
        self.assertEqual(dict(components(spec)), {'constant':[0], 'harmonic':[2,3], 'gaussian':[4]})

    def test_native_addition_retains_residual_and_restores_on_exception(self):
        model=KAN(width=[1,1],grid=4,k=3,seed=4,auto_save=False,save_act=False).double()
        x=torch.linspace(-.8,.8,30,dtype=torch.float64).reshape(-1,1)
        original=model(x).detach().clone()
        state={k:v.clone() for k,v in model.state_dict().items()}
        spec=dict(kind='harmonic',degree=0,center=0.,scale=1.,parameters=[4.],coefficients=[0.,.02,.01])
        with self.assertRaisesRegex(RuntimeError,'intentional'):
            with add_edge_terms(model,{(0,0,0):spec}):
                expected=original[:,0].numpy()+evaluate(spec,x[:,0].numpy())
                np.testing.assert_allclose(model(x)[:,0].detach().numpy(),expected,atol=1e-12)
                raise RuntimeError('intentional')
        self.assertTrue(all(torch.equal(v,model.state_dict()[k]) for k,v in state.items()))
        torch.testing.assert_close(model(x),original,atol=0,rtol=0)

    def test_native_addition_updates_captured_full_edge_consistently(self):
        a,f=self.fixture();acts,edges,_=capture(a,f)
        spec=dict(kind='polynomial',degree=0,center=0.,scale=1.,parameters=[],coefficients=[.03])
        with add_edge_terms(a.model,{(1,0,0):spec}):
            changed_acts,changed_edges,_=capture(a,f)
        np.testing.assert_allclose(changed_edges[1][:,0,0],edges[1][:,0,0]+.03,atol=1e-12)
        np.testing.assert_allclose(changed_acts[2],acts[2]+.03,atol=1e-12)


if __name__ == '__main__':
    unittest.main()
