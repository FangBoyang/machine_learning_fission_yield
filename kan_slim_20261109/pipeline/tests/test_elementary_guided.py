from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from interpretability.elementary_guided import ElementaryNet,PointObjective,projector,tensor,fit


class ElementaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_unconstrained_forward_has_no_hard_mirror_or_parity_cutoff(self):
        for activation in ['relu','tanh']:
            model=ElementaryNet(activation=activation)
            x=tensor([[33,14],[59,14],[34,14],[35,14],[36,14]])
            y=model(x)
            self.assertTrue(bool(torch.all(y>0)))
            self.assertGreater(float(abs(y[0]-y[1]).detach()),1e-6)
            # It is a learned general function at high E, not a parity-gated graph.
            grad=torch.autograd.grad(y.sum(),tuple(model.parameters()))
            self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grad))
            self.assertEqual(sum(p.numel() for p in model.parameters()),1057)

    def test_validation_labels_do_not_set_point_loss_or_output_scale(self):
        f=pd.DataFrame(dict(Z=[32,33,34,35],E=[0.,0.,14.,14.],Yield=[1.,2.,3.,4.]))
        mask=np.array([1,1,0,0],bool);g=f.copy();g.loc[~mask,'Yield']=1e8
        a,b=PointObjective(f,mask),PointObjective(g,mask)
        self.assertEqual(a.scale,b.scale)
        model=ElementaryNet(scale=a.scale)
        torch.testing.assert_close(a(model),b(model),atol=0,rtol=0)

    def test_formula_shape_projection_allows_free_recalibration(self):
        x=np.linspace(-1,1,29);f=np.exp(x)+x*x
        p=projector(f,x);v=7-3*x-2*f
        np.testing.assert_allclose(p@v,v,atol=1e-12,rtol=0)
        self.assertGreater(np.mean((x**5-p@(x**5))**2),1e-5)

    def test_activation_pairs_start_from_identical_parameters(self):
        relu,tanh=ElementaryNet('relu'),ElementaryNet('tanh')
        self.assertEqual(set(relu.state_dict()),set(tanh.state_dict()))
        for k,v in relu.state_dict().items():torch.testing.assert_close(v,tanh.state_dict()[k],atol=0,rtol=0)

    def test_full_data_fit_uses_training_objective_without_validation(self):
        f=pd.DataFrame(dict(Z=[32,33,34,35],E=[0.,0.,14.,14.],Yield=[1.,2.,3.,4.]))
        model=ElementaryNet('tanh',widths=(4,2),scale=4.)
        self.assertEqual(sum(p.numel() for p in model.parameters()),57)
        mask=np.ones(len(f),bool)
        info,history,_=fit(model,f,mask,steps=25,lbfgs=2)
        self.assertFalse(any('validation_rmse' in row for row in history))
        self.assertNotIn('validation_rmse',info)
        self.assertEqual(info['selected_objective'],min(row['objective'] for row in history))
        self.assertAlmostEqual(float(PointObjective(f,mask)(model).detach()),info['selected_objective'],places=13)
        changed=f.copy();changed.loc[3,'Yield']=40.
        self.assertNotEqual(float(PointObjective(changed,mask)(model).detach()),info['selected_objective'])

    def test_full_data_fit_rejects_excluded_rows(self):
        f=pd.DataFrame(dict(Z=[32,33],E=[0.,14.],Yield=[1.,2.]))
        with self.assertRaisesRegex(ValueError,'every target row'):
            fit(ElementaryNet(widths=(4,2)),f,np.array([True,False]),steps=0,lbfgs=0)


if __name__=='__main__':unittest.main()
