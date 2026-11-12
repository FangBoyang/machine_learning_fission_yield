from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from interpretability.shared_support import shared_scores


class SharedSupportTests(unittest.TestCase):
    def fixture(self):
        pairs=[]; store={}
        for seed in [1,2]:
            arms=[]
            for arm in ['scratch','transfer']:
                name=f'{arm}{seed}'
                arms.append(dict(model_id=name,family='v',seed=seed,arm='full_transfer',jendl_fraction=1.))
                store[name]=pd.DataFrame(dict(dataset=['target']*3,source=['JENDL']*3,split_id=['same']*3,
                    support_scope=['by_split']*3,split=['val']*3,prediction_column=['Yield_post']*3,
                    metric=['D3_rmse']*3,unit_id=['a','b','c'],reference=[0.,0.,0.],
                    error=[1.,2.,100.],valid=[True,True,True]))
            pairs.append(dict(left=arms[0],right=arms[1],comparison='transfer_vs_scratch'))
        return pairs,store

    def test_every_seed_uses_full_cohort_intersection(self):
        pairs,store=self.fixture()
        store['scratch2'].loc[2,'valid']=False
        store['transfer1'].loc[0,'error']=0.
        result,support=shared_scores(pairs,store)
        self.assertTrue(result.n_common.eq(2).all())
        self.assertEqual(result.common_support_hash.nunique(),1)
        self.assertAlmostEqual(result.iloc[0].left_value,np.sqrt(2.5))
        self.assertAlmostEqual(result.iloc[0].right_value,np.sqrt(2.))
        self.assertEqual(support.loc[support.unit_id.eq('c'),'n_models_valid'].item(),3)

    def test_missing_unit_and_empty_shared_support_are_not_zero_error(self):
        pairs,store=self.fixture()
        store['scratch2']=store['scratch2'].iloc[:0]
        result,support=shared_scores(pairs,store)
        self.assertTrue(result.n_common.eq(0).all())
        self.assertTrue(result.delta_right_minus_left.isna().all())
        self.assertFalse(support.shared_valid.any())

    def test_reference_mismatch_is_rejected_even_if_prediction_is_invalid(self):
        pairs,store=self.fixture()
        store['scratch2'].loc[2,['reference','valid']]=[8.,False]
        with self.assertRaisesRegex(ValueError,'reference'):
            shared_scores(pairs,store)

    def test_duplicate_model_unit_is_rejected(self):
        pairs,store=self.fixture()
        store['scratch2']=pd.concat([store['scratch2'],store['scratch2'].iloc[[0]]])
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            shared_scores(pairs,store)

    def test_missing_first_model_does_not_hide_other_reference_disagreement(self):
        pairs,store=self.fixture()
        store['scratch1']=store['scratch1'].iloc[1:]
        store['transfer1'].loc[0,'reference']=5.
        with self.assertRaisesRegex(ValueError,'reference'):
            shared_scores(pairs,store)


if __name__=='__main__':
    unittest.main()
