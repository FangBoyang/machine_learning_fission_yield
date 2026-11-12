from pathlib import Path
import copy
import sys
import unittest
import tempfile
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from interpretability.control_validation import validate_pair_data, verify_snapshots


class ControlContractTests(unittest.TestCase):
    def setUp(self):
        self.data = dict(X_train=np.arange(12).reshape(6, 2), y_train=np.arange(6),
            X_val=np.arange(4).reshape(2, 2), y_val=np.arange(2), feature_names=['Z', 'A'],
            scalers={'scale':np.array([1., 2.])}, data_info={'split':{'train_indices':np.arange(6), 'val_indices':np.arange(6, 8)}})
        self.config = dict(model=dict(grid=15, seed=1), target={'power':.35},
                           train={'epochs':2000, 'lr':.001}, finetune={'init_from':'GEF', 'freeze':[]})
        self.control_config = copy.deepcopy(self.config)
        self.control_config['finetune']['init_from'] = None
        self.control_config['interpretability_control'] = dict(smoke_only=False, arm='scratch', jendl_fraction=1.)

    def test_exact_contract_and_execution_only_options(self):
        self.control_config['train'].update(num_threads=4, snapshot_epochs=[0, 1], resume=False)
        result = validate_pair_data(self.data, copy.deepcopy(self.data), self.config, self.control_config)
        self.assertEqual(result['n_train'], 6)

    def test_same_fraction_different_actual_rows_rejected(self):
        control = copy.deepcopy(self.data)
        control['data_info']['split']['train_indices'][0] = 100
        with self.assertRaisesRegex(ValueError, 'indices differ'):
            validate_pair_data(self.data, control, self.config, self.control_config)

    def test_scaler_or_budget_changes_rejected(self):
        control = copy.deepcopy(self.data)
        control['scalers']['scale'][0] = 2
        with self.assertRaisesRegex(ValueError, 'scaler state'):
            validate_pair_data(self.data, control, self.config, self.control_config)
        self.control_config['train']['epochs'] = 2
        with self.assertRaisesRegex(ValueError, 'budget'):
            validate_pair_data(self.data, self.data, self.config, self.control_config)


class SnapshotContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        (self.folder/'snapshots').mkdir()
        self.config = {'train': {'snapshot_epochs': [0, 1, 5]}}
        self.history = {'train_loss': [1., .8], 'val_loss': [1.1, .9], 'lr': [.01, .01]}
        self.shapes = {'weight': (2,)}
        for epoch in (0, 1):
            torch.save(dict(epoch=epoch, phase='adam', interrupted=False,
                snapshot_kind='completed_adam_epoch', config=self.config,
                model_state={'weight': torch.ones(2)},
                history={k:v[:epoch] for k,v in self.history.items()}), self.path(epoch))

    def path(self, epoch):
        return self.folder/'snapshots'/f'epoch_{epoch:06d}.pth'

    def verify(self):
        return verify_snapshots(self.folder, self.config, 2, self.shapes, self.history)

    def test_only_reached_budgets_and_initial_state_required(self):
        records = self.verify()
        self.assertEqual([r['epoch'] for r in records], [0, 1])
        self.assertTrue(all(len(r['sha256']) == 64 for r in records))
        self.path(0).unlink()
        with self.assertRaisesRegex(ValueError, 'missing='):
            self.verify()

    def test_nonfinite_model_rejected(self):
        snapshot = torch.load(self.path(1), weights_only=False)
        snapshot['model_state']['weight'][0] = float('nan')
        torch.save(snapshot, self.path(1))
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            self.verify()

    def test_epoch_and_history_must_match(self):
        snapshot = torch.load(self.path(1), weights_only=False)
        snapshot['epoch'] = 2
        torch.save(snapshot, self.path(1))
        with self.assertRaisesRegex(ValueError, 'epoch/phase'):
            self.verify()
        snapshot['epoch'] = 1
        snapshot['history']['val_loss'] = [42.]
        torch.save(snapshot, self.path(1))
        with self.assertRaisesRegex(ValueError, 'history differs'):
            self.verify()


if __name__ == '__main__':
    unittest.main()
