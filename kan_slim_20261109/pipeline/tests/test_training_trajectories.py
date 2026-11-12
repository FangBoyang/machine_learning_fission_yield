from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from interpretability.training_trajectories import selected_history, budget_pair


class TrainingTrajectoryTests(unittest.TestCase):
    def test_selection_reproduces_min_delta_not_unconditional_minimum(self):
        loss, epoch = selected_history([1., .9, .895, .85, .86], .01)
        np.testing.assert_allclose(loss, [1., .9, .9, .85, .85])
        np.testing.assert_array_equal(epoch, [1, 2, 2, 4, 4])

    def test_stopped_history_is_marked_carried_not_fabricated_updates(self):
        rows = budget_pair([1., .8, .7], [.5, .4], [1, 2, 10])
        self.assertEqual(rows[-1]['scratch_updates'], 3)
        self.assertEqual(rows[-1]['transfer_updates'], 2)
        self.assertTrue(rows[-1]['transfer_stopped_best_carried'])
        self.assertFalse(rows[1]['transfer_stopped_best_carried'])
        self.assertAlmostEqual(rows[-1]['transfer_minus_scratch'], -.3)

    def test_nonfinite_history_is_rejected(self):
        with self.assertRaises(ValueError):
            selected_history([1., np.nan], .01)


if __name__ == '__main__':
    unittest.main()
