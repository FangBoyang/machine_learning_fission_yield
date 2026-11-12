from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from interpretability.local_symbolic import coordinate_windows


class LocalWindowTests(unittest.TestCase):
    def test_fixed_windows_cover_endpoints_without_filling_missing_coordinates(self):
        x = np.array([i for i in range(23, 72) if i != 40])
        windows = coordinate_windows(x)
        self.assertEqual(windows, [(23, 47), (35, 59), (47, 71)])
        self.assertTrue(all(any(lo <= v <= hi for lo, hi in windows) for v in x))
        np.testing.assert_array_equal(x, [i for i in range(23, 72) if i != 40])

    def test_windows_do_not_depend_on_input_order(self):
        x = np.arange(36, 114)
        self.assertEqual(coordinate_windows(x), coordinate_windows(x[::-1]))
        with self.assertRaises(ValueError):
            coordinate_windows(x, width=10)


if __name__ == '__main__':
    unittest.main()
