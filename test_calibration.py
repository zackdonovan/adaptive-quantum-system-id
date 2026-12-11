import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
from calibration import CALIBRATION, residual_radius, band, write_report
from quantum import LOW, HIGH

class Calibration(unittest.TestCase):
    def test_rank(self):
        self.assertEqual(residual_radius(range(200)),180)
        self.assertEqual(band(0,residual_radius([0]*8)),(LOW[0],HIGH[0]))
        with self.assertRaises(ValueError):
            residual_radius([np.nan])
    def test_split_before_computation(self):
        with self.assertRaisesRegex(ValueError,"overlap"):
            write_report(Path("."),[],[CALIBRATION.start],1)
    def test_center_and_clipping(self):
        lo, hi = band(.03,.1)
        self.assertAlmostEqual((lo+hi)/2,.03)
        self.assertAlmostEqual(hi-lo,.072)
        self.assertEqual(band(HIGH[0],.1)[1], HIGH[0])
