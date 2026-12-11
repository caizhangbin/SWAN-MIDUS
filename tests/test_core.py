"""Unit smoke tests for numerical helper functions, no restricted data needed."""
import importlib.util
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def load(filename):
    spec = importlib.util.spec_from_file_location(filename.replace('.py',''),ROOT/'code'/filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod

class StatsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.validation = load('statistical_validation.py')
        cls.harmonization = load('cross_cohort_harmonization.py')

    def test_bh_q_values(self):
        got = self.validation.bh([.01,.04,.03,np.nan])
        np.testing.assert_allclose(got[:3],[.03,.04,.04])
        self.assertTrue(np.isnan(got[3]))

    def test_fisher_ci(self):
        low,high = self.validation.approximated_ci([0.30,0.0],[100,100])
        self.assertLess(low[0],.30)
        self.assertGreater(high[0],.30)
        self.assertLess(low[1],0)
        self.assertGreater(high[1],0)

    def test_within_person_does_not_receive_fisher_ci(self):
        low,high = self.validation.approximated_ci([.5],[3])
        self.assertTrue(np.isnan(low[0]))
        self.assertTrue(np.isnan(high[0]))

    def test_numpy_scalar_json_fix(self):
        value={'n':np.int64(7),'r':np.float64(.5)}
        encoded=json.dumps(value,default=self.harmonization.json_numpy_scalar)
        self.assertEqual(json.loads(encoded),{'n':7,'r':.5})

if __name__=='__main__':unittest.main()
