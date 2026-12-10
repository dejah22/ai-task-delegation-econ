import unittest
from decision_engine import evaluate
class EconomicsTests(unittest.TestCase):
    def test_baseline(self):
        r=evaluate(100,5,25,.75,1,500)
        self.assertAlmostEqual(r['expected_cost'],55)
        self.assertAlmostEqual(r['break_even_probability'],.3)
    def test_imperfect(self):
        self.assertAlmostEqual(evaluate(100,5,25,.75,.9,500)['expected_cost'],65)
    def test_margin(self):
        self.assertAlmostEqual(evaluate(100,5,25,.75,1,500,.1)['expected_cost'],65)
    def test_zero_failure_cost(self):
        self.assertIsNone(evaluate(100,5,25,.75,0,0)['break_even_probability'])
    def test_invalid(self):
        with self.assertRaises(ValueError): evaluate(100,5,25,1.1,1,500)
if __name__=='__main__':unittest.main()
