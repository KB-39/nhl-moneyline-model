import unittest
import sys
import os

# Ensure src/ can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))
from betting_math import american_to_prob, remove_vig, calculate_ev, calculate_kelly, evaluate_game

class TestBettingMath(unittest.TestCase):
    def test_american_to_prob(self):
        self.assertAlmostEqual(american_to_prob(-150), 0.6)
        self.assertAlmostEqual(american_to_prob(150), 0.4)

    def test_remove_vig(self):
        h_nv, a_nv = remove_vig(-150, 130) # implied: 0.6, 0.43478 -> total 1.03478
        self.assertAlmostEqual(h_nv + a_nv, 1.0)
        self.assertTrue(h_nv < 0.6) # Vig removal should lower the raw implied odds

    def test_ev(self):
        self.assertAlmostEqual(calculate_ev(0.5, 100), 0.0) # Fair coin at +100 = 0 EV
        self.assertTrue(calculate_ev(0.5, 150) > 0) # Fair coin at +150 = +EV

    def test_kelly(self):
        self.assertEqual(calculate_kelly(0.5, 100), 0.0) # No edge, no bet
        # 55% chance, +100 odds. Edge = 5%. Full Kelly = 10%. Quarter Kelly = 2.5%
        self.assertAlmostEqual(calculate_kelly(0.55, 100, 0.25), 0.025)

    def test_evaluate_game(self):
        # Book has standard -110/-110 vig. Model says 50/50. No edge -> PASS.
        res_pass = evaluate_game(0.5, -110, -110)
        self.assertEqual(res_pass["bet"], "PASS")
        self.assertEqual(res_pass["units"], 0.0)

        # Huge Home Edge. Model says 60% Home win. Market is +100 Home, -120 Away.
        res_home = evaluate_game(0.60, 100, -120)
        self.assertEqual(res_home["bet"], "PAPER_BET_HOME")
        self.assertTrue(res_home["units"] > 0.0)

if __name__ == '__main__':
    unittest.main()
