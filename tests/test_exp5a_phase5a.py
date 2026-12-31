"""Regression tests for Experiment 5A Phase 5 Part A nested grid refinement."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.stage1_exp5a_phase5a_accuracy import check_two_consecutive_doublings
from experiments.stage1_exp5a_phase5a_refinement import build_nested_transition_grid


class TestExp5APhase5A(unittest.TestCase):
    def test_nested_transition_grid_exact_containment(self):
        act = np.array([False, True, False, True], dtype=bool)
        ult = np.array([False, False, False, True], dtype=bool)
        g1 = build_nested_transition_grid(0.0, 4.0, act, ult, mult=1)
        g2 = build_nested_transition_grid(0.0, 4.0, act, ult, mult=2)
        g4 = build_nested_transition_grid(0.0, 4.0, act, ult, mult=4)
        self.assertEqual(len(g2) - 1, 2 * (len(g1) - 1))
        self.assertEqual(len(g4) - 1, 2 * (len(g2) - 1))
        np.testing.assert_allclose(g1, g2[::2], atol=1e-14)
        np.testing.assert_allclose(g2, g4[::2], atol=1e-14)

    def test_two_consecutive_doublings_rule(self):
        ok, _ = check_two_consecutive_doublings([1.0, 0.5, 0.502, 0.503])
        self.assertTrue(ok)
        bad, _ = check_two_consecutive_doublings([1.0, 0.5, 0.52, 0.521])
        self.assertFalse(bad)


if __name__ == "__main__":
    unittest.main()
