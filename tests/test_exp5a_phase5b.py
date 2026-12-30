"""Regression tests for Experiment 5A Phase 5 Part B calibration helpers."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.stage1_exp5a_phase5b_calibrate import RTOL_LADDER, TARGETS, jac_mode_of


class TestExp5APhase5B(unittest.TestCase):
    def test_jac_mode_encoding(self):
        self.assertEqual(jac_mode_of("Radau", True), "analytical")
        self.assertEqual(jac_mode_of("Radau", False), "finite_diff")
        self.assertEqual(jac_mode_of("BDF", True), "analytical")
        self.assertEqual(jac_mode_of("BDF", False), "finite_diff")
        self.assertEqual(jac_mode_of("RK45", False), "none")
        self.assertEqual(jac_mode_of("DOP853", False), "none")

    def test_ladder_and_target_counts(self):
        self.assertEqual(len(RTOL_LADDER), 12)
        self.assertEqual(len(TARGETS), 5)
        self.assertEqual(4 * 6 * len(RTOL_LADDER), 288)


if __name__ == "__main__":
    unittest.main()
