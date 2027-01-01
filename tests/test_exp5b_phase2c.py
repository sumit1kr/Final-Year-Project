"""Synthetic regression tests for Experiment 5B Phase 2C ablation runner."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.stage1_exp5b_phase2c_ablation import compute_region_rms_scales, main


class TestExp5BPhase2C(unittest.TestCase):
    def test_region_rms_scales_and_epsilon_floor(self):
        rng = np.random.default_rng(7)
        ty = np.vstack([
            rng.normal(scale=[0.1, 0.5], size=(50, 2)),
            rng.normal(scale=[10.0, 100.0], size=(50, 2)),
        ])
        tc = np.array(["slow"] * 50 + ["trans_pos"] * 50)
        scales, eps = compute_region_rms_scales(ty, tc)
        self.assertGreater(scales["trans_pos"][1], scales["slow"][1])
        self.assertTrue(np.all(eps > 0.0))
        self.assertIn("off_traj", scales)  # falls back gracefully if absent

    def test_dry_run_guard_and_overwrite_protection(self):
        self.assertEqual(main(["--dry-run"]), 0)
        self.assertEqual(main(["--execute"]), 2)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "keep.txt").write_text("existing", encoding="utf-8")
            with mock.patch.dict(os.environ, {"CONFIRM_EXP5B_PHASE2C": "1"}):
                self.assertEqual(main(["--execute", "--output-dir", str(p)]), 2)


if __name__ == "__main__":
    unittest.main()
