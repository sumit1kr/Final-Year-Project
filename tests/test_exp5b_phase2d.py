"""Synthetic regression tests for Experiment 5B Phase 2D structural diagnostics."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.systems import VanDerPol
from experiments.stage1_exp5b_phase2_train import build_model
from experiments.stage1_exp5b_phase2d_structural import classify_stability, main, make_variant_callables


class TestExp5BPhase2D(unittest.TestCase):
    def test_variant_identities_and_jacobians(self):
        vdp = VanDerPol(mu=10.0)
        m = build_model(seed=42, dtype=torch.float64).eval()
        xm, xs = np.array([0.1, -0.5]), np.array([1.2, 10.0])
        ym, ys = np.array([-0.2, 1.0]), np.array([5.0, 100.0])
        y = np.array([1.3, 4.7], dtype=np.float64)

        r0, j0 = make_variant_callables("V0", vdp, m, xm, xs, ym, ys)
        r1, j1 = make_variant_callables("V1", vdp, m, xm, xs, ym, ys)
        r2, j2 = make_variant_callables("V2", vdp, m, xm, xs, ym, ys)
        r3, j3 = make_variant_callables("V3", vdp, m, xm, xs, ym, ys)

        # V2 exact kinematic identity: dx/dt == v, J[0] == [0, 1]
        self.assertAlmostEqual(r2(0.0, y)[0], y[1], places=12)
        self.assertAlmostEqual(r2(0.0, y)[1], r1(0.0, y)[1], places=12)
        np.testing.assert_allclose(j2(0.0, y)[0], [0.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(j2(0.0, y)[1], j1(0.0, y)[1], atol=1e-12)

        # V3 exact analytical acceleration: dv/dt == f2_ana, J[1] == J_ana[1]
        self.assertAlmostEqual(r3(0.0, y)[0], r1(0.0, y)[0], places=12)
        self.assertAlmostEqual(r3(0.0, y)[1], r0(0.0, y)[1], places=12)
        np.testing.assert_allclose(j3(0.0, y)[0], j1(0.0, y)[0], atol=1e-12)
        np.testing.assert_allclose(j3(0.0, y)[1], j0(0.0, y)[1], atol=1e-12)

    def test_stability_classification(self):
        self.assertEqual(classify_stability(np.array([-1.0, -50.0])), "STABLE_NODE")
        self.assertEqual(classify_stability(np.array([-1.0 + 2j, -1.0 - 2j])), "STABLE_FOCUS")
        self.assertEqual(classify_stability(np.array([1.0, 50.0])), "UNSTABLE_NODE")
        self.assertEqual(classify_stability(np.array([-1.0, 2.0])), "SADDLE")

    def test_dry_run_and_overwrite_protection(self):
        self.assertEqual(main(["--dry-run"]), 0)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "existing.txt").write_text("keep", encoding="utf-8")
            self.assertEqual(main(["--output-dir", str(p)]), 2)


if __name__ == "__main__":
    unittest.main()
