"""Synthetic regression tests for Experiment 5B Phase 2G (E3 & E2 Folded)."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.stage1_exp5b_phase2e_structured import build_scalar_model, g_theta_np
from experiments.stage1_exp5b_phase2g_e3 import (
    build_e3_model,
    e3_jacobian_ad,
    e3_jacobian_fd,
    e3_rhs_np,
    fold_e2_to_1d,
    g1d_np,
    main,
)


class TestExp5BPhase2G(unittest.TestCase):
    def test_e3_param_count_and_origin(self):
        m = build_e3_model(seed=42, dtype=torch.float64).eval()
        self.assertEqual(sum(p.numel() for p in m.parameters() if p.requires_grad), 4353)
        f0 = e3_rhs_np(m, np.array([0.0, 0.0]), 0.1, 1.2, 10.0)
        np.testing.assert_allclose(f0, [0.0, 0.0], atol=1e-15)
        j0 = e3_jacobian_ad(m, np.array([0.0, 0.0]), 0.1, 1.2, 10.0)
        g0 = float(g1d_np(m, 0.0, 0.1, 1.2, 10.0))
        np.testing.assert_allclose(j0, [[0.0, 1.0], [-1.0, g0]], atol=1e-12)

    def test_e2_fold_exact_equivalence(self):
        e2 = build_scalar_model(seed=42, dtype=torch.float64).eval()
        xm, xs = np.array([0.1, -0.5]), np.array([1.3, 25.0])
        f1d = fold_e2_to_1d(e2, float(xm[1]), float(xs[1]))
        x_pts = np.linspace(-2.5, 2.5, 25)
        g_e2 = g_theta_np(e2, np.column_stack([x_pts, np.zeros_like(x_pts)]), xm, xs, 15.0)
        g_1d = g1d_np(f1d, x_pts, float(xm[0]), float(xs[0]), 15.0)
        np.testing.assert_allclose(g_e2, g_1d, atol=1e-13)

    def test_e3_ad_jacobian_matches_fd(self):
        m = build_e3_model(seed=42, dtype=torch.float64).eval()
        y = np.array([1.4, 8.2])
        ja = e3_jacobian_ad(m, y, 0.1, 1.2, 10.0)
        jf = e3_jacobian_fd(m, y, 0.1, 1.2, 10.0)
        self.assertLess(np.linalg.norm(ja - jf) / max(np.linalg.norm(ja), 1e-12), 1e-6)

    def test_dry_run_guard_and_overwrite(self):
        self.assertEqual(main(["--dry-run"]), 0)
        self.assertEqual(main(["--execute"]), 2)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "keep.txt").write_text("existing", encoding="utf-8")
            with mock.patch.dict(os.environ, {"CONFIRM_EXP5B_PHASE2G": "1"}):
                self.assertEqual(main(["--execute", "--output-dir", str(p)]), 2)


if __name__ == "__main__":
    unittest.main()
