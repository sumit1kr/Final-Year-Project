"""Synthetic regression tests for Experiment 5B Phase 2E (E1 & E2 structured models)."""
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

from experiments.stage1_exp5b_phase2e_structured import (
    build_scalar_model,
    g_theta_np,
    main,
    structured_jacobian_ad,
    structured_jacobian_fd,
    structured_rhs_np,
)


class TestExp5BPhase2E(unittest.TestCase):
    def test_param_count_and_matched_init(self):
        m1 = build_scalar_model(seed=42)
        m2 = build_scalar_model(seed=42)
        self.assertEqual(sum(p.numel() for p in m1.parameters() if p.requires_grad), 4417)
        for (_, v1), (_, v2) in zip(m1.state_dict().items(), m2.state_dict().items()):
            torch.testing.assert_close(v1, v2)

    def test_e2_unique_origin_equilibrium_and_jacobian(self):
        m = build_scalar_model(seed=42, dtype=torch.float64).eval()
        xm, xs = np.array([0.1, -0.2]), np.array([1.3, 25.0])
        am, a_std, c_scale = 0.0, 100.0, 4.0
        # Exact equilibrium at (0, 0) for ANY finite network weights
        f0 = structured_rhs_np("E2", m, np.array([0.0, 0.0]), xm, xs, am, a_std, c_scale)
        np.testing.assert_allclose(f0, [0.0, 0.0], atol=1e-15)
        # Origin Jacobian: [[0, 1], [-1, g(0,0)]]
        j0 = structured_jacobian_ad("E2", m, np.array([0.0, 0.0]), xm, xs, am, a_std, c_scale)
        g0 = float(g_theta_np(m, np.array([0.0, 0.0]), xm, xs, c_scale))
        np.testing.assert_allclose(j0, [[0.0, 1.0], [-1.0, g0]], atol=1e-12)

    def test_e1_e2_ad_jacobian_matches_fd(self):
        m = build_scalar_model(seed=42, dtype=torch.float64).eval()
        xm, xs = np.array([0.1, -0.2]), np.array([1.3, 25.0])
        am, a_std, c_scale = 0.5, 100.0, 4.0
        y = np.array([1.1, 7.3], dtype=np.float64)
        for arm in ("E1", "E2"):
            ja = structured_jacobian_ad(arm, m, y, xm, xs, am, a_std, c_scale)
            jf = structured_jacobian_fd(arm, m, y, xm, xs, am, a_std, c_scale, eps=1e-6)
            rel = np.linalg.norm(ja - jf) / max(np.linalg.norm(ja), 1e-12)
            self.assertLess(rel, 1e-6)

    def test_dry_run_guard_and_overwrite_protection(self):
        self.assertEqual(main(["--dry-run"]), 0)
        self.assertEqual(main(["--execute"]), 2)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "keep.txt").write_text("existing", encoding="utf-8")
            with mock.patch.dict(os.environ, {"CONFIRM_EXP5B_PHASE2E": "1"}):
                self.assertEqual(main(["--execute", "--output-dir", str(p)]), 2)


if __name__ == "__main__":
    unittest.main()
