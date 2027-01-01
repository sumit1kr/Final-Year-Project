"""Synthetic regression tests for Experiment 5B Phase 2 runner (zero scientific training)."""
from __future__ import annotations

import json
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

from experiments.stage1_exp5b_phase2_train import (
    build_model,
    build_transition_grid,
    derivative_metrics,
    main,
    phys_jacobian_ad,
    phys_jacobian_fd,
    phys_rhs_np,
    write_strict_json,
)


class TestExp5BPhase2(unittest.TestCase):
    def test_architecture_and_exact_param_count(self):
        m1 = build_model(seed=42, dtype=torch.float32)
        m2 = build_model(seed=42, dtype=torch.float32)
        n_params = sum(p.numel() for p in m1.parameters() if p.requires_grad)
        self.assertEqual(n_params, 4482)
        self.assertEqual(m1.state_dim, 2)
        self.assertEqual(m1.hidden_dim, 64)
        self.assertEqual(m1.num_layers, 2)
        self.assertEqual(m1.activation, "softplus")
        # Identical seed yields identical weights
        for (k1, v1), (k2, v2) in zip(m1.state_dict().items(), m2.state_dict().items()):
            self.assertEqual(k1, k2)
            torch.testing.assert_close(v1, v2)

    def test_physical_jacobian_ad_matches_fd(self):
        m = build_model(seed=42, dtype=torch.float64).eval()
        xm = np.array([0.2, -1.5], dtype=np.float64)
        xs = np.array([1.4, 25.0], dtype=np.float64)
        ym = np.array([-0.5, 3.0], dtype=np.float64)
        ys = np.array([18.0, 450.0], dtype=np.float64)
        y = np.array([0.7, 12.3], dtype=np.float64)
        j_ad = phys_jacobian_ad(m, y, xm, xs, ym, ys)
        j_fd = phys_jacobian_fd(m, y, xm, xs, ym, ys, eps=1e-6)
        rel_err = np.linalg.norm(j_ad - j_fd) / max(np.linalg.norm(j_ad), 1e-12)
        self.assertLess(rel_err, 1e-6)
        out = phys_rhs_np(m, y, xm, xs, ym, ys)
        self.assertEqual(out.shape, (2,))
        self.assertTrue(np.all(np.isfinite(out)))

    def test_transition_grid_refines_both_analytical_and_learned(self):
        def sol_a(t):
            t = np.asarray(t, dtype=np.float64)
            return np.vstack([np.sin(t), 100.0 * np.exp(-((t - 2.0) / 0.05) ** 2)])

        def sol_l(t):
            t = np.asarray(t, dtype=np.float64)
            return np.vstack([np.sin(t), 100.0 * np.exp(-((t - 7.0) / 0.05) ** 2)])

        g1 = build_transition_grid(10.0, sol_a, sol_l, mu=100.0, level=1)
        g2 = build_transition_grid(10.0, sol_a, sol_l, mu=100.0, level=2)
        self.assertGreater(len(g2), len(g1))
        # Both transition windows must be densely sampled
        self.assertGreater(int(np.sum((g1 >= 1.8) & (g1 <= 2.2))), 100)
        self.assertGreater(int(np.sum((g1 >= 6.8) & (g1 <= 7.2))), 100)

    def test_derivative_metrics_component_vs_pooled(self):
        # Component x terrible, component v huge and accurate -> pooled masks x failure!
        y_true = np.column_stack([np.linspace(-1, 1, 100), np.linspace(-1000, 1000, 100)])
        y_pred = np.column_stack([np.zeros(100), y_true[:, 1]])
        m = derivative_metrics(y_true, y_pred)
        self.assertAlmostEqual(m["r2_x"], 0.0, places=6)
        self.assertAlmostEqual(m["r2_v"], 1.0, places=6)
        self.assertGreater(m["r2_pooled_diagnostic"], 0.999)

    def test_strict_json_converts_nonfinite_to_null(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "strict.json"
            write_strict_json(p, {"a": float("nan"), "b": float("inf"), "c": 1.25})
            raw = p.read_text(encoding="utf-8")
            obj = json.loads(raw)
            self.assertIsNone(obj["a"])
            self.assertIsNone(obj["b"])
            self.assertEqual(obj["c"], 1.25)

    def test_dry_run_guard_and_overwrite_protection(self):
        self.assertEqual(main(["--dry-run"]), 0)
        self.assertEqual(main(["--execute"]), 2)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "keep.txt").write_text("existing", encoding="utf-8")
            with mock.patch.dict(os.environ, {"CONFIRM_EXP5B_TRAIN": "1"}):
                self.assertEqual(main(["--execute", "--output-dir", str(p)]), 2)


if __name__ == "__main__":
    unittest.main()
