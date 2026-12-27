"""Regression tests for Phase 2 surrogate validation and loss-key naming.

Run with:
    python -B -m unittest tests/test_validation_logic.py

No model training, checkpoints, or ODE integrations are executed by these tests.
"""

import ast
import math
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = ROOT / "experiments" / "phase2_train_surrogates.py"


def _load_tier1_helper():
    """Extract evaluate_tier1_derivative_r2 without importing torch or running scripts."""
    source = TRAIN_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(TRAIN_SCRIPT))
    func_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "evaluate_tier1_derivative_r2"
    )
    mod = ast.Module(body=[func_node], type_ignores=[])
    namespace = {"np": np}
    exec(compile(mod, str(TRAIN_SCRIPT), "exec"), namespace)
    return namespace["evaluate_tier1_derivative_r2"]


class TestTier1ValidationLogic(unittest.TestCase):
    def setUp(self):
        self.evaluate = _load_tier1_helper()

    def test_all_components_pass(self):
        true_dy = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])
        pred_dy = true_dy + np.array([[0.01, -0.01], [-0.01, 0.01], [0.01, -0.01], [-0.01, 0.01]])
        pooled_r2, per_comp_r2, passed = self.evaluate(true_dy, pred_dy, threshold=0.95)
        self.assertTrue(passed)
        self.assertGreaterEqual(pooled_r2, 0.95)
        self.assertTrue(all(c >= 0.95 for c in per_comp_r2))

    def test_high_variance_component_cannot_mask_poor_component(self):
        rng = np.random.default_rng(0)
        c0 = np.linspace(-100.0, 100.0, 50)
        c1 = np.linspace(-1.0, 1.0, 50)
        true_dy = np.column_stack([c0, c1])
        pred_dy = np.column_stack([c0, c1 + rng.normal(0.0, 0.5, size=50)])

        pooled_r2, per_comp_r2, passed = self.evaluate(true_dy, pred_dy, threshold=0.95)
        self.assertGreaterEqual(pooled_r2, 0.95)
        self.assertGreaterEqual(per_comp_r2[0], 0.95)
        self.assertLess(per_comp_r2[1], 0.95)
        self.assertFalse(passed)

    def test_constant_target_exact_match_passes(self):
        true_dy = np.array([[0.0, 2.0], [1.0, 2.0], [2.0, 2.0], [3.0, 2.0]])
        pred_dy = true_dy.copy()
        _, per_comp_r2, passed = self.evaluate(true_dy, pred_dy, threshold=0.95)
        self.assertTrue(passed)
        self.assertEqual(per_comp_r2[1], 1.0)

    def test_constant_target_wrong_prediction_fails(self):
        true_dy = np.array([[0.0, 2.0], [1.0, 2.0], [2.0, 2.0], [3.0, 2.0]])
        pred_dy = np.array([[0.0, 2.5], [1.0, 2.5], [2.0, 2.5], [3.0, 2.5]])
        _, per_comp_r2, passed = self.evaluate(true_dy, pred_dy, threshold=0.95)
        self.assertFalse(passed)
        self.assertEqual(per_comp_r2[1], 0.0)

    def test_nan_and_inf_fail_cleanly(self):
        true_dy = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]])
        pred_nan = true_dy.copy()
        pred_nan[0, 1] = np.nan
        pooled, per_comp, passed = self.evaluate(true_dy, pred_nan)
        self.assertFalse(passed)
        self.assertTrue(math.isnan(pooled))
        self.assertTrue(all(math.isnan(x) for x in per_comp))

        pred_inf = true_dy.copy()
        pred_inf[1, 0] = np.inf
        _, _, passed_inf = self.evaluate(true_dy, pred_inf)
        self.assertFalse(passed_inf)

    def test_invalid_shapes_raise(self):
        with self.assertRaises(ValueError):
            self.evaluate(np.zeros((5, 2)), np.zeros((5, 3)))
        with self.assertRaises(ValueError):
            self.evaluate(np.zeros((5,)), np.zeros((5,)))
        with self.assertRaises(ValueError):
            self.evaluate(np.zeros((0, 2)), np.zeros((0, 2)))


class TestLossKeyNaming(unittest.TestCase):
    def test_no_misleading_best_val_loss_key(self):
        source = TRAIN_SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn('"best_val_loss"', source)
        self.assertIn('"best_train_loss"', source)


if __name__ == "__main__":
    unittest.main()
