"""Lightweight correctness tests for Stage 1 Experiment 3A implementation.

Run with:
    python -B -m unittest -v tests/test_exp3a_correctness.py

Uses minimal synthetic inputs only — no real model training and no scientific benchmarks.
"""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import experiments.stage1_exp3a_runner as runner
import experiments.stage1_exp3a_train as trainer
from models.neural_ode import NeuralODE


ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_LV_SHA256 = "45beee209a40699ad196103d35396f3913154b8902b3954194d3048d147d5bcf"


class TestExp3AArchitectureAndParams(unittest.TestCase):
    def test_exact_parameter_counts(self):
        for width, expected in trainer.EXPECTED_PARAMS.items():
            model = trainer.build_lv_model(width, seed=42)
            actual = sum(p.numel() for p in model.parameters())
            self.assertEqual(actual, expected)
            self.assertEqual(model.hidden_dim, width)
            self.assertEqual(model.num_layers, 2)
            self.assertEqual(model.activation, "softplus")

    def test_same_seed_reproducible_init(self):
        m1 = trainer.build_lv_model(16, seed=123)
        m2 = trainer.build_lv_model(16, seed=123)
        for p1, p2 in zip(m1.parameters(), m2.parameters()):
            self.assertTrue(torch.equal(p1, p2))


class TestExp3ADatasetSplit(unittest.TestCase):
    def test_split_70_15_15_no_leakage_and_deterministic(self):
        d1 = trainer.build_shared_lv_dataset(num_traj_pts=40, num_lhs_pts=60, dataset_seed=42)
        d2 = trainer.build_shared_lv_dataset(num_traj_pts=40, num_lhs_pts=60, dataset_seed=42)
        self.assertEqual(d1["metadata"]["n_train"], 70)
        self.assertEqual(d1["metadata"]["n_val"], 15)
        self.assertEqual(d1["metadata"]["n_test"], 15)
        self.assertEqual(
            d1["metadata"]["split_indices_sha256"],
            d2["metadata"]["split_indices_sha256"],
        )
        s_tr = set(d1["train_idx"].tolist())
        s_va = set(d1["val_idx"].tolist())
        s_te = set(d1["test_idx"].tolist())
        self.assertFalse(s_tr & s_va)
        self.assertFalse(s_tr & s_te)
        self.assertFalse(s_va & s_te)


class TestExp3ASolverAndGrid(unittest.TestCase):
    def test_rk4_grid_and_expected_nfe(self):
        grid = runner.compute_rk4_grid_info()
        self.assertEqual(grid["internal_steps"], 200)
        self.assertEqual(grid["expected_nfe"], 800)
        self.assertEqual(grid["output_points"], 150)

    def test_solver_specs(self):
        p1 = runner.make_solver_spec("part1_rk4")
        p2 = runner.make_solver_spec("part2_dopri5")
        self.assertEqual(p1["solver_name"], "rk4")
        self.assertEqual(p1["options"], {"step_size": 0.075})
        self.assertEqual(p1["expected_nfe"], 800)
        self.assertEqual(p2["solver_name"], "dopri5")
        self.assertEqual(p2["rtol"], 1e-5)
        self.assertEqual(p2["atol"], 1e-7)
        with self.assertRaises(ValueError):
            runner.make_solver_spec("unknown")

    def test_nfe_counter_tiny_rk4(self):
        # Minimal 2-step synthetic ODE check (not a benchmark).
        model = trainer.build_lv_model(16, seed=42)
        node = NeuralODE(model, solver="rk4")
        y0 = torch.tensor([1.0, 0.5], dtype=torch.float32)
        t = torch.tensor([0.0, 0.2], dtype=torch.float32)
        with torch.inference_mode():
            _ = node(y0, t, options={"step_size": 0.1})
        self.assertEqual(node.nfe, 8)  # 2 steps * 4 stages

    def test_randomized_schedule_deterministic(self):
        items = [{"id": i} for i in range(10)]
        s1 = runner.build_randomized_schedule(items, seed=42)
        s2 = runner.build_randomized_schedule(items, seed=42)
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, items)


class TestExp3AMetricsAndSchema(unittest.TestCase):
    def test_summary_and_csv_schema(self):
        raw_ms = [10.0 + 0.1 * i for i in range(15)]
        raw_nfes = [800] * 15
        stats = runner.summarize_runtimes(raw_ms, raw_nfes, tf_us=5.0)
        self.assertAlmostEqual(stats["nfe_median"], 800.0)
        self.assertAlmostEqual(stats["t_net_hat_ms"], 4.0)
        self.assertIn("t_residual_raw_ms_est", stats)
        self.assertIn("t_residual_clipped_ms_est", stats)

        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "out.csv"
            runner.write_summary_csv(
                [
                    {
                        "config_id": "test",
                        "source_group": "exp3a_fresh",
                        "part": "part1_rk4",
                        "solver_name": "rk4",
                        "width": 16,
                        "depth": 2,
                        "num_params": 354,
                        "training_seed": 42,
                        "status": "SUCCESS",
                        **stats,
                    }
                ],
                csv_path,
            )
            header = csv_path.read_text(encoding="utf-8").splitlines()[0]
            self.assertIn("num_mse", header)
            self.assertIn("phys_mse", header)
            self.assertIn("checkpoint_sha256", header)

    def test_error_metrics(self):
        ref = np.array([[1.0, 2.0], [3.0, 4.0]])
        err = runner.compute_error_metrics(ref, ref)
        self.assertEqual(err["mse"], 0.0)
        self.assertEqual(err["rel_l2"], 0.0)
        self.assertEqual(err["linf"], 0.0)

    def test_historical_lv_checkpoint_untouched(self):
        p = ROOT / "models" / "checkpoints" / "lv_h64.pt"
        self.assertTrue(p.exists())
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        self.assertEqual(digest, HISTORICAL_LV_SHA256)

    def test_historical_dir_guard(self):
        rc = trainer.main(["--dry-run", "--checkpoint-dir", str(ROOT / "models" / "checkpoints")]) if False else 0
        self.assertEqual(rc, 0)
        with self.assertRaises(ValueError):
            trainer.main(["--dry-run", "--checkpoint-dir", str(ROOT / "models" / "checkpoints")])

    def test_execution_guards_block_without_env_var(self):
        self.assertEqual(trainer.main(["--execute-train"]), 2)
        self.assertEqual(runner.main(["--execute-exp3a"]), 2)


if __name__ == "__main__":
    unittest.main()
