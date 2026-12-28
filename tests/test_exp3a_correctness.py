"""Lightweight correctness & regression tests for Stage 1 Experiment 3A.

Run with:
    python -B -m unittest -v tests/test_exp3a_correctness.py

Uses minimal synthetic inputs / saved pilot report metadata only — no training or benchmarks.
"""

from __future__ import annotations

import hashlib
import json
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
PILOT_REPORT = ROOT / "experiments" / "logs" / "exp3a_pilot" / "training_validation_report.json"
PILOT_CKPT_DIR = ROOT / "models" / "checkpoints" / "exp3a" / "pilot"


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
        s_tr, s_va, s_te = set(d1["train_idx"].tolist()), set(d1["val_idx"].tolist()), set(d1["test_idx"].tolist())
        self.assertFalse(s_tr & s_va)
        self.assertFalse(s_tr & s_te)
        self.assertFalse(s_va & s_te)


class TestExp3ACheckpointSelection(unittest.TestCase):
    def test_pilot_checkpoint_dir_resolution(self):
        self.assertEqual(runner.resolve_checkpoint_dir("pilot", None), PILOT_CKPT_DIR)
        self.assertEqual(runner.resolve_checkpoint_dir("final", None), ROOT / "models" / "checkpoints" / "exp3a" / "final")

    def test_primary_validation_filtering(self):
        selected = runner.select_checkpoints_from_report(PILOT_REPORT, PILOT_CKPT_DIR, "primary", verify_hashes=True)
        self.assertEqual(len(selected), 3)
        self.assertEqual([s["width"] for s in selected], [64, 128, 256])
        self.assertTrue(all(s["validation_status"] == "PASSED" for s in selected))

    def test_diagnostic_filtering_and_tier3_skipped(self):
        selected = runner.select_checkpoints_from_report(PILOT_REPORT, PILOT_CKPT_DIR, "diagnostic", verify_hashes=True)
        self.assertEqual(len(selected), 2)
        self.assertEqual([s["width"] for s in selected], [16, 32])
        self.assertTrue(all(s["validation_status"] == "FAILED_VALIDATION" for s in selected))
        for s in selected:
            self.assertIsNone(s["validation_summary"]["tier3_min_population"])

    def test_empty_checkpoint_selection_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            empty_report = Path(td) / "report.json"
            empty_report.write_text(json.dumps({"records": []}), encoding="utf-8")
            with self.assertRaises(ValueError):
                runner.select_checkpoints_from_report(empty_report, Path(td), "primary")

    def test_hash_mismatch_rejected(self):
        report = json.loads(PILOT_REPORT.read_text(encoding="utf-8"))
        for rec in report["records"]:
            if rec["width"] == 64:
                rec["checkpoint_sha256"] = "0" * 64
        with tempfile.TemporaryDirectory() as td:
            bad_report = Path(td) / "bad_report.json"
            bad_report.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaises(ValueError):
                runner.select_checkpoints_from_report(bad_report, PILOT_CKPT_DIR, "primary", verify_hashes=True)

    def test_missing_or_invalid_hash_rejected(self):
        for bad_val in (None, "", "not-a-hex-hash", "abc123"):
            report = json.loads(PILOT_REPORT.read_text(encoding="utf-8"))
            for rec in report["records"]:
                if rec["width"] == 64:
                    rec["checkpoint_sha256"] = bad_val
            with tempfile.TemporaryDirectory() as td:
                bad_report = Path(td) / "bad_report.json"
                bad_report.write_text(json.dumps(report), encoding="utf-8")
                with self.assertRaises(ValueError):
                    runner.select_checkpoints_from_report(bad_report, PILOT_CKPT_DIR, "primary", verify_hashes=True)

    def test_historical_checkpoint_mixing_blocked(self):
        with self.assertRaises(ValueError):
            runner.select_checkpoints_from_report(PILOT_REPORT, ROOT / "models" / "checkpoints", "primary")


class TestExp3ASolverAndScheduling(unittest.TestCase):
    def test_rk4_grid_and_solver_specs(self):
        grid = runner.compute_rk4_grid_info()
        self.assertEqual((grid["internal_steps"], grid["expected_nfe"], grid["output_points"]), (200, 800, 150))
        p1 = runner.make_solver_spec("part1_rk4")
        p2 = runner.make_solver_spec("part2_dopri5")
        self.assertEqual((p1["solver_name"], p1["options"], p1["expected_nfe"]), ("rk4", {"step_size": 0.075}, 800))
        self.assertEqual((p2["solver_name"], p2["rtol"], p2["atol"]), ("dopri5", 1e-5, 1e-7))

    def test_interleaved_round_based_schedule(self):
        cids = ["c1", "c2", "c3", "c4"]
        s1 = runner.build_interleaved_schedule(cids, measured_runs=15, seed=42)
        s2 = runner.build_interleaved_schedule(cids, measured_runs=15, seed=42)
        self.assertEqual(s1, s2)
        self.assertEqual(len(s1), 60)
        for r_idx in range(15):
            round_cids = [e["config_id"] for e in s1 if e["round_idx"] == r_idx]
            self.assertEqual(sorted(round_cids), sorted(cids))

    def test_nfe_counter_tiny_rk4(self):
        model = trainer.build_lv_model(16, seed=42)
        node = NeuralODE(model, solver="rk4")
        with torch.inference_mode():
            _ = node(torch.tensor([1.0, 0.5]), torch.tensor([0.0, 0.2]), options={"step_size": 0.1})
        self.assertEqual(node.nfe, 8)


class TestExp3AMetricsAndGuards(unittest.TestCase):
    def test_runtime_variability_flag(self):
        stable = runner.summarize_runtimes([10.0 + 0.05 * i for i in range(15)], [800] * 15, tf_us=5.0)
        self.assertFalse(stable["high_variability_flag"])
        noisy = runner.summarize_runtimes([10.0] * 7 + [20.0] * 8, [800] * 15, tf_us=5.0)
        self.assertTrue(noisy["high_variability_flag"])
        self.assertGreater(noisy["runtime_iqr_ratio"], 0.10)

    def test_historical_lv_checkpoint_untouched(self):
        p = ROOT / "models" / "checkpoints" / "lv_h64.pt"
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), HISTORICAL_LV_SHA256)

    def test_execution_guards_block_without_env_var(self):
        self.assertEqual(trainer.main(["--execute-train"]), 2)
        self.assertEqual(runner.main(["--mode", "pilot", "--group", "primary", "--execute-exp3a"]), 2)


def _synth_worker_large_ok(_cfgs, _sched, _t, q):
    # ~2 MB payload exceeds OS pipe buffer to prove queue drain happens before p.join().
    big = {"cfg": np.zeros((256, 1024), dtype=np.float64)}
    q.put(("SUCCESS", {"cfg": [1.0] * 15}, {"cfg": [800] * 15}, big, [{"step_idx": 0}], None))


def _synth_worker_error(_cfgs, _sched, _t, q):
    q.put(("ERROR", {}, {}, {}, [], "synthetic failure"))


def _synth_worker_timeout(_cfgs, _sched, _t, _q):
    import time
    time.sleep(5.0)


class TestExp3AWatchdogMultiprocessing(unittest.TestCase):
    def test_large_payload_transfer_no_deadlock(self):
        res = runner.run_interleaved_session_with_watchdog([], [], np.array([0.0, 1.0]), timeout_s=10.0, _worker_fn=_synth_worker_large_ok)
        self.assertEqual(res["status"], "SUCCESS")
        self.assertEqual(res["last_traj_map"]["cfg"].shape, (256, 1024))
        self.assertEqual(res["exitcode"], 0)

    def test_worker_error_propagated(self):
        res = runner.run_interleaved_session_with_watchdog([], [], np.array([0.0, 1.0]), timeout_s=10.0, _worker_fn=_synth_worker_error)
        self.assertEqual(res["status"], "ERROR")
        self.assertIn("synthetic failure", res["error"])

    def test_worker_timeout_terminates_cleanly(self):
        res = runner.run_interleaved_session_with_watchdog([], [], np.array([0.0, 1.0]), timeout_s=0.5, _worker_fn=_synth_worker_timeout)
        self.assertEqual(res["status"], "TIMEOUT")


if __name__ == "__main__":
    unittest.main()
