"""Lightweight correctness tests for Experiment 4A runner (no scientific benchmarking)."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import experiments.stage1_exp4a_runner as exp4a


class TestExp4ACorrectness(unittest.TestCase):
    def test_tolerance_ladder_and_config_counts(self):
        self.assertEqual(len(exp4a.TOLERANCE_LADDER), 5)
        self.assertEqual([t["tol_id"] for t in exp4a.TOLERANCE_LADDER], ["T1", "T2", "T3", "T4", "T5"])
        plan = exp4a.build_plan(["lv", "fhn"], "float64", Path("runs/tmp_test"))
        self.assertEqual(plan["config_count"], 10)
        self.assertEqual(plan["total_planned_warmups"], 200)
        self.assertEqual(plan["total_planned_measured"], 150)
        self.assertEqual(plan["total_planned_solves"], 350)

    def test_precision_separation_in_config_ids(self):
        c64 = exp4a.build_config_list(["lv"], "float64")
        c32 = exp4a.build_config_list(["lv"], "float32")
        self.assertTrue(all("float64" in c["config_id"] for c in c64))
        self.assertTrue(all("float32" in c["config_id"] for c in c32))
        self.assertEqual(set(c["config_id"] for c in c64).intersection(c["config_id"] for c in c32), set())

    def test_constant_output_grids(self):
        t_lv = exp4a.build_t_eval(exp4a.SYSTEM_CONFIGS["lv"], torch.float64)
        t_fhn = exp4a.build_t_eval(exp4a.SYSTEM_CONFIGS["fhn"], torch.float64)
        self.assertEqual(tuple(t_lv.shape), (150,))
        self.assertEqual(t_lv.dtype, torch.float64)
        self.assertAlmostEqual(float(t_lv[0]), 0.0)
        self.assertAlmostEqual(float(t_lv[-1]), 15.0)
        self.assertEqual(tuple(t_fhn.shape), (200,))
        self.assertAlmostEqual(float(t_fhn[0]), 0.0)
        self.assertAlmostEqual(float(t_fhn[-1]), 50.0)

    def test_historical_checkpoints_load_and_verify_hash(self):
        for skey in ("lv", "fhn"):
            cfg = exp4a.SYSTEM_CONFIGS[skey]
            vf64, sha64 = exp4a.load_historical_model(cfg, "float64")
            vf32, sha32 = exp4a.load_historical_model(cfg, "float32")
            self.assertEqual(sha64, sha32)
            self.assertEqual(sha64, cfg["expected_sha256"])
            self.assertEqual(next(vf64.parameters()).dtype, torch.float64)
            self.assertEqual(next(vf32.parameters()).dtype, torch.float32)

    def test_counting_func_resets_properly(self):
        vf, _ = exp4a.load_historical_model(exp4a.SYSTEM_CONFIGS["lv"], "float64")
        cf = exp4a.CountingFunc(vf)
        t0 = torch.tensor(0.0, dtype=torch.float64)
        y0 = torch.tensor([1.0, 0.5], dtype=torch.float64)
        _ = cf(t0, y0)
        cf.callback_accept_step(t0, y0, t0)
        cf.callback_reject_step(t0, y0, t0)
        self.assertEqual((cf.nfe, cf.accepted_steps, cf.rejected_steps), (1, 1, 1))
        cf.reset_counters()
        self.assertEqual((cf.nfe, cf.accepted_steps, cf.rejected_steps), (0, 0, 0))

    def test_error_metrics_and_non_finite(self):
        ref = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        same = exp4a.compute_error_metrics(ref, ref)
        self.assertEqual(same["mse"], 0.0)
        self.assertEqual(same["rel_l2"], 0.0)
        self.assertEqual(same["linf"], 0.0)
        bad = np.array([[np.nan, 2.0], [3.0, 4.0]], dtype=np.float64)
        bad_err = exp4a.compute_error_metrics(bad, ref)
        self.assertTrue(np.isnan(bad_err["rel_l2"]))

    def test_execution_guard_blocks_without_env(self):
        rc = exp4a.main(["--execute-exp4a"])
        self.assertEqual(rc, 2)

    def test_dry_run_exits_zero(self):
        rc = exp4a.main(["--dry-run", "--precision", "float64"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
