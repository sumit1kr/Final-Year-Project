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

    def test_audit_exp4a_passes(self):
        import experiments.audit_exp4a as audit4a
        audit4a.main()

    def test_dopri5_runtime_dtypes(self):
        import torchdiffeq
        import torchdiffeq._impl.rk_common as rkc

        orig_rk = rkc._runge_kutta_step
        orig_err = rkc._compute_error_ratio

        for expected_state_dtype in (torch.float32, torch.float64):
            seen = {}

            def wrap_rk(func, y0, f0, t0, step, t1, tableau):
                y1, f1, y1_error, k = orig_rk(func, y0, f0, t0, step, t1, tableau)
                if "rk" not in seen:
                    seen["rk"] = {
                        "y0": y0.dtype, "f0": f0.dtype, "t0": t0.dtype, "dt": step.dtype,
                        "tableau_alpha0": tableau.alpha[0].dtype, "tableau_beta0": tableau.beta[0].dtype,
                        "tableau_c_sol": tableau.c_sol.dtype, "tableau_c_error": tableau.c_error.dtype,
                        "y1": y1.dtype, "f1": f1.dtype, "y1_error": y1_error.dtype, "k": k.dtype,
                    }
                return y1, f1, y1_error, k

            def wrap_err(error_estimate, rtol, atol, y0, y1, norm):
                er = orig_err(error_estimate, rtol, atol, y0, y1, norm)
                if "err" not in seen:
                    seen["err"] = {"error_estimate_in": error_estimate.dtype, "error_ratio": er.dtype}
                return er

            rkc._runge_kutta_step = wrap_rk
            rkc._compute_error_ratio = wrap_err
            try:
                y0 = torch.tensor([1.0, 0.5], dtype=expected_state_dtype)
                t_eval = torch.tensor([0.0, 0.1], dtype=expected_state_dtype)
                sol = torchdiffeq.odeint(
                    lambda t, y: torch.stack([y[1], -y[0]]), y0, t_eval,
                    method="dopri5", rtol=1e-5, atol=1e-7,
                )
            finally:
                rkc._runge_kutta_step = orig_rk
                rkc._compute_error_ratio = orig_err

            rk = seen["rk"]
            for field in ("y0", "f0", "tableau_alpha0", "tableau_beta0", "tableau_c_sol", "tableau_c_error", "y1", "f1", "y1_error", "k"):
                self.assertEqual(rk[field], expected_state_dtype, f"{expected_state_dtype}: {field}")
            self.assertEqual(rk["t0"], torch.float64)
            self.assertEqual(rk["dt"], torch.float64)
            self.assertEqual(seen["err"]["error_estimate_in"], expected_state_dtype)
            self.assertEqual(seen["err"]["error_ratio"], expected_state_dtype)
            self.assertEqual(sol.dtype, expected_state_dtype)

    def test_linear_ols_helper(self):
        import experiments.audit_exp4a as audit4a
        slope, intercept, r2 = audit4a.linear_ols([1.0, 2.0, 3.0], [3.0, 5.0, 7.0])
        self.assertAlmostEqual(slope, 2.0)
        self.assertAlmostEqual(intercept, 1.0)
        self.assertAlmostEqual(r2, 1.0)


if __name__ == "__main__":
    unittest.main()
