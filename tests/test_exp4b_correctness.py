"""Correctness tests for Experiment 4B Phase 1 calibration & RK4 NFE accounting."""
from pathlib import Path
import sys
import unittest

import torch
import torchdiffeq

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import experiments.stage1_exp4b_calibrate as exp4b


class TestExp4BPhase1(unittest.TestCase):
    def test_calibration_grid_72_total(self):
        grid = exp4b.build_calibration_grid(["lv", "fhn"], include_rk4_linear=True)
        self.assertEqual(len(grid), 72)
        self.assertEqual(sum(1 for c in grid if c["group"] == "primary"), 52)
        self.assertEqual(sum(1 for c in grid if c["group"] == "diagnostic_rk4_linear"), 20)
        self.assertEqual(len({c["candidate_id"] for c in grid}), 72)

    def test_real_odeint_rk4_linear_and_cubic_nfe(self):
        class Counter(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.nfe = 0
            def forward(self, t, y):
                self.nfe += 1
                return -y

        # Includes n_steps=4, n_out=15 (multiple output points within one internal step)
        for interp in ("linear", "cubic"):
            for n_steps, n_out in ((10, 5), (4, 15), (10, 10)):
                cf = Counter()
                t = torch.linspace(0.0, 1.0, n_out, dtype=torch.float64)
                y0 = torch.tensor([1.0], dtype=torch.float64)
                _ = torchdiffeq.odeint(cf, y0, t, method="rk4", options={"step_size": 1.0 / n_steps, "interp": interp})
                actual_steps = exp4b.compute_actual_rk4_steps(0.0, 1.0, 1.0 / n_steps)
                int_nfe, interp_nfe, tot_nfe = exp4b.expected_rk4_nfe(actual_steps, n_out, interp)
                self.assertEqual(cf.nfe, tot_nfe, f"{interp} n_steps={n_steps} n_out={n_out}: {cf.nfe} != {tot_nfe}")
                if interp == "linear":
                    self.assertEqual(interp_nfe, 0)
                else:
                    self.assertEqual(interp_nfe, n_out - 1)

    def test_overlap_detection_with_non_monotonic_and_blowup(self):
        syn = [
            {"candidate_id": "r0", "system_key": "lv", "solver_name": "rk4", "interp": "cubic", "status": "SUCCESS", "num_rel_l2": 1e+12, "total_measured_nfe": 400},
            {"candidate_id": "r1", "system_key": "lv", "solver_name": "rk4", "interp": "cubic", "status": "SUCCESS", "num_rel_l2": 1e-2, "total_measured_nfe": 549},
            {"candidate_id": "r2", "system_key": "lv", "solver_name": "rk4", "interp": "cubic", "status": "SUCCESS", "num_rel_l2": 5e-5, "total_measured_nfe": 949},
            {"candidate_id": "d1", "system_key": "lv", "solver_name": "dopri5", "status": "SUCCESS", "num_rel_l2": 1e-3, "total_measured_nfe": 300},
            {"candidate_id": "d2", "system_key": "lv", "solver_name": "dopri5", "status": "SUCCESS", "num_rel_l2": 1e-6, "total_measured_nfe": 900},
            {"candidate_id": "e1", "system_key": "lv", "solver_name": "dopri8", "status": "SUCCESS", "num_rel_l2": 5e-4, "total_measured_nfe": 250},
            {"candidate_id": "e2", "system_key": "lv", "solver_name": "dopri8", "status": "SUCCESS", "num_rel_l2": 1e-8, "total_measured_nfe": 700},
        ]
        ov = exp4b.find_overlapping_error_range(syn, "lv", rk4_interp="cubic")
        self.assertTrue(ov["overlap_exists"])
        self.assertAlmostEqual(ov["overlap_low_rel_l2"], 5e-5)
        self.assertAlmostEqual(ov["overlap_high_rel_l2"], 5e-4)

    def test_method_a_log_space_and_method_b_eligible_list(self):
        syn = [
            {"candidate_id": "rk4_a", "system_key": "lv", "solver_name": "rk4", "interp": "cubic", "status": "SUCCESS", "num_rel_l2": 1.05e-4, "total_measured_nfe": 949},
            {"candidate_id": "d5_a", "system_key": "lv", "solver_name": "dopri5", "status": "SUCCESS", "num_rel_l2": 0.94e-4, "total_measured_nfe": 650},
            {"candidate_id": "d8_a", "system_key": "lv", "solver_name": "dopri8", "status": "SUCCESS", "num_rel_l2": 1.02e-4, "total_measured_nfe": 500},
            {"candidate_id": "d8_b", "system_key": "lv", "solver_name": "dopri8", "status": "SUCCESS", "num_rel_l2": 5.0e-5, "total_measured_nfe": 700},
        ]
        ma10 = exp4b.select_method_a_log_matched(syn, "lv", target_rel_l2=1e-4, rel_tol=0.10)
        self.assertTrue(ma10["complete_match"])
        self.assertEqual(ma10["selected"]["dopri8"], "d8_a")

        mb = exp4b.list_method_b_eligible(syn, "lv", error_budget=1.2e-4)
        self.assertTrue(mb["all_solvers_have_eligible"])
        self.assertEqual(mb["eligible_by_solver"]["dopri8"], ["d8_a", "d8_b"])

    def test_checkpoint_hashes_match_expected(self):
        for skey in ("lv", "fhn"):
            cfg = exp4b.SYSTEM_CONFIGS[skey]
            self.assertEqual(exp4b.sha256_file(ROOT_DIR / cfg["checkpoint_path"]), cfg["expected_sha256"])

    def test_execution_guard_and_dry_run(self):
        self.assertEqual(exp4b.main(["--execute-calibrate"]), 2)
        self.assertEqual(exp4b.main(["--dry-run"]), 0)


if __name__ == "__main__":
    unittest.main()
