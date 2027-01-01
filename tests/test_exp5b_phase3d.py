"""Integrity, mutation & safety regression tests for Experiment 5B Phase 3D (v1 preserved + v2 strict nested)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.stage1_exp5b_phase3d_v2_nested import (
    CONFIRM_ENV_VAR,
    ensure_empty_output_dir,
    is_strictly_final_two_converged,
    main as p3d_v2_main,
    validate_solution,
    wrap_rhs_with_guards,
)

P3D_DIR = ROOT / "experiments" / "logs" / "exp5b" / "phase3d"
P3D_V2_DIR = ROOT / "experiments" / "logs" / "exp5b" / "phase3d_v2"


class TestExp5BPhase3D(unittest.TestCase):
    def test_v1_preserved_checksum_and_fields(self):
        sp = P3D_DIR / "phase3d_accuracy_summary.json"
        pub_chk = ROOT / "experiments" / "logs" / "exp5b" / "public_checksums.sha256"
        chk = next(
            ln.split()[0]
            for ln in pub_chk.read_text(encoding="utf-8").splitlines()
            if ln.strip().endswith("phase3d/phase3d_accuracy_summary.json")
        )
        self.assertEqual(hashlib.sha256(sp.read_bytes()).hexdigest(), chk)
        s = json.loads(sp.read_text(encoding="utf-8"))
        self.assertEqual(s["configs_validated"], 144)
        self.assertEqual(len(s["validation_records"]), 144)
        for r in s["validation_records"]:
            self.assertIn("timed_nfev", r)
            self.assertIn("dense_diag_nfev", r)
        v1_fail = [r["config_id"] for r in s["validation_records"] if not is_strictly_final_two_converged(r["deltas"])]
        self.assertEqual(len(v1_fail), 10)

    def test_v2_nested_checksum_and_strict_144_convergence(self):
        sp = P3D_V2_DIR / "phase3d_v2_nested_summary.json"
        chk = (P3D_V2_DIR / "phase3d_v2_nested_summary.json.sha256").read_text(encoding="utf-8").strip().split()[0]
        self.assertEqual(hashlib.sha256(sp.read_bytes()).hexdigest(), chk)
        s = json.loads(sp.read_text(encoding="utf-8"))
        self.assertEqual(s["configs_validated"], 144)
        self.assertEqual(s["final_two_converged_count"], 144)
        self.assertTrue(s["strict_midpoint_nesting_asserted"])
        self.assertLess(s["mu100_ana_2cyc_radau_vs_dop853_rel_l2"], 1e-9)
        max_fin2 = 0.0
        for r in s["validation_records"]:
            self.assertTrue(is_strictly_final_two_converged(r["deltas"]), f"Failed final-two check: {r['config_id']}")
            self.assertTrue(r["final_two_converged"])
            max_fin2 = max(max_fin2, r["deltas"][-1], r["deltas"][-2])
        self.assertLess(max_fin2, 0.01)

    def test_final_two_rule_rejects_late_instability_and_invalid_deltas(self):
        self.assertFalse(is_strictly_final_two_converged([0.000047, 0.000173, 0.420834]))
        self.assertFalse(is_strictly_final_two_converged([0.0001]))
        self.assertFalse(is_strictly_final_two_converged([float("nan"), 0.0001]))
        self.assertFalse(is_strictly_final_two_converged([-0.001, 0.0001]))
        self.assertTrue(is_strictly_final_two_converged([0.000047, 0.000173, 0.000001]))

    def test_v2_dry_run_and_execute_guards(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "fresh_out"
            rc = p3d_v2_main(["--dry-run", "--output-dir", str(out)])
            self.assertEqual(rc, 0)
            self.assertFalse(out.exists())

            old = os.environ.pop(CONFIRM_ENV_VAR, None)
            try:
                with self.assertRaises(PermissionError):
                    p3d_v2_main(["--execute", "--output-dir", str(out)])
            finally:
                if old is not None:
                    os.environ[CONFIRM_ENV_VAR] = old

            out.mkdir()
            (out / "existing.txt").write_text("keep", encoding="utf-8")
            with self.assertRaises(ValueError):
                ensure_empty_output_dir(out)

    def test_v2_solution_and_rhs_guards(self):
        ok_sol = types.SimpleNamespace(
            success=True,
            t=np.array([0.0, 1.0, 2.0]),
            y=np.array([[1.0, 2.0, 3.0], [0.0, 0.5, 1.0]]),
            sol=lambda x: x,
        )
        validate_solution(ok_sol, 2.0, "ok")

        bad_fail = types.SimpleNamespace(success=False, message="boom", t=ok_sol.t, y=ok_sol.y, sol=ok_sol.sol)
        with self.assertRaises(RuntimeError):
            validate_solution(bad_fail, 2.0, "fail")

        bad_int = types.SimpleNamespace(success=True, t=np.array([0.0, 1.5]), y=np.array([[1.0, 2.0], [0.0, 1.0]]), sol=ok_sol.sol)
        with self.assertRaises(RuntimeError):
            validate_solution(bad_int, 2.0, "short")

        bad_nan = types.SimpleNamespace(success=True, t=ok_sol.t, y=np.array([[1.0, float("nan"), 3.0], [0.0, 0.5, 1.0]]), sol=ok_sol.sol)
        with self.assertRaises(RuntimeError):
            validate_solution(bad_nan, 2.0, "nan")

        g_cap = wrap_rhs_with_guards(lambda t, y: y, max_evals=2, deadline=time.perf_counter() + 10.0, label="cap")
        g_cap(0.0, np.zeros(2))
        g_cap(0.0, np.zeros(2))
        with self.assertRaises(RuntimeError):
            g_cap(0.0, np.zeros(2))

        g_to = wrap_rhs_with_guards(lambda t, y: y, max_evals=100, deadline=time.perf_counter() - 1.0, label="to")
        with self.assertRaises(TimeoutError):
            g_to(0.0, np.zeros(2))


if __name__ == "__main__":
    unittest.main()
