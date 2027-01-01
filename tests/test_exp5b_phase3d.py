"""Integrity & mutation tests for Experiment 5B Phase 3D (v1 preserved + v2 strict nested)."""
from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P3D_DIR = ROOT / "experiments" / "logs" / "exp5b" / "phase3d"
P3D_V2_DIR = ROOT / "experiments" / "logs" / "exp5b" / "phase3d_v2"


def final_two_converged(deltas: list[float], tol: float = 0.01) -> bool:
    return len(deltas) >= 2 and deltas[-1] < tol and deltas[-2] < tol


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
        # Documented v1 defect: exactly 10/144 records fail strict final-two-doublings check
        v1_fail = [r["config_id"] for r in s["validation_records"] if not final_two_converged(r["deltas"])]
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
        for r in s["validation_records"]:
            self.assertTrue(final_two_converged(r["deltas"]), f"Failed final-two check: {r['config_id']}")
            self.assertTrue(r["final_two_converged"])
            self.assertIn("timed_nfev", r)
            self.assertIn("dense_diag_nfev", r)

    def test_final_two_rule_rejects_late_instability(self):
        # Synthetic mimic of v1 mu100 DOP853 secondary jump
        self.assertFalse(final_two_converged([0.000047, 0.000173, 0.420834]))
        self.assertFalse(final_two_converged([0.0001]))
        self.assertTrue(final_two_converged([0.000047, 0.000173, 0.000001]))


if __name__ == "__main__":
    unittest.main()
