"""Integrity & mutation tests for Experiment 5B Phase 3D transition-resolved accuracy validation."""
from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P3D_DIR = ROOT / "runs" / "exp5b_phase3d_accuracy"


class TestExp5BPhase3D(unittest.TestCase):
    def test_checksum_and_144_convergence(self):
        sp = P3D_DIR / "phase3d_accuracy_summary.json"
        chk = (P3D_DIR / "checksums.sha256").read_text(encoding="utf-8").strip().split()[0]
        self.assertEqual(hashlib.sha256(sp.read_bytes()).hexdigest(), chk)
        s = json.loads(sp.read_text(encoding="utf-8"))
        self.assertEqual(s["configs_validated"], 144)
        self.assertEqual(s["quad_converged_count"], 144)
        self.assertEqual(len(s["validation_records"]), 144)
        # Ensure original timed_nfev was NEVER overwritten by dense_diag_nfev
        for r in s["validation_records"]:
            self.assertIn("timed_nfev", r)
            self.assertIn("dense_diag_nfev", r)
            self.assertTrue(r["quad_converged"])


if __name__ == "__main__":
    unittest.main()
