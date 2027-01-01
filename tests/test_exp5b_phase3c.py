"""Mutation & integrity regression tests for Experiment 5B Phase 3C audit."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.audit_exp5b_phase3c import DEFAULT_EST_PATH, DEFAULT_P3B_DIR, run_audit


class TestExp5BPhase3C(unittest.TestCase):
    def test_clean_audit_passes(self):
        rep = run_audit(DEFAULT_P3B_DIR, DEFAULT_EST_PATH)
        self.assertEqual(rep["part1_inventory"]["fd_configs_verified"], 48)
        self.assertEqual(rep["part2_nfe_ranking"]["pairwise_inversions"], 62)

    def test_rejects_modified_frozen_estimator(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "est.json"
            p.write_text(DEFAULT_EST_PATH.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "SHA mismatch"):
                run_audit(DEFAULT_P3B_DIR, p)

    def test_rejects_corrupted_raw_timing_log(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for fn in ("phase3b_full_summary.json", "phase3b_full_summary.csv", "execution_order.jsonl"):
                shutil.copy2(DEFAULT_P3B_DIR / fn, d / fn)
            lines = (d / "execution_order.jsonl").read_text(encoding="utf-8").splitlines()
            obj = json.loads(lines[0])
            obj["elapsed_ms"] += 999.0
            lines[0] = json.dumps(obj)
            (d / "execution_order.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "inventory check failed"):
                run_audit(d, DEFAULT_EST_PATH)


if __name__ == "__main__":
    unittest.main()
