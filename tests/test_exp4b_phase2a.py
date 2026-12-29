"""Correctness tests for Experiment 4B Phase 2A manifest, Method B endpoint fix, and runner guards."""
import json
from pathlib import Path
import sys
import unittest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import experiments.stage1_exp4b_bench as bench
import experiments.stage1_exp4b_calibrate as p1

MANIFEST_PATH = ROOT_DIR / "experiments" / "logs" / "exp4b" / "p2a" / "locked_method_a_manifest.json"
BFIX_PATH = ROOT_DIR / "experiments" / "logs" / "exp4b" / "p2a" / "method_b_endpoint_correction.json"


class TestExp4BPhase2A(unittest.TestCase):
    def test_locked_manifest_has_9_groups_27_configs(self):
        self.assertTrue(MANIFEST_PATH.is_file(), f"Missing published manifest: {MANIFEST_PATH}")
        m = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertEqual(m["group_count"], 9)
        self.assertEqual(m["config_count"], 27)
        self.assertEqual(m["total_warmups"], 540)
        self.assertEqual(m["total_measured_solves"], 405)
        self.assertEqual(len(m["excluded_unmatched_groups"]), 1)
        self.assertEqual(m["excluded_unmatched_groups"][0]["group_id"], "lv_T3")

    def test_method_b_endpoint_ulp_fix_restores_dopri8(self):
        self.assertTrue(BFIX_PATH.is_file(), f"Missing published endpoint fix report: {BFIX_PATH}")
        rep = json.loads(BFIX_PATH.read_text(encoding="utf-8"))
        for skey in ("lv", "fhn"):
            self.assertEqual(rep[skey]["orig_b0_counts"]["dopri8"], 0)
            self.assertEqual(rep[skey]["corrected_b0_counts"]["dopri8"], 1)
            self.assertGreater(rep[skey]["b0_ulp_diff"], 0.0)

    def test_phase2a_guard_and_dry_run(self):
        self.assertEqual(bench.main(["--execute-phase2a"]), 2)
        self.assertTrue(MANIFEST_PATH.is_file(), f"Missing published manifest: {MANIFEST_PATH}")
        self.assertEqual(bench.main(["--manifest", str(MANIFEST_PATH), "--dry-run"]), 0)


if __name__ == "__main__":
    unittest.main()
