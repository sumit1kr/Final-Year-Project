"""Regression & mutation tests for Experiment 5A Phase 5 Part C audit and frozen predictions."""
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

from experiments.audit_exp5a_phase5c import audit_phase5c
from experiments.stage1_exp5a_phase5c_bench import predict_frozen_estimator

FROZEN_EST = ROOT / "experiments" / "logs" / "exp5a" / "phase4_frozen_estimators" / "frozen_phase4_estimators.json"
P5C_DIR = ROOT / "experiments" / "logs" / "exp5a" / "phase5c_method_a"


class TestExp5APhase5C(unittest.TestCase):
    def test_predict_frozen_uses_teval300_nfe(self):
        ests = json.loads(FROZEN_EST.read_text(encoding="utf-8"))["estimators"]
        est_a = next(e for e in ests if e["estimator_id"] == "lin_A_nfe")
        r1 = {"solver_key": "DOP853", "teval300_reported_nfev": 1000, "dense_reported_nfev": 99999, "njev": 0, "nlu": 0}
        r2 = {"solver_key": "DOP853", "teval300_reported_nfev": 1000, "dense_reported_nfev": 1000, "njev": 0, "nlu": 0}
        self.assertAlmostEqual(predict_frozen_estimator(est_a, r1), predict_frozen_estimator(est_a, r2), places=12)

    def _copy_p5c(self, tmp: str) -> Path:
        dst = Path(tmp) / "p5c"
        shutil.copytree(P5C_DIR, dst)
        return dst

    def test_mutation_rejects_corrupted_nfe(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = self._copy_p5c(tmp)
            rp = dst / "phase5c_method_a_results.json"
            d = json.loads(rp.read_text(encoding="utf-8"))
            d["execution_log"][0]["nfe"] += 1
            rp.write_text(json.dumps(d), encoding="utf-8")
            with self.assertRaises(AssertionError):
                audit_phase5c(p5c_dir=dst, verify_sidecars=False)

    def test_mutation_rejects_duplicate_round_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = self._copy_p5c(tmp)
            rp = dst / "phase5c_method_a_results.json"
            d = json.loads(rp.read_text(encoding="utf-8"))
            # Replace entry 1 (round 0) with entry 0's cand_id -> duplicate in round 0
            d["execution_log"][1]["cand_id"] = d["execution_log"][0]["cand_id"]
            rp.write_text(json.dumps(d), encoding="utf-8")
            with self.assertRaises(AssertionError):
                audit_phase5c(p5c_dir=dst, verify_sidecars=False)

    def test_mutation_rejects_modified_frozen_prediction(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = self._copy_p5c(tmp)
            pp = dst / "frozen_phase5c_predictions.json"
            d = json.loads(pp.read_text(encoding="utf-8"))
            cid = next(iter(d["predictions_by_cand_id"]))
            d["predictions_by_cand_id"][cid]["lin_D_nfe_x_fam"] += 1.0
            pp.write_text(json.dumps(d), encoding="utf-8")
            with self.assertRaises(AssertionError):
                audit_phase5c(p5c_dir=dst, verify_sidecars=False)

    def test_mutation_rejects_wrong_correction_layer_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = self._copy_p5c(tmp)
            cp = dst / "accepted_steps_correction_layer.json"
            d = json.loads(cp.read_text(encoding="utf-8"))
            d["cohorts"]["phase5c_method_a"]["recorded_as_299"] = 0
            cp.write_text(json.dumps(d), encoding="utf-8")
            with self.assertRaises(AssertionError):
                audit_phase5c(p5c_dir=dst, verify_sidecars=False)


if __name__ == "__main__":
    unittest.main()
