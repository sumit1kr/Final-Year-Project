"""Regression, isolation & mutation tests for Experiment 5A Phase 5 Part C."""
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
from experiments.stage1_exp5a_phase5c_bench import (
    normalize_calibration_accepted_steps,
    predict_frozen_estimator,
)

FROZEN_EST = ROOT / "experiments" / "logs" / "exp5a" / "phase4_frozen_estimators" / "frozen_phase4_estimators.json"
P5C_DIR = ROOT / "experiments" / "logs" / "exp5a" / "phase5c_method_a"


class TestExp5APhase5C(unittest.TestCase):
    def test_predict_frozen_uses_teval300_nfe(self):
        ests = json.loads(FROZEN_EST.read_text(encoding="utf-8"))["estimators"]
        est_a = next(e for e in ests if e["estimator_id"] == "lin_A_nfe")
        r1 = {"solver_key": "DOP853", "teval300_reported_nfev": 1000, "dense_reported_nfev": 99999, "njev": 0, "nlu": 0}
        r2 = {"solver_key": "DOP853", "teval300_reported_nfev": 1000, "dense_reported_nfev": 1000, "njev": 0, "nlu": 0}
        self.assertAlmostEqual(predict_frozen_estimator(est_a, r1), predict_frozen_estimator(est_a, r2), places=12)

    def test_historical_vs_fresh_accepted_steps_propagation(self):
        # Historical affected record (no output_intervals, accepted_steps=299) -> (None, 299)
        self.assertEqual(normalize_calibration_accepted_steps({"accepted_steps": 299}), (None, 299))
        # Fresh calibration record with explicit output_intervals -> preserve genuine internal steps
        self.assertEqual(normalize_calibration_accepted_steps({"accepted_steps": 1450, "output_intervals": 299}), (1450, 299))
        self.assertEqual(normalize_calibration_accepted_steps({"accepted_steps": 299, "output_intervals": 299}), (299, 299))

    def test_phase5_scripts_redirect_plots_away_from_docs(self):
        for fname in (
            "stage1_exp5a_phase5a_accuracy.py",
            "stage1_exp5a_phase5a_refinement.py",
            "stage1_exp5a_phase5b_calibrate.py",
            "stage1_exp5a_phase5b2_refine.py",
            "stage1_exp5a_phase5c_bench.py",
        ):
            src = (ROOT / "experiments" / fname).read_text(encoding="utf-8")
            self.assertNotIn("make_plots(FIG_DIR,", src, f"{fname} still writes plots to published FIG_DIR!")
            self.assertIn('/ "plots"', src, f"{fname} missing <output-dir>/plots redirection")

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

    def test_mutation_rejects_corrupted_ranking_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = self._copy_p5c(tmp)
            rp = dst / "phase5c_method_a_results.json"
            d = json.loads(rp.read_text(encoding="utf-8"))
            d["primary_10pct_analysis"]["pairwise_inv"] += 1
            rp.write_text(json.dumps(d), encoding="utf-8")
            with self.assertRaises(AssertionError):
                audit_phase5c(p5c_dir=dst, verify_sidecars=False)

    def test_mutation_rejects_wrong_overlap_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = self._copy_p5c(tmp)
            rp = dst / "phase5c_method_a_results.json"
            d = json.loads(rp.read_text(encoding="utf-8"))
            d["records"][0]["overlaps_phase3_training"] = not d["records"][0]["overlaps_phase3_training"]
            rp.write_text(json.dumps(d), encoding="utf-8")
            with self.assertRaises(AssertionError):
                audit_phase5c(p5c_dir=dst, verify_sidecars=False)

    def test_mutation_rejects_csv_discrepancy(self):
        import csv
        with tempfile.TemporaryDirectory() as tmp:
            dst = self._copy_p5c(tmp)
            cp = dst / "phase5c_method_a_results.csv"
            with cp.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
                fields = list(rows[0].keys())
            rows[0]["teval300_reported_nfev"] = str(int(rows[0]["teval300_reported_nfev"]) + 1)
            with cp.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)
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
