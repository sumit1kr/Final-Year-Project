"""Regression tests for Experiment 5A Phase 5 Part C frozen prediction & integrity helpers."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.stage1_exp5a_phase5c_bench import predict_frozen_estimator

FROZEN_EST = ROOT / "experiments" / "logs" / "exp5a" / "phase4_frozen_estimators" / "frozen_phase4_estimators.json"


class TestExp5APhase5C(unittest.TestCase):
    def test_predict_frozen_uses_teval300_nfe(self):
        ests = json.loads(FROZEN_EST.read_text(encoding="utf-8"))["estimators"]
        est_a = next(e for e in ests if e["estimator_id"] == "lin_A_nfe")
        r1 = {"solver_key": "DOP853", "teval300_reported_nfev": 1000, "dense_reported_nfev": 99999, "njev": 0, "nlu": 0}
        r2 = {"solver_key": "DOP853", "teval300_reported_nfev": 1000, "dense_reported_nfev": 1000, "njev": 0, "nlu": 0}
        self.assertAlmostEqual(predict_frozen_estimator(est_a, r1), predict_frozen_estimator(est_a, r2), places=12)


if __name__ == "__main__":
    unittest.main()
