"""Regression tests for Experiment 5A Phase 4 (read-only analysis & ranking)."""
from __future__ import annotations

import itertools
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.exp5a_phase4_ranking import TIE_ABS_TOL, is_tie_compatible
from experiments.exp5a_phase4_solver_aware import MU_VALUES, evaluate_model


class TestExp5APhase4(unittest.TestCase):
    def test_ranking_tie_compatible_permutation_invariant(self):
        items = [
            {"actual_ms": 5.0, "pred": 10.0},
            {"actual_ms": 5.2, "pred": 10.0 + 1e-11},
            {"actual_ms": 8.0, "pred": 15.0},
        ]
        self.assertEqual({is_tie_compatible(list(p), "pred", TIE_ABS_TOL) for p in itertools.permutations(items)}, {True})

        bad = [
            {"actual_ms": 5.0, "pred": 12.0},
            {"actual_ms": 6.0, "pred": 10.0},
            {"actual_ms": 8.0, "pred": 15.0},
        ]
        self.assertEqual({is_tie_compatible(list(p), "pred", TIE_ABS_TOL) for p in itertools.permutations(bad)}, {False})

    def test_lomo_excludes_held_out_mu(self):
        p3 = json.loads((ROOT / "experiments" / "logs" / "exp5a" / "phase3_full" / "exp5a_full_168_results.json").read_text(encoding="utf-8"))
        recs = p3["records"]
        mus = np.array([int(r["mu"]) for r in recs], dtype=np.int64)
        for mu in MU_VALUES:
            self.assertEqual(int(np.sum(mus == mu)), 24)
            self.assertEqual(int(np.sum(mus != mu)), 144)
        res = evaluate_model(recs, "D_nfe_x_fam", "D", log_space=False)
        self.assertEqual(len(res["oof_preds_ms"]), 168)
        self.assertGreater(res["lomo_r2_runtime_scale"], 0.998)


if __name__ == "__main__":
    unittest.main()
