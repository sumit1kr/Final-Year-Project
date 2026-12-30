"""Regression tests for Experiment 5A Phase 4 (read-only analysis, Model I fix, strict JSON, & frozen estimators)."""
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
from experiments.exp5a_phase4_solver_aware import (
    MU_VALUES,
    build_design,
    encode_fd_indicator,
    evaluate_model,
    sanitize_json,
)

P3_JSON = ROOT / "experiments" / "logs" / "exp5a" / "phase3_full" / "exp5a_full_168_results.json"


class TestExp5APhase4(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.recs = json.loads(P3_JSON.read_text(encoding="utf-8"))["records"]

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
        mus = np.array([int(r["mu"]) for r in self.recs], dtype=np.int64)
        for mu in MU_VALUES:
            self.assertEqual(int(np.sum(mus == mu)), 24)
            self.assertEqual(int(np.sum(mus != mu)), 144)
        res = evaluate_model(self.recs, "D_nfe_x_fam", "D", log_space=False)
        self.assertEqual(len(res["oof_preds_ms"]), 168)
        self.assertGreater(res["lomo_r2_runtime_scale"], 0.998)

    def test_fd_indicator_counts_and_categories(self):
        counts = {}
        for r in self.recs:
            counts[r["jac_mode"]] = counts.get(r["jac_mode"], 0) + 1
        self.assertEqual(counts, {"none": 56, "analytical": 56, "finite_diff": 56})
        ind = encode_fd_indicator(self.recs)
        self.assertEqual(int(np.sum(ind == 1.0)), 56)
        self.assertEqual(int(np.sum(ind == 0.0)), 112)

    def test_unexpected_jac_mode_rejected(self):
        with self.assertRaises(ValueError):
            encode_fd_indicator([{"config_id": "bad", "jac_mode": "fd"}])
        with self.assertRaises(ValueError):
            encode_fd_indicator([{"config_id": "bad", "jac_mode": "unknown"}])

    def test_model_i_full_rank_both_spaces(self):
        for log_space in (False, True):
            X, names = build_design(self.recs, "I_nfe_x_fam_plus_jac_mode", log_space=log_space)
            self.assertEqual(X.shape, (168, 9))
            self.assertIn("is_fd_jac", names)
            self.assertEqual(int(np.linalg.matrix_rank(X)), 9)

    def test_strict_json_no_nan_or_infinity(self):
        paths = [
            ROOT / "experiments" / "logs" / "exp5a" / "phase4_hidden_work" / "exp5a_phase4_analysis.json",
            ROOT / "experiments" / "logs" / "exp5a" / "phase4_solver_aware" / "exp5a_phase4_solver_aware_summary.json",
            ROOT / "experiments" / "logs" / "exp5a" / "phase4_ranking" / "exp5a_phase4_ranking_summary.json",
            ROOT / "experiments" / "logs" / "exp5a" / "phase4_frozen_estimators" / "frozen_phase4_estimators.json",
        ]
        for p in paths:
            bad = []
            json.loads(p.read_text(encoding="utf-8"), parse_constant=lambda t: bad.append(t))
            self.assertEqual(bad, [], f"Non-standard JSON tokens in {p}: {bad}")
        cleaned = sanitize_json({"a": float("inf"), "b": float("nan"), "c": 1.5, "d": [float("-inf")]})
        self.assertEqual(cleaned, {"a": None, "b": None, "c": 1.5, "d": [None]})


if __name__ == "__main__":
    unittest.main()
