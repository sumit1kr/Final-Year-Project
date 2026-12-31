"""Regression tests for Experiment 5A Phase 5 Part B2 refinement integrity."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B2_DIR = ROOT / "experiments" / "logs" / "exp5a" / "phase5b2_refinement"


class TestExp5APhase5B2(unittest.TestCase):
    def test_b2_strict_json_and_manifests_exist(self):
        for fn in ("frozen_phase5b2_protocol.json", "phase5b2_refinement_results.json", "candidate_manifests.json"):
            p = B2_DIR / fn
            self.assertTrue(p.exists(), f"Missing {p}")
            bad = []
            json.loads(p.read_text(encoding="utf-8"), parse_constant=lambda t: bad.append(t))
            self.assertEqual(bad, [], f"Non-standard JSON token in {fn}: {bad}")


if __name__ == "__main__":
    unittest.main()
