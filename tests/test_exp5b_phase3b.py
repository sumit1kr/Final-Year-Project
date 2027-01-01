"""Synthetic & mutation regression tests for Experiment 5B Phase 3B full benchmark runner."""
from __future__ import annotations

import hashlib
import json
import os
import queue
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.stage1_exp5b_phase3_benchmark import verify_frozen_estimators
from experiments.stage1_exp5b_phase3a_pilot import resolve_and_verify_inputs
from experiments.stage1_exp5b_phase3b_full import (
    DEFAULT_MANIFEST,
    DEFAULT_P1_DIR,
    DEFAULT_P2G_DIR,
    DEFAULT_PROTOCOL,
    MUS,
    _compute_group_rankings,
    _full_session_worker,
    build_full_144_configs,
    main,
    validate_phase3b_protocol,
)


class TestExp5BPhase3B(unittest.TestCase):
    def test_144_config_matrix(self):
        cfgs = build_full_144_configs()
        self.assertEqual(len(cfgs), 144)
        self.assertEqual(sum(1 for c in cfgs if c["system"] == "analytical"), 72)
        self.assertEqual(sum(1 for c in cfgs if c["system"] == "E3"), 72)
        self.assertEqual(len({c["config_id"] for c in cfgs}), 144)

    def test_tie_aware_ranking_and_inversions(self):
        rows = [
            {"mu": 10, "system": "E3", "tier": "primary", "horizon": "fixed_30", "status": "CONVERGED", "solver_label": "BDF_jac", "reported_nfev": 100, "median_ms": 50.0, "num_err_same_field_teval": 1e-2},
            {"mu": 10, "system": "E3", "tier": "primary", "horizon": "fixed_30", "status": "CONVERGED", "solver_label": "BDF_FD", "reported_nfev": 100, "median_ms": 60.0, "num_err_same_field_teval": 1e-2},
            {"mu": 10, "system": "E3", "tier": "primary", "horizon": "fixed_30", "status": "CONVERGED", "solver_label": "RK45", "reported_nfev": 200, "median_ms": 25.0, "num_err_same_field_teval": 1e-4},
        ]
        g = _compute_group_rankings(rows)["mu10_E3_primary_fixed_30"]
        self.assertEqual(g["min_nfe_solvers"], ["BDF_jac", "BDF_FD"])
        self.assertEqual(g["fastest_solver"], "RK45")
        self.assertAlmostEqual(g["opt_penalty"], 2.0)
        self.assertAlmostEqual(g["pes_penalty"], 2.4)
        self.assertEqual(g["strict_inversions"], 2)
        self.assertEqual(g["accuracy_filtered_fastest"]["1e-04"]["solver"], "RK45")

    def test_dry_run_guard_and_overwrite(self):
        self.assertEqual(main(["--dry-run"]), 0)
        self.assertEqual(main(["--execute"]), 2)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "keep.txt").write_text("existing", encoding="utf-8")
            with mock.patch.dict(os.environ, {"CONFIRM_EXP5B_PHASE3B": "1"}):
                self.assertEqual(main(["--execute", "--output-dir", str(p)]), 2)

    def test_protocol_mutation_rejected_even_with_refreshed_sidecar(self):
        cfgs = build_full_144_configs()
        est_sha = verify_frozen_estimators()["sha256"]
        self.assertTrue(validate_phase3b_protocol(DEFAULT_PROTOCOL, cfgs, est_sha))

        with tempfile.TemporaryDirectory() as td:
            proto_copy = Path(td) / "proto.json"
            data = json.loads(DEFAULT_PROTOCOL.read_text(encoding="utf-8"))
            data["interleaving_seed"] = 999999
            raw = json.dumps(data, indent=2).encode("utf-8")
            proto_copy.write_bytes(raw)
            sidecar = Path(str(proto_copy) + ".sha256")
            sidecar.write_text(f"{hashlib.sha256(raw).hexdigest()}  proto.json\n", encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "interleaving_seed"):
                validate_phase3b_protocol(proto_copy, cfgs, est_sha)

    def test_worker_rejects_mismatched_preflight_checkpoint(self):
        _, resolved = resolve_and_verify_inputs(DEFAULT_P1_DIR, DEFAULT_P2G_DIR, None, DEFAULT_MANIFEST, MUS)
        tampered = dict(resolved)
        p10, _ = tampered["10"]
        tampered["10"] = (p10, "f" * 64)
        with tempfile.TemporaryDirectory() as td:
            q = queue.Queue()
            _full_session_worker([], str(DEFAULT_P1_DIR), str(DEFAULT_P2G_DIR), tampered, td, q)
            res = q.get_nowait()
            self.assertEqual(res["status"], "FAILED")
            self.assertIn("SHA mismatch", res["reason"])


if __name__ == "__main__":
    unittest.main()
