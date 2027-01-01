"""Synthetic regression tests for Experiment 5B Phase 3 benchmark runner & safeguards."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.stage1_exp5b_phase2g_e3 import build_e3_model, e3_jacobian_fd
from experiments.stage1_exp5b_phase3_benchmark import (
    DEFAULT_MANIFEST,
    DEFAULT_ORIG_MANIFEST_SIDECAR,
    EXPECTED_ORIG_MANIFEST_SHA,
    InstrumentedE3Counter,
    build_full_matrix,
    build_pilot_matrix,
    main,
    resolve_manifest_checkpoint,
    verify_checkpoint_hash,
    verify_frozen_estimators,
)
from experiments.stage1_exp5b_phase3_closure import main as p3_closure_main
from experiments.stage1_exp5b_phase3a_pilot import main as p3a_main
from experiments.stage1_exp5b_phase3b_full import main as p3b_main


class TestExp5BPhase3(unittest.TestCase):
    def test_neural_forward_and_fd_counting_no_double_count(self):
        m = build_e3_model(seed=42, dtype=torch.float64).eval()
        c = InstrumentedE3Counter(m, 0.0, 1.0, 10.0)
        y = np.array([1.2, 3.4])
        _ = c.rhs(0.0, y)
        _ = c.rhs(0.0, y)
        _ = c.jac_ad(0.0, y)
        snap = c.snapshot(reported_nfev=1)
        self.assertEqual(snap["nn_fwd_in_rhs"], 2)
        self.assertEqual(snap["nn_fwd_in_ad_jac"], 1)
        self.assertEqual(snap["nn_fwd_total_no_double_count"], 3)
        self.assertEqual(snap["hidden_fd_evals"], 1)
        c.reset()
        self.assertEqual(c.rhs_callbacks, 0)
        self.assertEqual(c.ad_jac_calls, 0)

    def test_ad_jacobian_matches_fd(self):
        m = build_e3_model(seed=42, dtype=torch.float64).eval()
        c = InstrumentedE3Counter(m, 0.1, 1.3, 12.0)
        y = np.array([1.1, 5.2])
        ja = c.jac_ad(0.0, y)
        jf = e3_jacobian_fd(m, y, 0.1, 1.3, 12.0)
        self.assertLess(np.linalg.norm(ja - jf) / max(np.linalg.norm(ja), 1e-12), 1e-6)

    def test_matrix_counts(self):
        full = build_full_matrix()
        pilot = build_pilot_matrix()
        self.assertEqual(len(full), 144)
        self.assertEqual(sum(r["warmups"] + r["measured"] for r in full), 5040)
        self.assertEqual(len(pilot), 12)
        self.assertEqual(sum(r["warmups"] + r["measured"] for r in pilot), 120)

    def test_frozen_estimators_and_ckpt_mutation_detection(self):
        est = verify_frozen_estimators()
        self.assertTrue(est["verified"])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ckpt.pt"
            p.write_bytes(b"original")
            with self.assertRaises(AssertionError):
                verify_checkpoint_hash(p, "0" * 64)

    def test_dry_runs_and_execution_guards(self):
        self.assertEqual(main(["--dry-run"]), 0)
        self.assertEqual(main(["--pilot-dry-run"]), 0)
        self.assertEqual(main(["--execute"]), 2)
        with mock.patch.dict(os.environ, {"CONFIRM_EXP5B_BENCHMARK": "1"}):
            self.assertEqual(main(["--execute"]), 2)

    def test_sanitized_manifest_portability_and_missing_private_manifest(self):
        # Default manifest must be the sanitized public manifest, never the removed private file
        self.assertEqual(DEFAULT_MANIFEST.name, "frozen_e3_architecture_manifest_public.json")
        self.assertTrue(DEFAULT_MANIFEST.is_file())
        sidecar_sha = DEFAULT_ORIG_MANIFEST_SIDECAR.read_text(encoding="utf-8").split()[0].strip().lower()
        self.assertEqual(sidecar_sha, EXPECTED_ORIG_MANIFEST_SHA)

        # Missing manifest must fail loudly
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "frozen_e3_architecture_manifest.json"
            with self.assertRaises(FileNotFoundError):
                main(["--dry-run", "--manifest", str(missing)])

            # Portable checkpoint resolution must succeed from a different CWD
            man = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8"))
            prev_cwd = Path.cwd()
            try:
                os.chdir(td)
                for mu_s in ("10", "50", "100"):
                    rel_p = man["checkpoints"][mu_s]["path"]
                    self.assertNotIn(":", rel_p)
                    resolved = resolve_manifest_checkpoint(rel_p)
                    self.assertTrue(resolved.is_file(), f"Checkpoint missing: {resolved}")
                    verify_checkpoint_hash(resolved, man["checkpoints"][mu_s]["sha256"])
                # Default dry-runs for Phase 3, 3 closure, 3A, and 3B must succeed from another CWD
                self.assertEqual(main(["--dry-run"]), 0)
                self.assertEqual(p3_closure_main(["--dry-run"]), 0)
                self.assertEqual(p3a_main(["--dry-run"]), 0)
                self.assertEqual(p3b_main(["--dry-run"]), 0)
            finally:
                os.chdir(prev_cwd)


if __name__ == "__main__":
    unittest.main()
