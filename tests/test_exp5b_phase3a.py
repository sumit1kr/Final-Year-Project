"""Synthetic & mutation regression tests for Experiment 5B Phase 3A pilot runner."""
from __future__ import annotations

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

from experiments.stage1_exp5b_phase3a_pilot import (
    DEFAULT_MANIFEST,
    DEFAULT_P1_DIR,
    DEFAULT_P2G_DIR,
    MUS,
    _single_session_worker,
    build_pilot_24_configs,
    main,
    resolve_and_verify_inputs,
)


class TestExp5BPhase3A(unittest.TestCase):
    def test_24_config_matrix(self):
        cfgs = build_pilot_24_configs()
        self.assertEqual(len(cfgs), 24)
        self.assertEqual(sum(1 for c in cfgs if c["system"] == "analytical"), 12)
        self.assertEqual(sum(1 for c in cfgs if c["system"] == "E3"), 12)
        self.assertEqual(len({c["config_id"] for c in cfgs}), 24)

    def test_dry_run_guard_and_overwrite(self):
        self.assertEqual(main(["--dry-run"]), 0)
        self.assertEqual(main(["--execute"]), 2)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "keep.txt").write_text("existing", encoding="utf-8")
            with mock.patch.dict(os.environ, {"CONFIRM_EXP5B_PHASE3A": "1"}):
                self.assertEqual(main(["--execute", "--output-dir", str(p)]), 2)

    def test_mutation_missing_ckpt_dir_summary_and_bad_hash(self):
        with tempfile.TemporaryDirectory() as td:
            missing_dir = Path(td) / "no_such_ckpts"
            with self.assertRaises(FileNotFoundError):
                resolve_and_verify_inputs(DEFAULT_P1_DIR, DEFAULT_P2G_DIR, missing_dir, DEFAULT_MANIFEST, MUS)

            # Empty explicit ckpt-dir must NOT fall back to historical tr["best_ckpt"]
            empty_dir = Path(td) / "empty_ckpts"
            empty_dir.mkdir()
            with self.assertRaises(FileNotFoundError):
                resolve_and_verify_inputs(DEFAULT_P1_DIR, DEFAULT_P2G_DIR, empty_dir, DEFAULT_MANIFEST, MUS)

            # Missing required summary must fail loudly
            empty_p1 = Path(td) / "empty_p1"
            empty_p1.mkdir()
            with self.assertRaises(FileNotFoundError):
                resolve_and_verify_inputs(empty_p1, DEFAULT_P2G_DIR, None, DEFAULT_MANIFEST, MUS)

            # Corrupted checkpoint hash must fail loudly
            bad_ckpts = Path(td) / "bad_ckpts"
            bad_ckpts.mkdir()
            for mu in MUS:
                (bad_ckpts / f"vdp_mu{mu}_E3_best.pt").write_bytes(b"corrupted")
            with self.assertRaises(AssertionError):
                resolve_and_verify_inputs(DEFAULT_P1_DIR, DEFAULT_P2G_DIR, bad_ckpts, DEFAULT_MANIFEST, MUS)

    def test_worker_rejects_mismatched_preflight_hash(self):
        _, resolved = resolve_and_verify_inputs(DEFAULT_P1_DIR, DEFAULT_P2G_DIR, None, DEFAULT_MANIFEST, MUS)
        tampered = dict(resolved)
        p10, _ = tampered["10"]
        tampered["10"] = (p10, "0" * 64)
        q = queue.Queue()
        _single_session_worker([], str(DEFAULT_P1_DIR), str(DEFAULT_P2G_DIR), tampered, q)
        res = q.get_nowait()
        self.assertEqual(res["status"], "FAILED")
        self.assertIn("SHA mismatch", res["reason"])


if __name__ == "__main__":
    unittest.main()
