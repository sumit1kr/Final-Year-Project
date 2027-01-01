"""Synthetic regression tests for Experiment 5B Phase 3A pilot runner."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.stage1_exp5b_phase3a_pilot import build_pilot_24_configs, main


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


if __name__ == "__main__":
    unittest.main()
