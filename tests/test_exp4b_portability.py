"""Clean-checkout portability dry-run tests for all Exp 4B preparation and benchmark scripts."""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestExp4BPortability(unittest.TestCase):
    def _run_dry(self, script_name: str, extra_args: list[str] | None = None) -> None:
        cmd = [sys.executable, "-B", str(ROOT / "experiments" / script_name), "--dry-run"]
        if extra_args:
            cmd.extend(extra_args)
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(
            proc.returncode,
            0,
            f"{script_name} --dry-run failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

    def test_calibrate_dry_run(self):
        self._run_dry("stage1_exp4b_calibrate.py")

    def test_refine_dry_run(self):
        self._run_dry("stage1_exp4b_refine.py")

    def test_prepare_p2a_dry_run(self):
        self._run_dry("stage1_exp4b_prepare_p2a.py")

    def test_bench_p2a_dry_run(self):
        self._run_dry("stage1_exp4b_bench.py")

    def test_prelim_p2b_dry_run(self):
        self._run_dry("stage1_exp4b_p2b_prelim.py")

    def test_prepare_p2c_dry_run(self):
        self._run_dry("stage1_exp4b_prepare_p2c.py")

    def test_bench_p2c_dry_run(self):
        self._run_dry("stage1_exp4b_p2c_bench.py")


if __name__ == "__main__":
    unittest.main()
