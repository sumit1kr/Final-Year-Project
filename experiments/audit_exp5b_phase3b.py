"""Independent Read-Only Audit for Experiment 5B Phase 3B Full 144-Config Benchmark."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_phase3b_run(run_dir: Path) -> dict[str, Any]:
    sp = run_dir / "phase3b_full_summary.json"
    cp = run_dir / "phase3b_full_summary.csv"
    s = json.loads(sp.read_text(encoding="utf-8"))
    for line in (run_dir / "checksums.sha256").read_text(encoding="utf-8").strip().splitlines():
        h, fn = line.split()
        if sha256_file(run_dir / fn) != h:
            raise AssertionError(f"Checksum mismatch for {fn}")
    if len(s["rows"]) != 144:
        raise AssertionError(f"Expected 144 configs, got {len(s['rows'])}")
    if len({r["config_id"] for r in s["rows"]}) != 144:
        raise AssertionError("Duplicate config_id found")
    for r in s["rows"]:
        if r["status"] == "CONVERGED":
            if len(r["raw_ms"]) != 15:
                raise AssertionError(f"{r['config_id']}: expected 15 raw timings, got {len(r['raw_ms'])}")
            if abs(float(np.median(r["raw_ms"])) - r["median_ms"]) > 1e-9:
                raise AssertionError(f"{r['config_id']}: median mismatch")
    with cp.open("r", encoding="utf-8") as f:
        rows_c = list(csv.DictReader(f))
    if len(rows_c) != 144:
        raise AssertionError(f"Expected 144 CSV rows, got {len(rows_c)}")
    return {
        "status": "PASS",
        "configs_verified": 144,
        "converged": s["converged"],
        "failed": s["failed"],
        "total_measured_verified": s["converged"] * 15,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit_phase3b_run(args.run_dir), indent=2))
    print("Experiment 5B Phase 3B independent audit PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
