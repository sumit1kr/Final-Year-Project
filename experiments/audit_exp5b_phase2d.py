"""Independent Read-Only Audit for Experiment 5B Phase 2D."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_phase2d_run(run_dir: Path) -> dict[str, Any]:
    sp = run_dir / "phase2d_summary.json"
    cp = run_dir / "phase2d_summary.csv"
    s = json.loads(sp.read_text(encoding="utf-8"))
    for line in (run_dir / "checksums.sha256").read_text(encoding="utf-8").strip().splitlines():
        h, fn = line.split()
        if sha256_file(run_dir / fn) != h:
            raise AssertionError(f"Checksum mismatch for {fn}")
    with cp.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 24:
        raise AssertionError(f"Expected 24 rows (6 models x 4 variants), got {len(rows)}")
    # Verify V0 analytical reference always passes with ~0 error
    for k, m in s["models"].items():
        v0 = m["variants"]["V0"]["rollouts"]["two_cycle"]
        if v0["status"] != "CONVERGED" or v0["rel_l2"] > 1e-8:
            raise AssertionError(f"{k} V0 sanity check failed: {v0}")
    return {"status": "PASS", "models_verified": len(s["models"]), "rows_verified": len(rows)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit_phase2d_run(args.run_dir), indent=2))
    print("Experiment 5B Phase 2D independent audit PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
