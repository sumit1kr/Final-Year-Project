"""Independent Read-Only Audit for Experiment 5B Phase 2C Controlled Ablation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_phase2c_run(run_dir: Path, p2_dir: Path) -> dict[str, Any]:
    sp = run_dir / "phase2c_summary.json"
    cp = run_dir / "phase2c_summary.csv"
    s = json.loads(sp.read_text(encoding="utf-8"))
    p2 = json.loads((p2_dir / "phase2_summary.json").read_text(encoding="utf-8"))

    # Verify protocol hash
    if sha256_file(Path(s["protocol_file"])) != s["protocol_sha256"]:
        raise AssertionError("Protocol SHA mismatch")

    # Verify exactly 5 new models trained
    expected_new = sorted(["B_50", "B_100", "C_10", "C_50", "C_100"])
    if sorted(s["training"].keys()) != expected_new:
        raise AssertionError(f"Expected 5 new models {expected_new}, got {sorted(s['training'].keys())}")

    for k, tr in s["training"].items():
        if tr["status"] != "SUCCESS":
            raise AssertionError(f"{k} did not succeed: {tr.get('reason')}")
        if tr["n_params"] != 4482:
            raise AssertionError(f"{k} param count mismatch: {tr['n_params']}")
        mu_s = str(tr["mu"])
        exp_init = p2["models"][mu_s]["training"]["init_weights_sha256"]
        if tr["init_weights_sha256"] != exp_init:
            raise AssertionError(f"{k} init_weights_sha256 mismatch vs Phase 2!")
        if sha256_file(Path(tr["best_ckpt"])) != tr["best_ckpt_sha256"]:
            raise AssertionError(f"{k} best checkpoint SHA mismatch")

    # Verify checksums
    for line in (run_dir / "checksums.sha256").read_text(encoding="utf-8").strip().splitlines():
        h, fname = line.split()
        if sha256_file(run_dir / fname) != h:
            raise AssertionError(f"Checksum mismatch for {fname}")

    with cp.open("r", encoding="utf-8") as f:
        rows = {r["key"]: r for r in csv.DictReader(f)}
    if len(rows) != 8:
        raise AssertionError(f"Expected 8 CSV rows (A:3, B:2, C:3), got {len(rows)}")
    for k, ev in s["evaluations"].items():
        if rows[k]["ADMIT"] != ev["admission"]["FUTURE_BENCHMARK_ELIGIBILITY"]:
            raise AssertionError(f"CSV/JSON ADMIT mismatch for {k}")

    return {"status": "PASS", "new_models_verified": 5, "total_evals_verified": len(rows)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--p2-dir", type=Path, default=Path("runs/exp5b_phase2_train/20261231T063736Z_pilot_4model"))
    args = parser.parse_args()
    print(json.dumps(audit_phase2c_run(args.run_dir, args.p2_dir), indent=2))
    print("Experiment 5B Phase 2C independent audit PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
