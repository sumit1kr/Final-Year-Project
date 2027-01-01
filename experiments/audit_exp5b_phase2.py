"""Independent Read-Only Audit for Experiment 5B Phase 2 Pilot Results."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_phase2_run(run_dir: Path) -> dict[str, Any]:
    sum_path = run_dir / "phase2_summary.json"
    csv_path = run_dir / "phase2_summary.csv"
    if not sum_path.exists() or not csv_path.exists():
        raise AssertionError(f"Missing summary JSON/CSV in {run_dir}")

    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    models = summary["models"]
    expected_mus = ["1", "10", "50", "100"]
    if sorted(models.keys(), key=int) != expected_mus:
        raise AssertionError(f"Expected exactly 4 models {expected_mus}, got {sorted(models.keys())}")

    # Verify protocol SHA-256
    proto_p = Path(summary["protocol_file"])
    if sha256_file(proto_p) != summary["protocol_sha256"]:
        raise AssertionError("Protocol SHA-256 mismatch")

    # Verify summary checksums
    chk_lines = (run_dir / "checksums.sha256").read_text(encoding="utf-8").strip().splitlines()
    for line in chk_lines:
        exp_h, fname = line.split()
        if sha256_file(run_dir / fname) != exp_h:
            raise AssertionError(f"Checksum mismatch for {fname}")

    with csv_path.open("r", encoding="utf-8") as f:
        rows = {r["mu"]: r for r in csv.DictReader(f)}
    if sorted(rows.keys(), key=int) != expected_mus:
        raise AssertionError("CSV rows do not match 4 expected mu values")

    verified = {}
    for mu in expected_mus:
        m = models[mu]
        tr = m["training"]
        if tr["n_params"] != 4482:
            raise AssertionError(f"mu={mu}: expected 4482 params, got {tr['n_params']}")
        if sha256_file(Path(tr["best_ckpt"])) != tr["best_ckpt_sha256"]:
            raise AssertionError(f"mu={mu}: best checkpoint SHA mismatch")
        if sha256_file(Path(tr["final_ckpt"])) != tr["final_ckpt_sha256"]:
            raise AssertionError(f"mu={mu}: final checkpoint SHA mismatch")

        # Verify best_epoch strictly from validation loss history (no test selection!)
        hist = json.loads((run_dir / f"mu_{mu}" / "history.json").read_text(encoding="utf-8"))
        val_hist = hist["val_loss"]
        argmin_ep = int(np.argmin(val_hist)) + 1
        if argmin_ep != tr["best_epoch"]:
            raise AssertionError(f"mu={mu}: best_epoch {tr['best_epoch']} != argmin(val_loss) {argmin_ep}")
        if not math.isclose(val_hist[argmin_ep - 1], tr["best_val_loss"], rel_tol=1e-9, abs_tol=1e-12):
            raise AssertionError(f"mu={mu}: best_val_loss mismatch")

        # Verify AD vs FD Jacobian cross-check
        fd_err = m["stiffness"]["ad_vs_fd_rel_err_max"]
        if fd_err >= 1e-4:
            raise AssertionError(f"mu={mu}: AD vs FD Jacobian error too large: {fd_err}")

        # Verify CSV/JSON parity for key metrics
        r = rows[mu]
        to = m["derivative_validation"]["test"]["overall"]
        if not math.isclose(float(r["test_r2_x"]), to["r2_x"], rel_tol=1e-7, abs_tol=1e-9):
            raise AssertionError(f"mu={mu}: CSV/JSON mismatch for test_r2_x")
        if not math.isclose(float(r["test_r2_v"]), to["r2_v"], rel_tol=1e-7, abs_tol=1e-9):
            raise AssertionError(f"mu={mu}: CSV/JSON mismatch for test_r2_v")
        if r["DERIVATIVE_FIDELITY"] != m["admission"]["DERIVATIVE_FIDELITY"]:
            raise AssertionError(f"mu={mu}: CSV/JSON mismatch for DERIVATIVE_FIDELITY")
        if r["FUTURE_BENCHMARK_ELIGIBILITY"] != m["admission"]["FUTURE_BENCHMARK_ELIGIBILITY"]:
            raise AssertionError(f"mu={mu}: CSV/JSON mismatch for FUTURE_BENCHMARK_ELIGIBILITY")

        verified[mu] = {
            "best_epoch": tr["best_epoch"],
            "stop_epoch": tr["stop_epoch"],
            "ad_vs_fd_max_rel_err": fd_err,
            "admission": m["admission"]["FUTURE_BENCHMARK_ELIGIBILITY"],
        }

    return {"status": "PASS", "verified_models": verified, "run_dir": str(run_dir)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    rep = audit_phase2_run(args.run_dir)
    print(json.dumps(rep, indent=2))
    print("Experiment 5B Phase 2 independent audit PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
