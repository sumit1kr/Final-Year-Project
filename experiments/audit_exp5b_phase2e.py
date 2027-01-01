"""Independent Read-Only Audit for Experiment 5B Phase 2E."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_phase2e_run(run_dir: Path) -> dict[str, Any]:
    sp = run_dir / "phase2e_summary.json"
    cp = run_dir / "phase2e_summary.csv"
    s = json.loads(sp.read_text(encoding="utf-8"))
    if sha256_file(Path(s["protocol_file"])) != s["protocol_sha256"]:
        raise AssertionError("Protocol SHA mismatch")
    for line in (run_dir / "checksums.sha256").read_text(encoding="utf-8").strip().splitlines():
        h, fn = line.split()
        if sha256_file(run_dir / fn) != h:
            raise AssertionError(f"Checksum mismatch for {fn}")
    if s["new_models_trained"] != 6:
        raise AssertionError(f"Expected 6 new models, got {s['new_models_trained']}")
    for mu in ("10", "50", "100"):
        t1, t2 = s["training"][f"E1_{mu}"], s["training"][f"E2_{mu}"]
        if t1["n_params"] != 4417 or t2["n_params"] != 4417:
            raise AssertionError(f"Param count mismatch at mu={mu}")
        if t1["init_weights_sha256"] != t2["init_weights_sha256"]:
            raise AssertionError(f"Matched init hash mismatch at mu={mu}")
        for t in (t1, t2):
            if sha256_file(Path(t["best_ckpt"])) != t["best_ckpt_sha256"]:
                raise AssertionError(f"Best ckpt SHA mismatch for {t['arm']}_{mu}")
        ev2 = s["evaluations"][f"E2_{mu}"]
        if ev2["origin"]["residual_norm"] > 1e-12:
            raise AssertionError(f"E2_{mu} origin residual not zero: {ev2['origin']['residual_norm']}")
        if ev2["ad_vs_fd_jac_max_rel_err"] >= 1e-4:
            raise AssertionError(f"E2_{mu} AD vs FD Jacobian error too large")
    with cp.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 6:
        raise AssertionError(f"Expected 6 CSV rows, got {len(rows)}")
    return {"status": "PASS", "new_models_verified": 6, "e2_origin_exact_zero": True}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit_phase2e_run(args.run_dir), indent=2))
    print("Experiment 5B Phase 2E independent audit PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
