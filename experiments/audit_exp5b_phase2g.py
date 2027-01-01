"""Independent Read-Only Audit for Experiment 5B Phase 2G."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_phase2g_run(run_dir: Path) -> dict[str, Any]:
    sp = run_dir / "phase2g_summary.json"
    cp = run_dir / "phase2g_summary.csv"
    s = json.loads(sp.read_text(encoding="utf-8"))
    if sha256_file(Path(s["protocol_file"])) != s["protocol_sha256"]:
        raise AssertionError("Protocol SHA mismatch")
    for line in (run_dir / "checksums.sha256").read_text(encoding="utf-8").strip().splitlines():
        h, fn = line.split()
        if sha256_file(run_dir / fn) != h:
            raise AssertionError(f"Checksum mismatch for {fn}")
    if s["new_models_trained"] != 3:
        raise AssertionError(f"Expected 3 new E3 models, got {s['new_models_trained']}")
    for mu in ("10", "50", "100"):
        fe = s["folded_equivalence"][mu]
        if fe["max_abs_diff_vs_slice"] > 1e-11:
            raise AssertionError(f"mu={mu} folded equivalence error too large: {fe['max_abs_diff_vs_slice']}")
        tr = s["e3_training"][f"E3_{mu}"]
        if tr["n_params"] != 4353:
            raise AssertionError(f"mu={mu} E3 param count mismatch: {tr['n_params']}")
        if sha256_file(Path(tr["best_ckpt"])) != tr["best_ckpt_sha256"]:
            raise AssertionError(f"mu={mu} E3 best ckpt SHA mismatch")
    with cp.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 6:
        raise AssertionError(f"Expected 6 CSV rows (3 E2_Folded + 3 E3), got {len(rows)}")
    return {"status": "PASS", "new_e3_models": 3, "folded_exact": True, "rows_verified": 6}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit_phase2g_run(args.run_dir), indent=2))
    print("Experiment 5B Phase 2G independent audit PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
