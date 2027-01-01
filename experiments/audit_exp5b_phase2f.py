"""Independent Read-Only Audit for Experiment 5B Phase 2F."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_phase2f_run(run_dir: Path) -> dict[str, Any]:
    sp = run_dir / "phase2f_summary.json"
    s = json.loads(sp.read_text(encoding="utf-8"))
    for line in (run_dir / "checksums.sha256").read_text(encoding="utf-8").strip().splitlines():
        h, fn = line.split()
        if sha256_file(run_dir / fn) != h:
            raise AssertionError(f"Checksum mismatch for {fn}")
    if sorted(s["by_mu"].keys(), key=int) != ["10", "50", "100"]:
        raise AssertionError("Expected mu = 10, 50, 100")
    out = {}
    for mu in ("10", "50", "100"):
        r = s["by_mu"][mu]
        e = r["extended_6cyc"]
        if e["lrn_num_up_crossings"] < 2:
            raise AssertionError(f"mu={mu}: insufficient crossings to measure period")
        out[mu] = {
            "lrn_periods_measured": len(e["lrn_periods"]),
            "signed_period_err_pct": round(e["signed_period_error_pct"], 3),
            "pnorm_x_rel_l2": round(r["timing_waveform_decomp"]["period_normalized_x_rel_l2"], 4),
            "slice_period_err_pct": round(r["zero_v_slice_diagnostic"]["signed_period_error_pct"], 3),
        }
    return {"status": "PASS", "verified": out}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit_phase2f_run(args.run_dir), indent=2))
    print("Experiment 5B Phase 2F independent audit PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
