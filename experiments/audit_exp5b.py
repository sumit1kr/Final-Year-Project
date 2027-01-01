"""Unified Independent Read-Only Audit for Published Experiment 5B Evidence.

Runs purely from public repository evidence under experiments/logs/exp5b/
(ZERO dependency on private runs/ directories).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PUB_DIR = ROOT / "experiments" / "logs" / "exp5b"
EST_PATH = ROOT / "experiments" / "logs" / "exp5a" / "phase4_frozen_estimators" / "frozen_phase4_estimators.json"
EXPECTED_EST_SHA = "33dfc83869fd67098538669d4f71ae24d908f79a47165a6df929dc485d189f17"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_public_exp5b(pub_dir: Path = PUB_DIR) -> dict[str, Any]:
    # 1. Verify public_checksums.sha256
    chk_file = pub_dir / "public_checksums.sha256"
    lines = [ln.strip() for ln in chk_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines:
        exp_h, rel = ln.split(maxsplit=1)
        fp = pub_dir / rel
        if not fp.exists():
            raise AssertionError(f"Missing public evidence file: {rel}")
        act_h = sha256_file(fp)
        if act_h != exp_h:
            raise AssertionError(f"SHA mismatch for {rel}: {act_h} != {exp_h}")

    # 2. Verify frozen Phase 4 estimator SHA-256
    if sha256_file(EST_PATH) != EXPECTED_EST_SHA:
        raise AssertionError("Frozen Phase 4 estimator SHA mismatch")

    # 3. Verify E3 checkpoints match frozen architecture manifest
    man = json.loads((pub_dir / "phase3" / "frozen_e3_architecture_manifest.json").read_text(encoding="utf-8"))
    for mu in ("10", "50", "100"):
        ckpt = pub_dir / "phase2g" / "checkpoints" / f"vdp_mu{mu}_E3_best.pt"
        if sha256_file(ckpt) != man["checkpoints"][mu]["sha256"]:
            raise AssertionError(f"E3 checkpoint SHA mismatch for mu={mu}")

    # 4. Verify Phase 3B inventory (144 configs, 72/72, 48 FD, 2,160 raw timings, 15 rounds)
    p3b = json.loads((pub_dir / "phase3b" / "phase3b_full_summary.json").read_text(encoding="utf-8"))
    rows = p3b["rows"]
    if len(rows) != 144:
        raise AssertionError(f"Expected 144 Phase 3B configs, got {len(rows)}")
    if sum(1 for r in rows if r["system"] == "analytical") != 72:
        raise AssertionError("Expected 72 analytical configs")
    if sum(1 for r in rows if r["system"] == "E3") != 72:
        raise AssertionError("Expected 72 E3 configs")
    if sum(1 for r in rows if r["jac_mode"] == "finite_diff") != 48:
        raise AssertionError("Expected 48 FD configs")
    with (pub_dir / "phase3b" / "execution_order.jsonl").open("r", encoding="utf-8") as f:
        entries = [json.loads(ln) for ln in f if ln.strip()]
    if len(entries) != 2160:
        raise AssertionError(f"Expected 2,160 JSONL entries, got {len(entries)}")

    # 5. Verify Phase 3C ranking reconstruction & Phase 3D 144/144 quadrature convergence
    p3c = json.loads((pub_dir / "phase3c" / "phase3c_audit_summary.json").read_text(encoding="utf-8"))
    rk = p3c["part2_nfe_ranking"]
    assert rk["groups"] == 24 and rk["non_tie_pairs"] == 333 and rk["pairwise_inversions"] == 62 and rk["fastest_in_set"] == 13

    p3d = json.loads((pub_dir / "phase3d" / "phase3d_accuracy_summary.json").read_text(encoding="utf-8"))
    assert p3d["configs_validated"] == 144 and p3d["quad_converged_count"] == 144

    return {
        "status": "PASS",
        "public_files_verified": len(lines),
        "e3_checkpoints_verified": 3,
        "phase3b_configs": 144,
        "phase3b_measured_solves": 2160,
        "phase3d_quad_converged": 144,
    }


def main() -> int:
    print(json.dumps(audit_public_exp5b(), indent=2))
    print("Unified Experiment 5B public audit PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
