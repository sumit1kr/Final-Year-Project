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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.audit_exp5b_phase3c import run_audit as run_phase3c_audit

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

    # 3. Verify E3 checkpoints match sanitized public frozen architecture manifest
    man_pub = json.loads((pub_dir / "phase3" / "frozen_e3_architecture_manifest_public.json").read_text(encoding="utf-8"))
    for mu in ("10", "50", "100"):
        ckpt = ROOT / man_pub["checkpoints"][mu]["path"]
        if sha256_file(ckpt) != man_pub["checkpoints"][mu]["sha256"]:
            raise AssertionError(f"E3 checkpoint SHA mismatch for mu={mu}")
        if ":" in man_pub["checkpoints"][mu]["path"] or "\\" in man_pub["checkpoints"][mu]["path"]:
            raise AssertionError(f"Non-portable path in sanitized manifest for mu={mu}")

    # 4. Run full Phase 3C independent read-only audit against public Phase 3B files
    p3c_live = run_phase3c_audit(pub_dir / "phase3b", EST_PATH)
    inv = p3c_live["part1_inventory"]
    rk = p3c_live["part2_nfe_ranking"]
    assert inv["total_unique_configs"] == 144 and inv["analytical_configs"] == 72 and inv["e3_configs"] == 72
    assert inv["fd_configs_verified"] == 48 and inv["logged_measured_entries"] == 2160
    assert rk["groups"] == 24 and rk["non_tie_pairs"] == 333 and rk["pairwise_inversions"] == 62 and rk["fastest_in_set"] == 13

    # 5. Verify Phase 3D v1 preserved & Phase 3D v2 strict midpoint-nested final-two convergence
    p3d_v1 = json.loads((pub_dir / "phase3d" / "phase3d_accuracy_summary.json").read_text(encoding="utf-8"))
    assert p3d_v1["configs_validated"] == 144

    p3d_v2 = json.loads((pub_dir / "phase3d_v2" / "phase3d_v2_nested_summary.json").read_text(encoding="utf-8"))
    assert p3d_v2["configs_validated"] == 144
    assert p3d_v2["final_two_converged_count"] == 144
    assert p3d_v2["strict_midpoint_nesting_asserted"] is True
    assert p3d_v2["mu100_ana_2cyc_radau_vs_dop853_rel_l2"] < 1e-9
    for r in p3d_v2["validation_records"]:
        d = r["deltas"]
        if len(d) < 2 or not (d[-1] < 0.01 and d[-2] < 0.01):
            raise AssertionError(f"Phase 3D v2 failed final-two convergence: {r['config_id']} deltas={d}")

    return {
        "status": "PASS",
        "public_files_verified": len(lines),
        "e3_checkpoints_verified": 3,
        "phase3b_configs": 144,
        "phase3b_measured_solves": 2160,
        "phase3c_live_inversions": rk["pairwise_inversions"],
        "phase3d_v2_final_two_converged": 144,
        "mu100_ana_2cyc_radau_vs_dop853_rel_l2": p3d_v2["mu100_ana_2cyc_radau_vs_dop853_rel_l2"],
    }


def main() -> int:
    print(json.dumps(audit_public_exp5b(), indent=2))
    print("Unified Experiment 5B public audit PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
