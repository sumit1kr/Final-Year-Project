"""Unified Independent Read-Only Audit for Published Experiment 5B Evidence.

Runs purely from public repository evidence under experiments/logs/exp5b/
(ZERO dependency on private runs/ directories or untracked absolute-path manifests).
"""
from __future__ import annotations

import hashlib
import json
import math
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
EXPECTED_ORIG_MANIFEST_SHA = "c9ac0991ec23b0df8b2b30564b1610b454dd5bfa83b37e6b448c27fc0254ce90"
THRESHOLDS = (1e-2, 1e-3, 1e-4)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_public_exp5b(pub_dir: Path = PUB_DIR) -> dict[str, Any]:
    # 1. Verify hierarchical public_checksums.sha256
    chk_file = pub_dir / "public_checksums.sha256"
    lines = [ln.strip() for ln in chk_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    listed_rels: set[str] = set()
    for ln in lines:
        exp_h, rel = ln.split(maxsplit=1)
        if rel in listed_rels:
            raise AssertionError(f"Duplicate entry in public_checksums.sha256: {rel}")
        listed_rels.add(rel)
        fp = pub_dir / rel
        if not fp.exists():
            raise AssertionError(f"Missing public evidence file: {rel}")
        act_h = sha256_file(fp)
        if act_h != exp_h:
            raise AssertionError(f"SHA mismatch for {rel}: {act_h} != {exp_h}")
    if "phase3/frozen_e3_architecture_manifest.json" in listed_rels:
        raise AssertionError("Raw absolute-path manifest must not appear in public_checksums.sha256")

    # 2. Verify original manifest hash provenance sidecar & frozen Phase 4 estimator SHA-256
    sidecar_sha = (pub_dir / "phase3" / "frozen_e3_architecture_manifest.json.sha256").read_text(encoding="utf-8").strip().split()[0]
    if sidecar_sha != EXPECTED_ORIG_MANIFEST_SHA:
        raise AssertionError(f"Unexpected original manifest provenance SHA: {sidecar_sha}")
    if sha256_file(EST_PATH) != EXPECTED_EST_SHA:
        raise AssertionError("Frozen Phase 4 estimator SHA mismatch")

    # 3. Verify E3 checkpoints match sanitized public frozen architecture manifest
    man_pub = json.loads((pub_dir / "phase3" / "frozen_e3_architecture_manifest_public.json").read_text(encoding="utf-8"))
    for mu in ("10", "50", "100"):
        ckpt_rel = man_pub["checkpoints"][mu]["path"]
        if ":" in ckpt_rel or "\\" in ckpt_rel:
            raise AssertionError(f"Non-portable path in sanitized manifest for mu={mu}: {ckpt_rel}")
        ckpt = ROOT / ckpt_rel
        if sha256_file(ckpt) != man_pub["checkpoints"][mu]["sha256"]:
            raise AssertionError(f"E3 checkpoint SHA mismatch for mu={mu}")

    # 4. Run full Phase 3C independent read-only audit against public Phase 3B files
    p3b = json.loads((pub_dir / "phase3b" / "phase3b_full_summary.json").read_text(encoding="utf-8"))
    p3b_rows = p3b["rows"]
    p3c_live = run_phase3c_audit(pub_dir / "phase3b", EST_PATH)
    inv = p3c_live["part1_inventory"]
    rk = p3c_live["part2_nfe_ranking"]
    assert inv["total_unique_configs"] == 144 and inv["analytical_configs"] == 72 and inv["e3_configs"] == 72
    assert inv["fd_configs_verified"] == 48 and inv["logged_measured_entries"] == 2160
    assert rk["groups"] == 24 and rk["non_tie_pairs"] == 333 and rk["pairwise_inversions"] == 62 and rk["fastest_in_set"] == 13

    # 5. Verify Phase 3D v1 preserved & Phase 3D-v2 full parity + independent winner reconstruction
    p3d_v1 = json.loads((pub_dir / "phase3d" / "phase3d_accuracy_summary.json").read_text(encoding="utf-8"))
    assert p3d_v1["configs_validated"] == 144

    p3d_v2 = json.loads((pub_dir / "phase3d_v2" / "phase3d_v2_nested_summary.json").read_text(encoding="utf-8"))
    assert p3d_v2["configs_validated"] == 144
    assert p3d_v2["final_two_converged_count"] == 144
    assert p3d_v2["strict_midpoint_nesting_asserted"] is True
    assert p3d_v2["mu100_ana_2cyc_radau_vs_dop853_rel_l2"] < 1e-9

    v2_recs = p3d_v2["validation_records"]
    if len(v2_recs) != 144:
        raise AssertionError(f"Expected 144 Phase 3D-v2 records, got {len(v2_recs)}")
    v2_by_id = {r["config_id"]: r for r in v2_recs}
    if len(v2_by_id) != 144:
        raise AssertionError("Duplicate config_id entries in Phase 3D-v2")
    p3b_by_id = {r["config_id"]: r for r in p3b_rows}
    if set(v2_by_id.keys()) != set(p3b_by_id.keys()):
        raise AssertionError("Phase 3D-v2 config_id set does not match Phase 3B")

    max_fin2_delta = 0.0
    for cid, vr in v2_by_id.items():
        br = p3b_by_id[cid]
        deltas = vr["deltas"]
        if len(deltas) < 2:
            raise AssertionError(f"Fewer than 2 refinement deltas for {cid}")
        for d in deltas:
            if not isinstance(d, (int, float)) or not math.isfinite(d) or d < 0.0:
                raise AssertionError(f"Invalid refinement delta for {cid}: {d}")
        if not (deltas[-1] < 0.01 and deltas[-2] < 0.01):
            raise AssertionError(f"Phase 3D-v2 failed final-two convergence: {cid} deltas={deltas}")
        max_fin2_delta = max(max_fin2_delta, float(deltas[-1]), float(deltas[-2]))
        if vr["timed_nfev"] != br["reported_nfev"]:
            raise AssertionError(f"Timed NFE mismatch for {cid}: {vr['timed_nfev']} != {br['reported_nfev']}")
        if abs(float(vr["median_ms"]) - float(br["median_ms"])) > 1e-12:
            raise AssertionError(f"Median runtime mismatch for {cid}: {vr['median_ms']} != {br['median_ms']}")

    # Independently reconstruct all threshold eligibility changes & group winners
    elig_flips = 0
    winner_changes_reconstructed: dict[str, list[dict[str, str]]] = {}
    for thr in THRESHOLDS:
        tk = f"{thr:.0e}"
        winner_changes_reconstructed[tk] = []
        for mu in (10, 50, 100):
            for sys_n in ("analytical", "E3"):
                for tier in ("primary", "secondary"):
                    for hor in ("fixed_30", "two_cycle"):
                        gk = f"mu{mu}_{sys_n}_{tier}_{hor}"
                        grp = [r for r in p3b_rows if r["mu"] == mu and r["system"] == sys_n and r["tier"] == tier and r["horizon"] == hor]
                        eo = [r for r in grp if r["num_err_same_field_teval"] <= thr]
                        en = [r for r in grp if v2_by_id[r["config_id"]]["nested_tr_err"] <= thr]
                        for r in grp:
                            if (r["num_err_same_field_teval"] <= thr) != (v2_by_id[r["config_id"]]["nested_tr_err"] <= thr):
                                elig_flips += 1
                        wo = min(eo, key=lambda x: x["median_ms"])["solver_label"] if eo else "NONE"
                        wn = min(en, key=lambda x: x["median_ms"])["solver_label"] if en else "NONE"
                        stored = p3d_v2["group_winners"][tk][gk]
                        if stored["orig_300pt_winner"] != wo or stored["nested_v2_winner"] != wn or stored["nested_n_elig"] != len(en):
                            raise AssertionError(f"Stored winner mismatch at {tk} {gk}")
                        if wo != wn:
                            winner_changes_reconstructed[tk].append({"group": gk, "orig": wo, "nested_v2": wn})
        if winner_changes_reconstructed[tk] != p3d_v2["winner_changes_vs_300pt"][tk]:
            raise AssertionError(f"winner_changes_vs_300pt mismatch at {tk}")

    return {
        "status": "PASS",
        "public_files_verified": len(lines),
        "e3_checkpoints_verified": 3,
        "phase3b_configs": 144,
        "phase3b_measured_solves": 2160,
        "phase3c_live_inversions": rk["pairwise_inversions"],
        "phase3d_v2_final_two_converged": 144,
        "phase3d_v2_max_final_two_delta": max_fin2_delta,
        "phase3d_v2_eligibility_flips": elig_flips,
        "phase3d_v2_winner_changes_count": {k: len(v) for k, v in winner_changes_reconstructed.items()},
        "mu100_ana_2cyc_radau_vs_dop853_rel_l2": p3d_v2["mu100_ana_2cyc_radau_vs_dop853_rel_l2"],
    }


def main() -> int:
    print(json.dumps(audit_public_exp5b(), indent=2))
    print("Unified Experiment 5B public audit PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
