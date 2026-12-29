"""Experiment 4B Phase 2A preparation: verify P1A/P1B, fix B0 endpoints, freeze manifest."""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import experiments.stage1_exp4b_calibrate as p1

DEFAULT_ORIG_DIR = ROOT / "experiments" / "logs" / "exp4b" / "p1a"
DEFAULT_P1B_DIR = ROOT / "experiments" / "logs" / "exp4b" / "p1b"
DEFAULT_OUT_DIR = ROOT / "runs" / "exp4b_phase2a"
ORIG_DIR = DEFAULT_ORIG_DIR
P1B_DIR = DEFAULT_P1B_DIR
OUT_DIR = DEFAULT_OUT_DIR


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare() -> tuple[Path, Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    orig = json.loads((ORIG_DIR / "exp4b_calibration_results.json").read_text(encoding="utf-8"))
    p1b = json.loads((P1B_DIR / "exp4b_p1b_results.json").read_text(encoding="utf-8"))
    frozen = json.loads((P1B_DIR / "frozen_refinement_protocol.json").read_text(encoding="utf-8"))

    orig_recs = orig["records"]
    new_recs = p1b["new_records"]
    assert len(orig_recs) == 72
    assert len(new_recs) == 63
    orig_primary = [r for r in orig_recs if r["group"] == "primary"]
    orig_lin = [r for r in orig_recs if r["group"] == "diagnostic_rk4_linear"]
    all_primary = orig_primary + new_recs
    assert len(orig_primary) == 52 and len(orig_lin) == 20 and len(all_primary) == 115

    # Verify all trajectories, checkpoint hashes, and NFE identities
    for folder, recs in ((ORIG_DIR / "trajectories", orig_recs), (P1B_DIR / "trajectories", new_recs)):
        for r in recs:
            assert (folder / f"{r['candidate_id']}.npz").is_file(), f"Missing {r['candidate_id']}.npz"
            exp_sha = p1.SYSTEM_CONFIGS[r["system_key"]]["expected_sha256"]
            assert r["checkpoint_sha256"] == exp_sha
            nfe = r["total_measured_nfe"]
            if r["solver_name"] == "rk4":
                exp = 4 * r["actual_internal_steps"] + (0 if r["interp"] == "linear" else (r["output_grid_length"] - 1))
            elif r["solver_name"] == "dopri5":
                exp = 2 + 6 * (r["accepted_steps"] + r["rejected_steps"])
            else:
                exp = 2 + 13 * (r["accepted_steps"] + r["rejected_steps"])
            assert nfe == exp, f"NFE mismatch {r['candidate_id']}: {nfe} != {exp}"

    # Verify Method B endpoint floating-point boundary correction (WITHOUT modifying frozen protocol)
    b0_report: dict[str, Any] = {}
    for skey in ("lv", "fhn"):
        ov = orig["overlaps_rk4_cubic"][skey]
        exact_lo = float(ov["overlap_low_rel_l2"])
        exact_hi = float(ov["overlap_high_rel_l2"])
        log_targets = [float(t) for t in frozen["locked_targets_unrounded"][skey]]
        exact_targets = [exact_lo, log_targets[1], log_targets[2], log_targets[3], exact_hi]

        orig_b0 = p1.list_method_b_eligible(all_primary, skey, log_targets[0], rk4_interp="cubic")
        corr_b0 = p1.list_method_b_eligible(all_primary, skey, exact_targets[0], rk4_interp="cubic")
        orig_b4 = p1.list_method_b_eligible(all_primary, skey, log_targets[4], rk4_interp="cubic")
        corr_b4 = p1.list_method_b_eligible(all_primary, skey, exact_targets[4], rk4_interp="cubic")

        b0_report[skey] = {
            "exact_overlap_low": exact_lo,
            "log_reconstructed_b0": log_targets[0],
            "b0_ulp_diff": exact_lo - log_targets[0],
            "exact_overlap_high": exact_hi,
            "log_reconstructed_b4": log_targets[4],
            "b4_ulp_diff": exact_hi - log_targets[4],
            "orig_b0_counts": {k: len(v) for k, v in orig_b0["eligible_by_solver"].items()},
            "corrected_b0_counts": {k: len(v) for k, v in corr_b0["eligible_by_solver"].items()},
            "orig_b4_counts": {k: len(v) for k, v in orig_b4["eligible_by_solver"].items()},
            "corrected_b4_counts": {k: len(v) for k, v in corr_b4["eligible_by_solver"].items()},
            "corrected_eligible_all_budgets": [
                p1.list_method_b_eligible(all_primary, skey, t, rk4_interp="cubic")
                for t in exact_targets
            ],
        }
        print(
            f"[METHOD B FIX {skey.upper()}] b0_diff={exact_lo - log_targets[0]:.3e} | "
            f"orig_b0={b0_report[skey]['orig_b0_counts']} -> corr_b0={b0_report[skey]['corrected_b0_counts']}"
        )

    b_fix_path = OUT_DIR / "method_b_endpoint_correction.json"
    b_fix_path.write_text(json.dumps(b0_report, indent=2) + "\n", encoding="utf-8")

    # Recompute Method A +-10% matching independently from full-precision primary pool
    rec_by_id = {r["candidate_id"]: r for r in all_primary}
    matched_groups: list[dict[str, Any]] = []
    configs: list[dict[str, Any]] = []
    excluded_groups: list[dict[str, Any]] = []

    for skey in ("lv", "fhn"):
        scfg = p1.SYSTEM_CONFIGS[skey]
        for tidx, target in enumerate(frozen["locked_targets_unrounded"][skey]):
            g = p1.select_method_a_log_matched(all_primary, skey, float(target), rel_tol=0.10, rk4_interp="cubic")
            gid = f"{skey}_T{tidx}"
            if not g["complete_match"]:
                excluded_groups.append({"group_id": gid, "system_key": skey, "target_idx": tidx, "target_rel_l2": target, "match": g})
                continue
            matched_groups.append({
                "group_id": gid,
                "system_key": skey,
                "target_idx": tidx,
                "target_rel_l2": float(target),
                "max_min_error_ratio": float(g["max_min_error_ratio"]),
                "relative_deviations": g["relative_deviations"],
                "candidate_ids": g["selected"],
            })
            for solver in ("rk4", "dopri5", "dopri8"):
                cid = g["selected"][solver]
                r = rec_by_id[cid]
                configs.append({
                    "config_id": f"p2a_{gid}_{solver}",
                    "group_id": gid,
                    "system_key": skey,
                    "system_name": scfg["system_name"],
                    "target_idx": tidx,
                    "target_rel_l2": float(target),
                    "solver_name": solver,
                    "precision": "float64",
                    "interp": r["interp"],
                    "requested_internal_steps": r["requested_internal_steps"],
                    "actual_internal_steps": r["actual_internal_steps"],
                    "step_size": r["step_size"],
                    "rtol": r["rtol"],
                    "atol": r["atol"],
                    "y0": list(scfg["y0"]),
                    "t_start": scfg["t_start"],
                    "t_end": scfg["t_end"],
                    "num_output_points": scfg["num_output_points"],
                    "checkpoint_path": scfg["checkpoint_path"],
                    "checkpoint_sha256": r["checkpoint_sha256"],
                    "calib_candidate_id": cid,
                    "calib_origin": r.get("origin", "phase1_initial"),
                    "calib_num_rel_l2": r["num_rel_l2"],
                    "calib_phys_rel_l2": r["phys_rel_l2"],
                    "calib_integration_nfe": r["integration_nfe"],
                    "calib_interpolation_nfe": r["interpolation_nfe"],
                    "calib_total_nfe": r["total_measured_nfe"],
                    "calib_accepted_steps": r["accepted_steps"],
                    "calib_rejected_steps": r["rejected_steps"],
                })

    assert len(matched_groups) == 9, f"Expected 9 complete groups, got {len(matched_groups)}"
    assert len(configs) == 27, f"Expected 27 configs, got {len(configs)}"
    assert len(excluded_groups) == 1 and excluded_groups[0]["group_id"] == "lv_T3"

    manifest = {
        "schema_version": "exp4b_p2a_manifest_v1",
        "experiment": "STAGE_1_EXP4B_PHASE2A_METHOD_A_PRIMARY",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "primary_rel_tol": 0.10,
        "group_count": len(matched_groups),
        "config_count": len(configs),
        "warmup_runs_per_config": 20,
        "measured_runs_per_config": 15,
        "total_warmups": 540,
        "total_measured_solves": 405,
        "total_benchmark_solves": 945,
        "source_evidence": {
            "phase1_dir": ORIG_DIR.as_posix(),
            "phase1b_dir": P1B_DIR.as_posix(),
            "phase1_json_sha256": sha256_file(ORIG_DIR / "exp4b_calibration_results.json"),
            "phase1b_json_sha256": sha256_file(P1B_DIR / "exp4b_p1b_results.json"),
            "frozen_protocol_sha256": sha256_file(P1B_DIR / "frozen_refinement_protocol.json"),
        },
        "references": orig["references"],
        "excluded_unmatched_groups": excluded_groups,
        "matched_groups": matched_groups,
        "configs": configs,
    }
    manifest_path = OUT_DIR / "locked_method_a_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    msha = sha256_file(manifest_path)
    (OUT_DIR / "locked_method_a_manifest.sha256").write_text(f"{msha}  locked_method_a_manifest.json\n", encoding="utf-8")
    print(f"[MANIFEST] Frozen 9 groups, 27 configs -> {manifest_path}")
    print(f"[MANIFEST] SHA-256: {msha}")
    return manifest_path, b_fix_path


def main(argv: list[str] | None = None) -> int:
    import argparse
    global ORIG_DIR, P1B_DIR, OUT_DIR
    ap = argparse.ArgumentParser(description="Prepare Experiment 4B Phase 2A Method A manifest.")
    ap.add_argument("--orig-dir", type=Path, default=DEFAULT_ORIG_DIR)
    ap.add_argument("--p1b-dir", type=Path, default=DEFAULT_P1B_DIR)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--dry-run", action="store_true", help="Verify input files without writing manifests.")
    args = ap.parse_args(argv)
    ORIG_DIR = args.orig_dir.resolve()
    P1B_DIR = args.p1b_dir.resolve()
    OUT_DIR = args.output_dir.resolve()
    if args.dry_run:
        orig = json.loads((ORIG_DIR / "exp4b_calibration_results.json").read_text(encoding="utf-8"))
        p1b = json.loads((P1B_DIR / "exp4b_p1b_results.json").read_text(encoding="utf-8"))
        print(json.dumps({
            "dry_run": True,
            "orig_records": len(orig["records"]),
            "p1b_new_records": len(p1b["new_records"]),
            "total_primary_pool": p1b["total_primary_pool"],
        }, indent=2))
        return 0
    prepare()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
