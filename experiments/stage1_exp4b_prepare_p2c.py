"""Experiment 4B Phase 2C Preparation: audit Phase 2B, build supplementary min-NFE
manifest, and freeze the final analysis protocol BEFORE Phase 2C timing."""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

P2B_DIR = ROOT / "experiments" / "logs" / "exp4b" / "p2b"
ELIG_PATH = P2B_DIR / "frozen_method_b_eligibility_manifest.json"
P2B_RES_PATH = P2B_DIR / "exp4b_p2b_prelim_results.json"
ORIG_P2C_PATH = P2B_DIR / "locked_phase2c_manifest.json"
OUT_DIR = ROOT / "runs" / "exp4b_phase2c"

EXPECTED_ORIG_SHA = "38e26e9117ff3a8750a71773f6d0845ce26e34352e232425b8eb3634885fe417"
PHASE2C_ORDER_SEED = 777
BOOTSTRAP_SEED = 42
BOOTSTRAP_B = 2000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Verify original locked manifest SHA-256 unchanged
    actual_sha = sha256_file(ORIG_P2C_PATH)
    assert actual_sha == EXPECTED_ORIG_SHA, f"Manifest SHA mismatch: {actual_sha} != {EXPECTED_ORIG_SHA}"

    elig = json.loads(ELIG_PATH.read_text(encoding="utf-8"))
    p2b = json.loads(P2B_RES_PATH.read_text(encoding="utf-8"))
    orig_p2c = json.loads(ORIG_P2C_PATH.read_text(encoding="utf-8"))

    # 2. Audit Phase 2B evidence
    recs = p2b["records"]
    assert len(recs) == 105, f"Expected 105, got {len(recs)}"
    lv_cnt = sum(1 for r in recs if r["system_key"] == "lv")
    fhn_cnt = sum(1 for r in recs if r["system_key"] == "fhn")
    assert lv_cnt == 55 and fhn_cnt == 50, f"Expected LV=55 FHN=50, got LV={lv_cnt} FHN={fhn_cnt}"
    assert len({r["candidate_id"] for r in recs}) == 105
    total_obs = 0
    for r in recs:
        assert r["status"] == "SUCCESS"
        assert len(r["raw_runtimes_ms"]) == 7 and len(r["raw_nfes"]) == 7
        assert len(set(r["raw_nfes"])) == 1
        assert math.isclose(statistics.median(r["raw_runtimes_ms"]), r["prelim_runtime_ms_median"], abs_tol=1e-4)
        total_obs += 7
    assert total_obs == 735
    assert elig["total_planned_warmups"] == 1050

    rec_by_id = {r["candidate_id"]: r for r in recs}

    # Verify original 30-config manifest matches min prelim median RT per (system, solver, budget)
    assert orig_p2c["config_count"] == 30
    assert orig_p2c["unique_selected_candidates"] == 30
    for skey in ("lv", "fhn"):
        for bmeta in elig["budgets_meta"][skey]:
            bidx = bmeta["budget_idx"]
            budget = bmeta["error_budget"]
            for sv in ("rk4", "dopri5", "dopri8"):
                pool = [rec_by_id[cid] for cid in bmeta["eligible_by_solver"][sv]]
                for r in pool:
                    assert r["calib_num_rel_l2"] <= budget, f"{r['candidate_id']} exceeds budget {budget}"
                best = min(pool, key=lambda r: (r["prelim_runtime_ms_median"], r["calib_num_rel_l2"], r["candidate_id"]))
                man_sel = orig_p2c["selections"][skey][bidx]["selected"][sv]["candidate_id"]
                assert man_sel == best["candidate_id"], f"Mismatch {skey} B{bidx} {sv}: {man_sel} != {best['candidate_id']}"

    print(f"[AUDIT P2B] 105 unique (LV={lv_cnt}, FHN={fhn_cnt}), 1050 warmups, 735 obs, SHA={actual_sha[:12]}... PASSED.")

    # 3. Supplementary minimum-total-NFE selection comparison (post-P2B, pre-P2C)
    orig_ids = {c["candidate_id"] for c in orig_p2c["configs"]}
    policy_selections = {}
    supp_candidates: dict[str, dict[str, Any]] = {}

    for skey in ("lv", "fhn"):
        policy_selections[skey] = []
        for bmeta in elig["budgets_meta"][skey]:
            bidx = bmeta["budget_idx"]
            budget = bmeta["error_budget"]
            # Full eligible pool across all 3 solvers
            full_pool = [
                rec_by_id[cid]
                for sv in ("rk4", "dopri5", "dopri8")
                for cid in bmeta["eligible_by_solver"][sv]
            ]
            # Policy A: min total NFE (tie-break: num_rel_l2, candidate_id) — NO runtime consulted
            pol_a = min(full_pool, key=lambda r: (r["calib_total_nfe"], r["calib_num_rel_l2"], r["candidate_id"]))
            # Policy B: min preliminary median runtime across eligible pool
            pol_b = min(full_pool, key=lambda r: (r["prelim_runtime_ms_median"], r["calib_num_rel_l2"], r["candidate_id"]))

            for cand in (pol_a, pol_b):
                if cand["candidate_id"] not in orig_ids and cand["candidate_id"] not in supp_candidates:
                    supp_candidates[cand["candidate_id"]] = {
                        "candidate_id": cand["candidate_id"],
                        "system_key": cand["system_key"],
                        "solver_name": cand["solver_name"],
                        "interp": cand["interp"],
                        "step_size": cand["step_size"],
                        "rtol": cand["rtol"],
                        "atol": cand["atol"],
                        "calib_num_rel_l2": cand["calib_num_rel_l2"],
                        "calib_total_nfe": cand["calib_total_nfe"],
                        "prelim_median_ms": cand["prelim_runtime_ms_median"],
                        "checkpoint_path": cand["checkpoint_path"],
                        "checkpoint_sha256": cand["checkpoint_sha256"],
                        "source": "supplementary_min_nfe_or_pool_best",
                    }

            policy_selections[skey].append({
                "budget_idx": bidx,
                "error_budget": budget,
                "policy_a_min_nfe": {
                    "candidate_id": pol_a["candidate_id"],
                    "solver_name": pol_a["solver_name"],
                    "nfe": pol_a["calib_total_nfe"],
                    "num_rel_l2": pol_a["calib_num_rel_l2"],
                    "in_orig_30": pol_a["candidate_id"] in orig_ids,
                },
                "policy_b_min_prelim_rt": {
                    "candidate_id": pol_b["candidate_id"],
                    "solver_name": pol_b["solver_name"],
                    "nfe": pol_b["calib_total_nfe"],
                    "num_rel_l2": pol_b["calib_num_rel_l2"],
                    "prelim_median_ms": pol_b["prelim_runtime_ms_median"],
                    "in_orig_30": pol_b["candidate_id"] in orig_ids,
                },
                "policies_agree": pol_a["candidate_id"] == pol_b["candidate_id"],
            })

    supp_manifest = {
        "schema_version": "exp4b_p2c_supp_v1",
        "note": "Additional analysis designed after Phase 2B and before Phase 2C final measurements. Original 30-config manifest untouched.",
        "original_30_manifest_sha256": actual_sha,
        "additional_unique_candidate_count": len(supp_candidates),
        "policy_tie_breaking": {
            "policy_a_min_nfe": "(calib_total_nfe, calib_num_rel_l2, candidate_id)",
            "policy_b_min_prelim_rt": "(prelim_runtime_ms_median, calib_num_rel_l2, candidate_id)",
        },
        "additional_candidates": list(supp_candidates.values()),
        "policy_selections": policy_selections,
    }
    supp_path = OUT_DIR / "supplementary_min_nfe_manifest.json"
    supp_path.write_text(json.dumps(supp_manifest, indent=2) + "\n", encoding="utf-8")
    supp_sha = sha256_file(supp_path)

    total_unique = 30 + len(supp_candidates)
    print(f"[SUPP] Additional unique candidates: {len(supp_candidates)} -> Total unique execution workload: {total_unique} ({total_unique*20} warmups, {total_unique*15} measured solves)")
    for skey in ("lv", "fhn"):
        for ps in policy_selections[skey]:
            pa, pb = ps["policy_a_min_nfe"], ps["policy_b_min_prelim_rt"]
            print(f"  {skey.upper()} B{ps['budget_idx']}: A={pa['solver_name']}({pa['nfe']}NFE, in30={pa['in_orig_30']}) | B={pb['solver_name']}({pb['nfe']}NFE, {pb['prelim_median_ms']:.2f}ms, in30={pb['in_orig_30']}) | agree={ps['policies_agree']}")

    # 4. Freeze final analysis protocol BEFORE Phase 2C execution
    protocol = {
        "schema_version": "exp4b_p2c_analysis_protocol_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "original_manifest_sha256": actual_sha,
        "supplementary_manifest_sha256": supp_sha,
        "original_config_count": 30,
        "supplementary_unique_count": len(supp_candidates),
        "total_unique_execution_count": total_unique,
        "warmup_runs_per_config": 20,
        "measured_runs_per_config": 15,
        "total_warmups": total_unique * 20,
        "total_measured_solves": total_unique * 15,
        "total_solves": total_unique * 35,
        "phase2c_order_seed": PHASE2C_ORDER_SEED,
        "phase2b_order_seed": 2026,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_resamples": BOOTSTRAP_B,
        "practical_sensitivity_thresholds_pct": [1.0, 2.0, 5.0],
        "iqr_high_variability_threshold": 0.10,
        "pairwise_direction": "s2 - s1 for pairs (rk4, dopri5), (rk4, dopri8), (dopri5, dopri8)",
        "penalty_formula": "100 * (runtime_of_min_NFE_solver / fastest_evaluated_runtime - 1)",
    }
    proto_path = OUT_DIR / "frozen_phase2c_analysis_protocol.json"
    proto_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"[PROTOCOL] Frozen -> {proto_path} (SHA-256: {sha256_file(proto_path)[:12]}...)")


def main(argv: list[str] | None = None) -> int:
    import argparse
    global P2B_DIR, ELIG_PATH, P2B_RES_PATH, ORIG_P2C_PATH, OUT_DIR
    ap = argparse.ArgumentParser(description="Prepare Experiment 4B Phase 2C manifests.")
    ap.add_argument("--p2b-dir", type=Path, default=P2B_DIR)
    ap.add_argument("--output-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--dry-run", action="store_true", help="Verify Phase 2B inputs without writing manifests.")
    args = ap.parse_args(argv)
    P2B_DIR = args.p2b_dir.resolve()
    ELIG_PATH = P2B_DIR / "frozen_method_b_eligibility_manifest.json"
    P2B_RES_PATH = P2B_DIR / "exp4b_p2b_prelim_results.json"
    ORIG_P2C_PATH = P2B_DIR / "locked_phase2c_manifest.json"
    OUT_DIR = args.output_dir.resolve()
    if args.dry_run:
        orig_p2c = json.loads(ORIG_P2C_PATH.read_text(encoding="utf-8"))
        p2b_res = json.loads(P2B_RES_PATH.read_text(encoding="utf-8"))
        print(json.dumps({
            "dry_run": True,
            "p2b_candidate_count": p2b_res["candidate_count"],
            "locked_p2c_config_count": len(orig_p2c["configs"]),
        }, indent=2))
        return 0
    prepare()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
