"""Stage 1 Experiment 4B — Phase 1B: Deterministic Adaptive Accuracy Refinement.

Loads and verifies the preserved 72-configuration Phase 1 calibration evidence
(never modifying it), locks the exact original 5 LV + 5 FHN targets in a frozen
protocol file, and performs deterministic, accuracy-only adaptive refinement to
find +-10% (primary), +-25% (secondary), and +-50% (exploratory) matched
three-solver groups across RK4 (cubic), Dopri5, and Dopri8.

Strictly UNTIMED (zero runtime selection, zero min-NFE runtime proxy).
"""

from __future__ import annotations

import os

for _env_var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import torch
import torchdiffeq

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import experiments.stage1_exp4b_calibrate as p1

DEFAULT_ORIG_CALIB_DIR = ROOT_DIR / "experiments" / "logs" / "exp4b" / "p1a"
DEFAULT_OUT_ROOT = ROOT_DIR / "runs" / "exp4b_calib_p1b"
ORIG_CALIB_DIR = DEFAULT_ORIG_CALIB_DIR
OUT_ROOT = DEFAULT_OUT_ROOT
MAX_EXTRA_PER_PAIR = 12
PRIMARY_REL_TOL = 0.10
SECONDARY_REL_TOL = 0.25
EXPLORATORY_REL_TOL = 0.50


def verify_original_72(orig_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    data = json.loads((orig_dir / "exp4b_calibration_results.json").read_text(encoding="utf-8"))
    recs = data["records"]
    assert len(recs) == 72, f"Expected 72 records, got {len(recs)}"

    traj_dir = orig_dir / "trajectories"
    nfe_mismatches = []
    for r in recs:
        sv = r["solver_name"]
        nfe = r["total_measured_nfe"]
        if sv == "rk4":
            exp = 4 * r["actual_internal_steps"] + (0 if r["interp"] == "linear" else (r["output_grid_length"] - 1))
        elif sv == "dopri5":
            exp = 2 + 6 * (r["accepted_steps"] + r["rejected_steps"])
        elif sv == "dopri8":
            exp = 2 + 13 * (r["accepted_steps"] + r["rejected_steps"])
        else:
            raise AssertionError(f"Unknown solver: {sv}")
        if nfe != exp:
            nfe_mismatches.append((r["candidate_id"], nfe, exp))
        assert (traj_dir / f"{r['candidate_id']}.npz").is_file(), f"Missing trajectory npz: {r['candidate_id']}"
        expected_sha = p1.SYSTEM_CONFIGS[r["system_key"]]["expected_sha256"]
        assert r["checkpoint_sha256"] == expected_sha, f"Checkpoint SHA mismatch on {r['candidate_id']}"
        assert p1.sha256_file(ROOT_DIR / p1.SYSTEM_CONFIGS[r["system_key"]]["checkpoint_path"]) == expected_sha

    assert not nfe_mismatches, f"NFE identity mismatches: {nfe_mismatches}"

    refs: dict[str, dict[str, np.ndarray]] = {}
    for skey in ("lv", "fhn"):
        npz = np.load(traj_dir / f"ref_{skey}_float64.npz")
        refs[skey] = {"t_eval": npz["t_eval"], "y_phys": npz["y_phys"], "y_neural": npz["y_neural"]}

    print(f"[VERIFY] All 72 original records, 72 trajectories, 2 checkpoints, and all 4 NFE identities PASSED.")
    return data, recs, refs


def _eval_candidate(
    skey: str,
    solver: str,
    param_val: int | float,
    vf64: torch.nn.Module,
    ckpt_sha: str,
    ref: dict[str, np.ndarray],
    ref_conv_rel_l2: float,
    traj_out_dir: Path,
    origin: str,
) -> dict[str, Any]:
    scfg = p1.SYSTEM_CONFIGS[skey]
    horizon = scfg["t_end"] - scfg["t_start"]
    n_out = scfg["num_output_points"]
    cf = p1.CalibrationFunc(vf64)
    y0 = torch.tensor(scfg["y0"], dtype=torch.float64)
    t_eval = torch.tensor(ref["t_eval"], dtype=torch.float64)

    if solver == "rk4":
        n_steps = int(param_val)
        h = horizon / n_steps
        actual_steps = p1.compute_actual_rk4_steps(scfg["t_start"], scfg["t_end"], h)
        int_nfe, interp_nfe, exp_tot = p1.expected_rk4_nfe(actual_steps, n_out, "cubic")
        cid = f"exp4b_{skey}_rk4_cubic_n{n_steps}"
        meta = {
            "candidate_id": cid, "group": "primary", "origin": origin,
            "system_key": skey, "solver_name": "rk4", "precision": "float64",
            "interp": "cubic", "requested_internal_steps": n_steps,
            "actual_internal_steps": actual_steps, "step_size": h,
            "output_grid_length": n_out, "rtol": None, "atol": None,
        }
        call = lambda: torchdiffeq.odeint(cf, y0, t_eval, method="rk4", options={"step_size": h, "interp": "cubic"})
    else:
        rtol = float(param_val)
        atol = rtol * 0.01
        cid = f"exp4b_{skey}_{solver}_rtol{rtol:.6e}_atol{atol:.6e}"
        meta = {
            "candidate_id": cid, "group": "primary", "origin": origin,
            "system_key": skey, "solver_name": solver, "precision": "float64",
            "interp": None, "requested_internal_steps": None,
            "actual_internal_steps": None, "step_size": None,
            "output_grid_length": n_out, "rtol": rtol, "atol": atol,
        }
        call = lambda: torchdiffeq.odeint(
            cf, y0, t_eval, method=solver, rtol=rtol, atol=atol, options={"max_num_steps": p1.MAX_NUM_STEPS}
        )

    try:
        cf.reset()
        with torch.inference_mode():
            sol = call()
        if solver == "rk4":
            assert cf.nfe == exp_tot, f"{cid}: {cf.nfe} != {exp_tot}"
        else:
            factor = 6 if solver == "dopri5" else 13
            exp_tot = 2 + factor * (cf.accepted_steps + cf.rejected_steps)
            assert cf.nfe == exp_tot, f"{cid}: {cf.nfe} != {exp_tot}"
            int_nfe, interp_nfe = cf.nfe, 0

        y_pred = sol.detach().cpu().numpy().astype(np.float64)
        np.savez_compressed(traj_out_dir / f"{cid}.npz", t_eval=ref["t_eval"], y_pred=y_pred)
        num_err = p1.compute_error_metrics(y_pred, ref["y_neural"])
        phys_err = p1.compute_error_metrics(y_pred, ref["y_phys"])
        all_finite = bool(np.all(np.isfinite(y_pred)))
        blowup = (not all_finite) or (math.isfinite(num_err["rel_l2"]) and num_err["rel_l2"] >= p1.STABILITY_REL_L2_CUTOFF)
        return {
            **meta,
            "checkpoint_sha256": ckpt_sha,
            "status": "SUCCESS",
            "all_finite": all_finite,
            "numerical_blowup_flag": blowup,
            "integration_nfe": int(int_nfe),
            "interpolation_nfe": int(interp_nfe),
            "total_measured_nfe": int(cf.nfe),
            "accepted_steps": int(cf.accepted_steps) if solver != "rk4" else None,
            "rejected_steps": int(cf.rejected_steps) if solver != "rk4" else None,
            "num_mse": num_err["mse"],
            "num_rel_l2": num_err["rel_l2"],
            "num_linf": num_err["linf"],
            "phys_mse": phys_err["mse"],
            "phys_rel_l2": phys_err["rel_l2"],
            "phys_linf": phys_err["linf"],
            "ref_resolution_limited": bool(math.isfinite(num_err["rel_l2"]) and num_err["rel_l2"] < 10.0 * ref_conv_rel_l2),
            "failure_reason": None,
        }
    except Exception as exc:
        return {
            **meta,
            "checkpoint_sha256": ckpt_sha,
            "status": "FAILED",
            "all_finite": False,
            "numerical_blowup_flag": True,
            "integration_nfe": None,
            "interpolation_nfe": None,
            "total_measured_nfe": int(cf.nfe),
            "accepted_steps": None,
            "rejected_steps": None,
            "num_mse": float("nan"),
            "num_rel_l2": float("nan"),
            "num_linf": float("nan"),
            "phys_mse": float("nan"),
            "phys_rel_l2": float("nan"),
            "phys_linf": float("nan"),
            "ref_resolution_limited": False,
            "failure_reason": f"{type(exc).__name__}: {exc}",
        }


def _param_key(solver: str, val: int | float) -> str:
    return f"n={int(val)}" if solver == "rk4" else f"rtol={float(val):.8e}"


def _propose_next_param(
    solver: str,
    pts: list[tuple[float, float]],
    target: float,
    tried_keys: set[str],
    lo_bound: float,
    hi_bound: float,
) -> int | float | None:
    """Deterministic local log-log interpolation + safeguarded midpoint fallback.

    pts: list of (param_value, num_rel_l2) for valid positive finite points.
    For rk4: param_value = internal_steps (integer).
    For dopri5/dopri8: param_value = rtol (float).
    """
    if len(pts) < 2:
        return None
    log_t = math.log10(target)
    # Sort by param value
    pts_s = sorted(pts, key=lambda p: p[0])

    # Find all sign-change brackets around target in log-error space
    brackets = []
    for a, b in zip(pts_s[:-1], pts_s[1:]):
        if a[1] <= 0 or b[1] <= 0:
            continue
        da = math.log10(a[1]) - log_t
        db = math.log10(b[1]) - log_t
        if (da <= 0 <= db) or (db <= 0 <= da):
            width = abs(math.log10(b[0]) - math.log10(a[0]))
            brackets.append((width, a, b))

    # Pick tightest bracket deterministically
    if brackets:
        brackets.sort(key=lambda x: (x[0], x[1][0], x[2][0]))
        _, a, b = brackets[0]
        lx_a, ly_a = math.log10(a[0]), math.log10(a[1])
        lx_b, ly_b = math.log10(b[0]), math.log10(b[1])
        if abs(ly_b - ly_a) > 1e-12:
            # Linear interpolation in log-log space, safeguarded to [0.15, 0.85] of bracket
            frac = (log_t - ly_a) / (ly_b - ly_a)
            frac = max(0.15, min(0.85, frac))
            lx_new = lx_a + frac * (lx_b - lx_a)
        else:
            lx_new = 0.5 * (lx_a + lx_b)
        cand = 10.0 ** lx_new
        mid = 10.0 ** (0.5 * (lx_a + lx_b))
    else:
        # Fallback: take closest two points and extrapolate gently inside bounds
        pts_err = sorted(pts_s, key=lambda p: abs(math.log10(p[1]) - log_t))
        a, b = pts_err[0], pts_err[1]
        lx_a, ly_a = math.log10(a[0]), math.log10(a[1])
        lx_b, ly_b = math.log10(b[0]), math.log10(b[1])
        if abs(ly_b - ly_a) > 1e-12 and abs(lx_b - lx_a) > 1e-12:
            slope = (lx_b - lx_a) / (ly_b - ly_a)
            lx_new = lx_a + slope * (log_t - ly_a)
        else:
            lx_new = 0.5 * (lx_a + lx_b)
        cand = max(lo_bound, min(hi_bound, 10.0 ** lx_new))
        mid = max(lo_bound, min(hi_bound, 10.0 ** (0.5 * (lx_a + lx_b))))

    if solver == "rk4":
        for v in (round(cand), math.floor(cand), math.ceil(cand), round(mid)):
            v = int(max(int(lo_bound), min(int(hi_bound), v)))
            if _param_key(solver, v) not in tried_keys:
                return v
        return None
    else:
        for v in (cand, mid):
            v = float(max(lo_bound, min(hi_bound, float(f"{v:.6e}"))))
            if _param_key(solver, v) not in tried_keys:
                return v
        return None


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Experiment 4B Phase 1B: Deterministic accuracy refinement.")
    ap.add_argument("--orig-dir", type=Path, default=DEFAULT_ORIG_CALIB_DIR, help="Phase 1A calibration directory.")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_ROOT, help="Output root for fresh Phase 1B run.")
    ap.add_argument("--dry-run", action="store_true", help="Verify Phase 1A inputs without running refinement.")
    args = ap.parse_args(argv)

    orig_calib_dir = args.orig_dir.resolve()
    out_root = args.output_dir.resolve()
    orig_data, orig_recs, refs = verify_original_72(orig_calib_dir)

    # Extract exact unrounded original targets
    locked_targets = {
        skey: [float(g["target_rel_l2"]) for g in orig_data["method_a_matches"][skey]["pm_10pct"]]
        for skey in ("lv", "fhn")
    }
    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "orig_dir": str(orig_calib_dir.name),
            "original_record_count": len(orig_recs),
            "locked_target_counts": {k: len(v) for k, v in locked_targets.items()},
        }, indent=2))
        return 0

    p1.enforce_cpu_single_thread()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_exp4b_p1b"
    run_dir = out_root / run_id
    traj_out_dir = run_dir / "trajectories"
    traj_out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Write frozen protocol BEFORE evaluating any new candidates
    frozen_protocol = {
        "schema_version": "exp4b_p1b_frozen_v1",
        "original_calibration_dir": orig_calib_dir.as_posix(),
        "original_record_count": len(orig_recs),
        "locked_targets_unrounded": locked_targets,
        "matching_rules": {
            "primary_rel_tol": PRIMARY_REL_TOL,
            "secondary_rel_tol": SECONDARY_REL_TOL,
            "exploratory_rel_tol": EXPLORATORY_REL_TOL,
            "space": "log10_error_space",
            "tie_breaking": "(abs(log10(err / target)), err, candidate_id)",
        },
        "refinement_limits": {
            "max_additional_unique_per_system_solver_target": MAX_EXTRA_PER_PAIR,
            "rk4_bounds": [min(p1.RK4_INTERNAL_STEPS), max(p1.RK4_INTERNAL_STEPS)],
            "adaptive_rtol_bounds": [min(r for r, _ in p1.ADAPTIVE_TOLS), max(r for r, _ in p1.ADAPTIVE_TOLS)],
            "atol_rule": "atol = rtol * 0.01",
            "accuracy_only_no_runtime_no_nfe_guidance": True,
        },
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "frozen_refinement_protocol.json").write_text(json.dumps(frozen_protocol, indent=2) + "\n", encoding="utf-8")

    # 2. Seed cache with original 52 primary records
    models = {skey: p1.load_model_f64(p1.SYSTEM_CONFIGS[skey]) for skey in ("lv", "fhn")}
    all_primary: list[dict[str, Any]] = [r for r in orig_recs if r["group"] == "primary"]
    cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in all_primary:
        pv = r["requested_internal_steps"] if r["solver_name"] == "rk4" else r["rtol"]
        cache[(r["system_key"], r["solver_name"], _param_key(r["solver_name"], pv))] = r

    new_records: list[dict[str, Any]] = []
    attempt_counts: dict[str, int] = {}

    # 3. Deterministic adaptive accuracy-only refinement
    for skey in ("lv", "fhn"):
        vf64, ckpt_sha = models[skey]
        ref_conv = orig_data["references"][skey]["neural_conv_check"]["rel_l2"]
        for tidx, target in enumerate(locked_targets[skey]):
            for solver in ("rk4", "dopri5", "dopri8"):
                pair_key = f"{skey}_{solver}_target{tidx}"
                attempts = 0
                lo_b = float(min(p1.RK4_INTERNAL_STEPS)) if solver == "rk4" else min(r for r, _ in p1.ADAPTIVE_TOLS)
                hi_b = float(max(p1.RK4_INTERNAL_STEPS)) if solver == "rk4" else max(r for r, _ in p1.ADAPTIVE_TOLS)

                def current_pts():
                    return [
                        (
                            float(r["requested_internal_steps"] if solver == "rk4" else r["rtol"]),
                            float(r["num_rel_l2"]),
                        )
                        for r in all_primary
                        if r["system_key"] == skey
                        and r["solver_name"] == solver
                        and r.get("status") == "SUCCESS"
                        and math.isfinite(r["num_rel_l2"])
                        and 0 < r["num_rel_l2"] < p1.STABILITY_REL_L2_CUTOFF
                    ]

                def satisfied():
                    return any(
                        abs(err - target) / target <= PRIMARY_REL_TOL
                        for _, err in current_pts()
                    )

                while not satisfied() and attempts < MAX_EXTRA_PER_PAIR:
                    tried = {pk for (sk, sv, pk) in cache if sk == skey and sv == solver}
                    cand = _propose_next_param(solver, current_pts(), target, tried, lo_b, hi_b)
                    if cand is None:
                        break
                    rec = _eval_candidate(
                        skey, solver, cand, vf64, ckpt_sha, refs[skey], ref_conv, traj_out_dir, origin=f"p1b_ref_{pair_key}"
                    )
                    cache[(skey, solver, _param_key(solver, cand))] = rec
                    all_primary.append(rec)
                    new_records.append(rec)
                    attempts += 1

                attempt_counts[pair_key] = attempts

    # 4. Compute Method A matches (+-10%, +-25%, +-50%) and Method B eligible lists
    method_a = {}
    method_b = {}
    for skey in ("lv", "fhn"):
        method_a[skey] = {}
        method_b[skey] = []
        for rtol in (PRIMARY_REL_TOL, SECONDARY_REL_TOL, EXPLORATORY_REL_TOL):
            method_a[skey][f"pm_{int(rtol*100)}pct"] = [
                p1.select_method_a_log_matched(all_primary, skey, t, rel_tol=rtol, rk4_interp="cubic")
                for t in locked_targets[skey]
            ]
        for t in locked_targets[skey]:
            method_b[skey].append(p1.list_method_b_eligible(all_primary, skey, t, rk4_interp="cubic"))

    payload = {
        "schema_version": "exp4b_p1b_v1",
        "experiment": "STAGE_1_EXP4B_PHASE1B_REFINEMENT",
        "run_id": run_id,
        "git_commit": p1.get_git_commit(),
        "original_record_count": len(orig_recs),
        "original_primary_count": 52,
        "new_unique_executed": len(new_records),
        "total_primary_pool": len(all_primary),
        "total_all_preserved": len(orig_recs) + len(new_records),
        "locked_targets_unrounded": locked_targets,
        "attempt_counts_per_pair": attempt_counts,
        "references": orig_data["references"],
        "method_a_matches": method_a,
        "method_b_eligible": method_b,
        "new_records": new_records,
    }
    (run_dir / "exp4b_p1b_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Save combined primary CSV (read-only copy; original untouched)
    cols = [
        "candidate_id", "group", "system_key", "solver_name", "interp",
        "requested_internal_steps", "actual_internal_steps", "step_size", "output_grid_length",
        "rtol", "atol", "status", "numerical_blowup_flag", "ref_resolution_limited",
        "integration_nfe", "interpolation_nfe", "total_measured_nfe",
        "accepted_steps", "rejected_steps", "num_rel_l2", "phys_rel_l2",
    ]
    with (run_dir / "exp4b_p1b_combined_primary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in all_primary:
            w.writerow(r)

    print(f"[DONE] Executed {len(new_records)} new unique configs. Total primary pool: {len(all_primary)}. Output: {run_dir}")
    for skey in ("lv", "fhn"):
        for tk in ("pm_10pct", "pm_25pct", "pm_50pct"):
            hits = sum(1 for g in method_a[skey][tk] if g["complete_match"])
            print(f"  {skey.upper()} {tk}: {hits}/5 complete 3-solver matches")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
