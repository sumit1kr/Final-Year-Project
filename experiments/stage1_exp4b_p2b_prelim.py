"""Experiment 4B Phase 2B — Method B Preliminary Timing & Candidate Selection.

Deduplicates all unique eligible primary candidates across the 5 corrected error
budgets (LV + FHN, RK4 linear excluded), runs separate preliminary timing
(10 warmups + 7 measured solves per unique candidate, randomized interleaved
rounds, float64, CPU 1/1 thread), selects the lowest preliminary median runtime
candidate per (system, solver, budget), and freezes an independent Phase 2C
locked evaluation manifest (WITHOUT executing Phase 2C!).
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

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import platform
import queue as queue_mod
import random
import statistics
import subprocess
import sys
import time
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

ORIG_DIR = ROOT_DIR / "experiments" / "logs" / "exp4b" / "p1a"
P1B_DIR = ROOT_DIR / "experiments" / "logs" / "exp4b" / "p1b"
BFIX_PATH = ROOT_DIR / "experiments" / "logs" / "exp4b" / "p2a" / "method_b_endpoint_correction.json"
OUT_ROOT = ROOT_DIR / "runs" / "exp4b_phase2b"

WARMUP_RUNS = 10
MEASURED_RUNS = 7
ORDER_SEED = 2026
SESSION_WATCHDOG_S = 600.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def quantile_linear(vals: list[float], p: float) -> float:
    s = sorted(vals)
    n = len(s)
    idx = p * (n - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (idx - lo) * (s[hi] - s[lo]))


def build_dedup_eligibility_manifest() -> dict[str, Any]:
    orig = json.loads((ORIG_DIR / "exp4b_calibration_results.json").read_text(encoding="utf-8"))
    p1b = json.loads((P1B_DIR / "exp4b_p1b_results.json").read_text(encoding="utf-8"))
    bfix = json.loads(BFIX_PATH.read_text(encoding="utf-8"))

    all_primary = [r for r in orig["records"] if r["group"] == "primary"] + p1b["new_records"]
    rec_by_id = {r["candidate_id"]: r for r in all_primary}

    cand_budgets: dict[str, list[dict[str, Any]]] = {}
    budgets_meta: dict[str, list[dict[str, Any]]] = {}
    for skey in ("lv", "fhn"):
        budgets_meta[skey] = []
        for bidx, entry in enumerate(bfix[skey]["corrected_eligible_all_budgets"]):
            budgets_meta[skey].append({
                "budget_idx": bidx,
                "error_budget": entry["error_budget"],
                "eligible_counts": {sv: len(v) for sv, v in entry["eligible_by_solver"].items()},
                "eligible_by_solver": entry["eligible_by_solver"],
            })
            for sv, cids in entry["eligible_by_solver"].items():
                for cid in cids:
                    cand_budgets.setdefault(cid, []).append({"budget_idx": bidx, "error_budget": entry["error_budget"]})

    unique_candidates = []
    for cid in sorted(cand_budgets.keys()):
        r = rec_by_id[cid]
        scfg = p1.SYSTEM_CONFIGS[r["system_key"]]
        unique_candidates.append({
            "candidate_id": cid,
            "system_key": r["system_key"],
            "solver_name": r["solver_name"],
            "precision": "float64",
            "interp": r["interp"],
            "requested_internal_steps": r["requested_internal_steps"],
            "actual_internal_steps": r["actual_internal_steps"],
            "step_size": r["step_size"],
            "rtol": r["rtol"],
            "atol": r["atol"],
            "checkpoint_path": scfg["checkpoint_path"],
            "checkpoint_sha256": r["checkpoint_sha256"],
            "calib_num_rel_l2": r["num_rel_l2"],
            "calib_total_nfe": r["total_measured_nfe"],
            "calib_origin": r.get("origin", "phase1_initial"),
            "eligible_budgets": cand_budgets[cid],
        })

    return {
        "schema_version": "exp4b_p2b_elig_v1",
        "experiment": "STAGE_1_EXP4B_PHASE2B_METHOD_B_PRELIM",
        "warmup_runs_per_candidate": WARMUP_RUNS,
        "measured_runs_per_candidate": MEASURED_RUNS,
        "unique_candidate_count": len(unique_candidates),
        "total_planned_warmups": len(unique_candidates) * WARMUP_RUNS,
        "total_planned_measured": len(unique_candidates) * MEASURED_RUNS,
        "total_planned_solves": len(unique_candidates) * (WARMUP_RUNS + MEASURED_RUNS),
        "tie_breaking_rule": "(prelim_median_runtime_ms, calib_num_rel_l2, candidate_id)",
        "order_seed": ORDER_SEED,
        "budgets_meta": budgets_meta,
        "unique_candidates": unique_candidates,
    }


def _solve_once(cf: p1.CalibrationFunc, y0: torch.Tensor, t_eval: torch.Tensor, cfg: dict[str, Any]) -> torch.Tensor:
    if cfg["solver_name"] == "rk4":
        return torchdiffeq.odeint(
            cf, y0, t_eval, method="rk4",
            options={"step_size": cfg["step_size"], "interp": cfg["interp"]},
        )
    return torchdiffeq.odeint(
        cf, y0, t_eval, method=cfg["solver_name"],
        rtol=cfg["rtol"], atol=cfg["atol"],
        options={"max_num_steps": p1.MAX_NUM_STEPS},
    )


def _prelim_worker(elig: dict[str, Any], out_q: mp.Queue, ref_dir_str: str) -> None:
    try:
        ref_dir = Path(ref_dir_str)
        p1.enforce_cpu_single_thread()
        cands = elig["unique_candidates"]
        models = {}
        t_evals = {}
        y0s = {}
        refs = {}
        for skey in ("lv", "fhn"):
            scfg = p1.SYSTEM_CONFIGS[skey]
            vf64, sha = p1.load_model_f64(scfg)
            assert sha == scfg["expected_sha256"]
            npz = np.load(ref_dir / f"ref_{skey}_float64.npz")
            refs[skey] = {"t_eval": npz["t_eval"], "y_neural": npz["y_neural"]}
            models[skey] = p1.CalibrationFunc(vf64)
            t_evals[skey] = torch.tensor(refs[skey]["t_eval"], dtype=torch.float64)
            y0s[skey] = torch.tensor(scfg["y0"], dtype=torch.float64)

        # Warmups
        with torch.inference_mode():
            for c in cands:
                cf = models[c["system_key"]]
                for _ in range(WARMUP_RUNS):
                    cf.reset()
                    _ = _solve_once(cf, y0s[c["system_key"]], t_evals[c["system_key"]], c)

        # Interleaved preliminary timing
        rng = random.Random(ORDER_SEED)
        raw_times: dict[str, list[float]] = {c["candidate_id"]: [] for c in cands}
        raw_nfes: dict[str, list[int]] = {c["candidate_id"]: [] for c in cands}
        with torch.inference_mode():
            for _round in range(MEASURED_RUNS):
                order = list(cands)
                rng.shuffle(order)
                for c in order:
                    cid = c["candidate_id"]
                    cf = models[c["system_key"]]
                    cf.reset()
                    t0 = time.perf_counter_ns()
                    _ = _solve_once(cf, y0s[c["system_key"]], t_evals[c["system_key"]], c)
                    t1 = time.perf_counter_ns()
                    raw_times[cid].append((t1 - t0) / 1e6)
                    raw_nfes[cid].append(int(cf.nfe))

        records = []
        for c in cands:
            cid = c["candidate_id"]
            times = raw_times[cid]
            nfes = raw_nfes[cid]
            nfe_med = int(statistics.median(nfes))
            assert nfe_med == c["calib_total_nfe"], f"NFE mismatch {cid}: {nfe_med} vs {c['calib_total_nfe']}"
            med = float(statistics.median(times))
            iqr = float(quantile_linear(times, 0.75) - quantile_linear(times, 0.25))
            records.append({
                **c,
                "status": "SUCCESS",
                "raw_runtimes_ms": [round(x, 6) for x in times],
                "raw_nfes": nfes,
                "prelim_nfe_median": nfe_med,
                "prelim_runtime_ms_median": round(med, 6),
                "prelim_runtime_ms_iqr": round(iqr, 6),
                "prelim_iqr_ratio": round(iqr / med, 6) if med > 0 else float("nan"),
                "high_variability_flag": bool((iqr / med) > 0.10) if med > 0 else False,
            })

        out_q.put({"ok": True, "records": records})
    except Exception as exc:
        out_q.put({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def execute_p2b() -> Path:
    elig = build_dedup_eligibility_manifest()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_exp4b_p2b"
    run_dir = OUT_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    elig_path = run_dir / "frozen_method_b_eligibility_manifest.json"
    elig_path.write_text(json.dumps(elig, indent=2) + "\n", encoding="utf-8")

    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    proc = ctx.Process(target=_prelim_worker, args=(elig, out_q, str((ORIG_DIR / "trajectories").resolve())))
    proc.start()
    try:
        msg = out_q.get(timeout=SESSION_WATCHDOG_S)
    except queue_mod.Empty as exc:
        proc.terminate()
        proc.join(timeout=5.0)
        raise TimeoutError("Phase 2B exceeded watchdog") from exc
    finally:
        proc.join(timeout=5.0)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=2.0)
        out_q.close()

    if not msg.get("ok"):
        raise RuntimeError(f"Phase 2B worker failed: {msg.get('error')}")

    records = msg["records"]
    rec_by_id = {r["candidate_id"]: r for r in records}
    (run_dir / "exp4b_p2b_prelim_results.json").write_text(json.dumps({
        "schema_version": "exp4b_p2b_results_v1",
        "run_id": run_id,
        "order_seed": ORDER_SEED,
        "warmup_runs": WARMUP_RUNS,
        "measured_runs": MEASURED_RUNS,
        "candidate_count": len(records),
        "records": records,
    }, indent=2) + "\n", encoding="utf-8")

    # Select lowest preliminary median runtime per (system, solver, budget)
    p2c_configs = []
    selections = {}
    for skey in ("lv", "fhn"):
        selections[skey] = []
        for bmeta in elig["budgets_meta"][skey]:
            bidx = bmeta["budget_idx"]
            budget = bmeta["error_budget"]
            chosen = {}
            for sv in ("rk4", "dopri5", "dopri8"):
                pool = [rec_by_id[cid] for cid in bmeta["eligible_by_solver"][sv]]
                best = min(pool, key=lambda r: (r["prelim_runtime_ms_median"], r["calib_num_rel_l2"], r["candidate_id"]))
                chosen[sv] = {
                    "candidate_id": best["candidate_id"],
                    "prelim_median_ms": best["prelim_runtime_ms_median"],
                    "nfe": best["prelim_nfe_median"],
                    "num_rel_l2": best["calib_num_rel_l2"],
                    "pool_size": len(pool),
                }
                p2c_configs.append({
                    "config_id": f"p2c_{skey}_B{bidx}_{sv}",
                    "budget_idx": bidx,
                    "error_budget": budget,
                    "system_key": skey,
                    "solver_name": sv,
                    "candidate_id": best["candidate_id"],
                    "interp": best["interp"],
                    "step_size": best["step_size"],
                    "rtol": best["rtol"],
                    "atol": best["atol"],
                    "calib_num_rel_l2": best["calib_num_rel_l2"],
                    "calib_total_nfe": best["calib_total_nfe"],
                    "prelim_median_ms": best["prelim_runtime_ms_median"],
                    "checkpoint_path": best["checkpoint_path"],
                    "checkpoint_sha256": best["checkpoint_sha256"],
                })
            selections[skey].append({"budget_idx": bidx, "error_budget": budget, "selected": chosen})

    p2c_manifest = {
        "schema_version": "exp4b_p2c_manifest_v1",
        "experiment": "STAGE_1_EXP4B_PHASE2C_METHOD_B_FINAL_EVAL",
        "source_p2b_run_id": run_id,
        "budget_count_per_system": 5,
        "total_budget_groups": 10,
        "config_count": len(p2c_configs),
        "unique_selected_candidates": len({c["candidate_id"] for c in p2c_configs}),
        "planned_warmups_per_config": 20,
        "planned_measured_per_config": 15,
        "selections": selections,
        "configs": p2c_configs,
    }
    p2c_path = run_dir / "locked_phase2c_manifest.json"
    p2c_path.write_text(json.dumps(p2c_manifest, indent=2) + "\n", encoding="utf-8")
    p2c_sha = sha256_file(p2c_path)
    (run_dir / "locked_phase2c_manifest.sha256").write_text(f"{p2c_sha}  locked_phase2c_manifest.json\n", encoding="utf-8")

    print(f"[DONE] Phase 2B screened {len(records)} unique candidates. Output: {run_dir}")
    print(f"[PHASE 2C MANIFEST] {len(p2c_configs)} configs ({p2c_manifest['unique_selected_candidates']} unique), SHA-256: {p2c_sha}")
    for skey in ("lv", "fhn"):
        print(f"  === {skey.upper()} SELECTED (lowest prelim median RT) ===")
        for s in selections[skey]:
            sel = s["selected"]
            print(f"    B{s['budget_idx']} ({s['error_budget']:.2e}): rk4={sel['rk4']['prelim_median_ms']:.2f}ms (p={sel['rk4']['pool_size']}) | d5={sel['dopri5']['prelim_median_ms']:.2f}ms (p={sel['dopri5']['pool_size']}) | d8={sel['dopri8']['prelim_median_ms']:.2f}ms (p={sel['dopri8']['pool_size']})")
    return run_dir


def main(argv: list[str] | None = None) -> int:
    global ORIG_DIR, P1B_DIR, BFIX_PATH, OUT_ROOT
    p = argparse.ArgumentParser(description="Experiment 4B Phase 2B: Preliminary Method B screening.")
    p.add_argument("--orig-dir", type=Path, default=ORIG_DIR)
    p.add_argument("--p1b-dir", type=Path, default=P1B_DIR)
    p.add_argument("--bfix", type=Path, default=BFIX_PATH)
    p.add_argument("--output-dir", type=Path, default=OUT_ROOT)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--execute-p2b", action="store_true")
    args = p.parse_args(argv)
    ORIG_DIR = args.orig_dir.resolve()
    P1B_DIR = args.p1b_dir.resolve()
    BFIX_PATH = args.bfix.resolve()
    OUT_ROOT = args.output_dir.resolve()
    if args.dry_run:
        elig = build_dedup_eligibility_manifest()
        print(json.dumps({k: elig[k] for k in ("unique_candidate_count", "total_planned_warmups", "total_planned_measured", "total_planned_solves")}, indent=2))
        return 0
    if args.execute_p2b:
        if os.environ.get("CONFIRM_EXP4B_PHASE2B") != "1":
            print("BLOCKED: set CONFIRM_EXP4B_PHASE2B=1")
            return 2
        execute_p2b()
        return 0
    print("Use --dry-run or --execute-p2b")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
