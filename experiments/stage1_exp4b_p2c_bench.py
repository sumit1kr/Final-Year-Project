"""Experiment 4B Phase 2C — Independent Final Evaluation of Method B (+ 2 supp min-NFE).

Executes the deduplicated 32 unique candidates (30 primary locked Method B configs
+ 2 supplementary min-NFE candidates) in a single shared final measurement session:
  - float64 precision, CPU-only, 1 intra-op & 1 inter-op thread
  - 20 warmups per unique candidate = 640 warmups
  - 15 randomized interleaved rounds = 480 fresh measured solves
  - New order_seed = 777 (independent of Phase 2B order_seed = 2026)
  - Solve-only timing: torch.inference_mode() + time.perf_counter_ns()
  - Exact NFE & numerical error verification against calibration records
  - Separate isolated T_f measurement in float64
  - Safe queue drain BEFORE p.join() under 420 s watchdog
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

ORIG_P2C_PATH = ROOT_DIR / "experiments" / "logs" / "exp4b" / "p2b" / "locked_phase2c_manifest.json"
SUPP_PATH = ROOT_DIR / "experiments" / "logs" / "exp4b" / "p2c" / "supplementary_min_nfe_manifest.json"
REF_DIR = ROOT_DIR / "experiments" / "logs" / "exp4b" / "p1a" / "trajectories"
OUT_ROOT = ROOT_DIR / "runs" / "exp4b_phase2c"

WARMUP_RUNS = 20
MEASURED_RUNS = 15
ORDER_SEED = 777
IQR_FLAG_THRESHOLD = 0.10
SESSION_WATCHDOG_S = 420.0

TF_SAMPLE_STATES = 50
TF_WARMUP_CALLS = 50
TF_MEASURED_CALLS = 1000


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
    return float(s[lo]) if lo == hi else float(s[lo] + (idx - lo) * (s[hi] - s[lo]))


def measure_isolated_tf_f64(vf64: torch.nn.Module, y_ref_np: np.ndarray) -> dict[str, Any]:
    idx = np.linspace(0, len(y_ref_np) - 1, TF_SAMPLE_STATES, dtype=int)
    states = [torch.tensor(y_ref_np[i], dtype=torch.float64) for i in idx]
    t0 = torch.tensor(0.0, dtype=torch.float64)
    with torch.inference_mode():
        for i in range(TF_WARMUP_CALLS):
            _ = vf64(t0, states[i % len(states)])
        samples_us = []
        for i in range(TF_MEASURED_CALLS):
            s = states[i % len(states)]
            start = time.perf_counter_ns()
            _ = vf64(t0, s)
            end = time.perf_counter_ns()
            samples_us.append((end - start) / 1000.0)
    med = float(statistics.median(samples_us))
    iqr = float(quantile_linear(samples_us, 0.75) - quantile_linear(samples_us, 0.25))
    disp = iqr / med if med > 0 else float("nan")
    return {"tf_median_us": round(med, 4), "tf_iqr_us": round(iqr, 4), "tf_dispersion_ratio": round(disp, 6), "tf_stable_le_5pct": bool(disp <= 0.05)}


def _solve_once(cf: p1.CalibrationFunc, y0: torch.Tensor, t_eval: torch.Tensor, cfg: dict[str, Any]) -> torch.Tensor:
    if cfg["solver_name"] == "rk4":
        return torchdiffeq.odeint(cf, y0, t_eval, method="rk4", options={"step_size": cfg["step_size"], "interp": cfg["interp"]})
    return torchdiffeq.odeint(cf, y0, t_eval, method=cfg["solver_name"], rtol=cfg["rtol"], atol=cfg["atol"], options={"max_num_steps": p1.MAX_NUM_STEPS})


def build_combined_unique_workload() -> tuple[list[dict[str, Any]], dict[str, str]]:
    orig = json.loads(ORIG_P2C_PATH.read_text(encoding="utf-8"))
    supp = json.loads(SUPP_PATH.read_text(encoding="utf-8"))
    workload: dict[str, dict[str, Any]] = {}
    for c in orig["configs"]:
        cid = c["candidate_id"]
        if cid not in workload:
            workload[cid] = {**c, "workload_group": "primary_method_b"}
    for c in supp["additional_candidates"]:
        cid = c["candidate_id"]
        if cid not in workload:
            workload[cid] = {**c, "workload_group": "supplementary_min_nfe"}
    shas = {"orig_p2c": sha256_file(ORIG_P2C_PATH), "supp": sha256_file(SUPP_PATH)}
    return list(workload.values()), shas


def _worker(configs: list[dict[str, Any]], out_q: mp.Queue, ref_dir_str: str) -> None:
    try:
        ref_dir = Path(ref_dir_str)
        p1.enforce_cpu_single_thread()
        models, t_evals, y0s, refs, tfs = {}, {}, {}, {}, {}
        for skey in ("lv", "fhn"):
            scfg = p1.SYSTEM_CONFIGS[skey]
            vf64, sha = p1.load_model_f64(scfg)
            assert sha == scfg["expected_sha256"]
            npz = np.load(ref_dir / f"ref_{skey}_float64.npz")
            refs[skey] = {"t_eval": npz["t_eval"], "y_phys": npz["y_phys"], "y_neural": npz["y_neural"]}
            tfs[skey] = measure_isolated_tf_f64(vf64, refs[skey]["y_neural"])
            models[skey] = p1.CalibrationFunc(vf64)
            t_evals[skey] = torch.tensor(refs[skey]["t_eval"], dtype=torch.float64)
            y0s[skey] = torch.tensor(scfg["y0"], dtype=torch.float64)

        with torch.inference_mode():
            for c in configs:
                cf = models[c["system_key"]]
                for _ in range(WARMUP_RUNS):
                    cf.reset()
                    _ = _solve_once(cf, y0s[c["system_key"]], t_evals[c["system_key"]], c)

        rng = random.Random(ORDER_SEED)
        raw_times: dict[str, list[float]] = {c["candidate_id"]: [] for c in configs}
        raw_nfes: dict[str, list[int]] = {c["candidate_id"]: [] for c in configs}
        last_preds: dict[str, np.ndarray] = {}
        execution_log: list[dict[str, Any]] = []
        step_idx = 0

        with torch.inference_mode():
            for ridx in range(MEASURED_RUNS):
                order = list(configs)
                rng.shuffle(order)
                for pos, c in enumerate(order):
                    cid = c["candidate_id"]
                    skey = c["system_key"]
                    cf = models[skey]
                    cf.reset()
                    t0 = time.perf_counter_ns()
                    sol = _solve_once(cf, y0s[skey], t_evals[skey], c)
                    t1 = time.perf_counter_ns()
                    wall_ms = (t1 - t0) / 1e6
                    nfe = int(cf.nfe)
                    raw_times[cid].append(wall_ms)
                    raw_nfes[cid].append(nfe)
                    if ridx == MEASURED_RUNS - 1:
                        last_preds[cid] = sol.detach().cpu().numpy().astype(np.float64)
                    execution_log.append({"step_idx": step_idx, "round_idx": ridx, "pos_in_round": pos, "candidate_id": cid, "wall_ms": round(wall_ms, 6), "nfe": nfe})
                    step_idx += 1

        records = []
        high_var = []
        for c in configs:
            cid = c["candidate_id"]
            skey = c["system_key"]
            times, nfes = raw_times[cid], raw_nfes[cid]
            nfe_med = int(statistics.median(nfes))
            assert nfe_med == c["calib_total_nfe"], f"NFE mismatch {cid}: {nfe_med} vs {c['calib_total_nfe']}"
            num_err = p1.compute_error_metrics(last_preds[cid], refs[skey]["y_neural"])
            phys_err = p1.compute_error_metrics(last_preds[cid], refs[skey]["y_phys"])
            assert math.isclose(num_err["rel_l2"], c["calib_num_rel_l2"], rel_tol=1e-9, abs_tol=1e-12), f"Err mismatch {cid}"
            med = float(statistics.median(times))
            iqr = float(quantile_linear(times, 0.75) - quantile_linear(times, 0.25))
            iqr_ratio = iqr / med if med > 0 else float("nan")
            hv = bool(iqr_ratio > IQR_FLAG_THRESHOLD)
            if hv:
                high_var.append(cid)
            tf_info = tfs[skey]
            t_net = (nfe_med * tf_info["tf_median_us"]) / 1000.0
            t_res = med - t_net
            records.append({
                "candidate_id": cid,
                "workload_group": c["workload_group"],
                "system_key": skey,
                "solver_name": c["solver_name"],
                "interp": c["interp"],
                "step_size": c["step_size"],
                "rtol": c["rtol"],
                "atol": c["atol"],
                "checkpoint_path": c["checkpoint_path"],
                "checkpoint_sha256": c["checkpoint_sha256"],
                "prelim_median_ms": c.get("prelim_median_ms"),
                "status": "SUCCESS",
                "raw_runtimes_ms": [round(x, 6) for x in times],
                "raw_nfes": nfes,
                "nfe_median": nfe_med,
                "runtime_ms_median": round(med, 6),
                "runtime_ms_iqr": round(iqr, 6),
                "runtime_iqr_ratio": round(iqr_ratio, 6),
                "high_variability_flag": hv,
                "us_per_nfe": round((med * 1000.0) / nfe_med, 6),
                **tf_info,
                "t_net_hat_ms": round(t_net, 6),
                "t_residual_raw_ms_est": round(t_res, 6),
                "residual_fraction_est": round(t_res / med, 6),
                "num_rel_l2": num_err["rel_l2"],
                "phys_rel_l2": phys_err["rel_l2"],
            })

        out_q.put({
            "ok": True,
            "env": {
                "hardware_device": "CPU",
                "cpu_model": platform.processor() or "unknown",
                "cpu_cores_logical": os.cpu_count(),
                "os_platform": f"{platform.system()} {platform.release()} ({platform.version()})",
                "python_version": platform.python_version(),
                "pytorch_version": torch.__version__,
                "torchdiffeq_version": torchdiffeq.__version__,
                "numpy_version": np.__version__,
                "scipy_version": scipy.__version__,
                "torch_threads": torch.get_num_threads(),
                "torch_interop_threads": torch.get_num_interop_threads(),
            },
            "tfs": tfs,
            "high_variability_configs": high_var,
            "execution_log": execution_log,
            "records": records,
        })
    except Exception as exc:
        out_q.put({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def execute_p2c() -> Path:
    configs, shas = build_combined_unique_workload()
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    proc = ctx.Process(target=_worker, args=(configs, out_q, str(REF_DIR.resolve())))
    proc.start()
    try:
        msg = out_q.get(timeout=SESSION_WATCHDOG_S)
    except queue_mod.Empty as exc:
        proc.terminate()
        proc.join(timeout=5.0)
        raise TimeoutError("Phase 2C exceeded watchdog") from exc
    finally:
        proc.join(timeout=5.0)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=2.0)
        out_q.close()

    if not msg.get("ok"):
        raise RuntimeError(f"Phase 2C worker failed: {msg.get('error')}")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_exp4b_p2c"
    run_dir = OUT_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "exp4b_p2c_results_v1",
        "experiment": "STAGE_1_EXP4B_PHASE2C_METHOD_B_FINAL",
        "run_id": run_id,
        "manifest_hashes": shas,
        "order_seed": ORDER_SEED,
        "warmup_runs": WARMUP_RUNS,
        "measured_runs": MEASURED_RUNS,
        "unique_candidate_count": len(configs),
        "environment_metadata": msg["env"],
        "isolated_tf_by_system": msg["tfs"],
        "high_variability_configs": msg["high_variability_configs"],
        "execution_log": msg["execution_log"],
        "records": msg["records"],
    }
    (run_dir / "exp4b_p2c_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    cols = [
        "candidate_id", "workload_group", "system_key", "solver_name", "interp",
        "nfe_median", "prelim_median_ms", "runtime_ms_median", "runtime_ms_iqr",
        "runtime_iqr_ratio", "high_variability_flag", "tf_median_us", "us_per_nfe",
        "t_net_hat_ms", "t_residual_raw_ms_est", "residual_fraction_est",
        "num_rel_l2", "phys_rel_l2",
    ]
    with (run_dir / "exp4b_p2c_results.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in msg["records"]:
            w.writerow(r)

    print(f"Completed Phase 2C: {len(configs)} unique configs / {len(configs)*15} measured solves (flagged high var: {len(msg['high_variability_configs'])}). Output: {run_dir}")
    return run_dir


def main(argv: list[str] | None = None) -> int:
    global ORIG_P2C_PATH, SUPP_PATH, REF_DIR, OUT_ROOT
    p = argparse.ArgumentParser(description="Experiment 4B Phase 2C: Independent final Method B benchmark.")
    p.add_argument("--manifest", type=Path, default=ORIG_P2C_PATH)
    p.add_argument("--supp-manifest", type=Path, default=SUPP_PATH)
    p.add_argument("--ref-dir", type=Path, default=REF_DIR)
    p.add_argument("--output-dir", type=Path, default=OUT_ROOT)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--execute-p2c", action="store_true")
    args = p.parse_args(argv)
    ORIG_P2C_PATH = args.manifest.resolve()
    SUPP_PATH = args.supp_manifest.resolve()
    REF_DIR = args.ref_dir.resolve()
    OUT_ROOT = args.output_dir.resolve()
    if args.dry_run:
        configs, shas = build_combined_unique_workload()
        print(json.dumps({"unique_configs": len(configs), "warmups": len(configs)*20, "measured": len(configs)*15, "hashes": shas}, indent=2))
        return 0
    if args.execute_p2c:
        if os.environ.get("CONFIRM_EXP4B_PHASE2C") != "1":
            print("BLOCKED: set CONFIRM_EXP4B_PHASE2C=1")
            return 2
        execute_p2c()
        return 0
    print("Use --dry-run or --execute-p2c")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
