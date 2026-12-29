"""Stage 1 Experiment 4B — Phase 2A: Primary Method A Matched-Accuracy Benchmark.

Executes the frozen 27-configuration manifest (9 complete +-10% 3-solver groups)
in float64 on CPU (1 intra-op, 1 inter-op thread) using randomized interleaved
rounds inside a single worker process:
  - 20 untimed warmups per config = 540 warmups
  - 15 randomized rounds x 27 configs = 405 measured solves
  - 945 total benchmark solves
  - Solve-only boundary: torch.inference_mode() + time.perf_counter_ns() around odeint
  - Exact NFE & numerical error verification against the locked manifest
  - Separate isolated forward latency T_f measurement in float64
  - Safe queue drain BEFORE p.join() under a 300 s session watchdog
  - Strict execution guard: requires --execute-phase2a AND CONFIRM_EXP4B_PHASE2A=1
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

DEFAULT_MANIFEST = ROOT_DIR / "experiments" / "logs" / "exp4b" / "p2a" / "locked_method_a_manifest.json"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "runs" / "exp4b_phase2a"
REF_DIR = ROOT_DIR / "experiments" / "logs" / "exp4b" / "p1a" / "trajectories"

WARMUP_RUNS = 20
MEASURED_RUNS = 15
ORDER_SEED = 42
IQR_FLAG_THRESHOLD = 0.10
SESSION_WATCHDOG_S = 300.0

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
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (idx - lo) * (s[hi] - s[lo]))


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT_DIR, stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
    except Exception:
        return "unknown"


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
    return {
        "tf_median_us": round(med, 4),
        "tf_iqr_us": round(iqr, 4),
        "tf_dispersion_ratio": round(disp, 6),
        "tf_stable_le_5pct": bool(disp <= 0.05),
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


def _interleaved_worker(manifest: dict[str, Any], out_q: mp.Queue, ref_dir_str: str) -> None:
    try:
        ref_dir = Path(ref_dir_str)
        p1.enforce_cpu_single_thread()
        configs = manifest["configs"]
        # Load models & references once outside timed intervals
        models: dict[str, p1.CalibrationFunc] = {}
        t_evals: dict[str, torch.Tensor] = {}
        y0s: dict[str, torch.Tensor] = {}
        refs: dict[str, dict[str, np.ndarray]] = {}
        tfs: dict[str, dict[str, Any]] = {}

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

        # Warmups (20 per config, untimed)
        with torch.inference_mode():
            for cfg in configs:
                skey = cfg["system_key"]
                cf = models[skey]
                for _ in range(WARMUP_RUNS):
                    cf.reset()
                    _ = _solve_once(cf, y0s[skey], t_evals[skey], cfg)

        # Randomized interleaved measurement rounds
        rng = random.Random(ORDER_SEED)
        raw_times: dict[str, list[float]] = {c["config_id"]: [] for c in configs}
        raw_nfes: dict[str, list[int]] = {c["config_id"]: [] for c in configs}
        last_preds: dict[str, np.ndarray] = {}
        execution_log: list[dict[str, Any]] = []
        step_idx = 0

        with torch.inference_mode():
            for round_idx in range(MEASURED_RUNS):
                order = list(configs)
                rng.shuffle(order)
                for pos_in_round, cfg in enumerate(order):
                    cid = cfg["config_id"]
                    skey = cfg["system_key"]
                    cf = models[skey]
                    cf.reset()
                    start = time.perf_counter_ns()
                    sol = _solve_once(cf, y0s[skey], t_evals[skey], cfg)
                    end = time.perf_counter_ns()
                    wall_ms = (end - start) / 1e6
                    nfe = int(cf.nfe)
                    raw_times[cid].append(wall_ms)
                    raw_nfes[cid].append(nfe)
                    if round_idx == MEASURED_RUNS - 1:
                        last_preds[cid] = sol.detach().cpu().numpy().astype(np.float64)
                    execution_log.append({
                        "step_idx": step_idx,
                        "round_idx": round_idx,
                        "pos_in_round": pos_in_round,
                        "config_id": cid,
                        "wall_ms": round(wall_ms, 6),
                        "nfe": nfe,
                    })
                    step_idx += 1

        # Build verified per-config records
        records: list[dict[str, Any]] = []
        high_var: list[str] = []
        for cfg in configs:
            cid = cfg["config_id"]
            skey = cfg["system_key"]
            times = raw_times[cid]
            nfes = raw_nfes[cid]
            nfe_med = float(statistics.median(nfes))
            assert int(nfe_med) == cfg["calib_total_nfe"], (
                f"NFE mismatch vs manifest for {cid}: measured={nfe_med} vs calib={cfg['calib_total_nfe']}"
            )
            num_err = p1.compute_error_metrics(last_preds[cid], refs[skey]["y_neural"])
            phys_err = p1.compute_error_metrics(last_preds[cid], refs[skey]["y_phys"])
            assert math.isclose(num_err["rel_l2"], cfg["calib_num_rel_l2"], rel_tol=1e-9, abs_tol=1e-12), (
                f"Numerical error mismatch vs manifest for {cid}: {num_err['rel_l2']} vs {cfg['calib_num_rel_l2']}"
            )

            med_ms = float(statistics.median(times))
            iqr_ms = float(quantile_linear(times, 0.75) - quantile_linear(times, 0.25))
            iqr_ratio = iqr_ms / med_ms if med_ms > 0 else float("nan")
            hv_flag = bool(iqr_ratio > IQR_FLAG_THRESHOLD)
            if hv_flag:
                high_var.append(cid)

            tf_info = tfs[skey]
            t_net = (nfe_med * tf_info["tf_median_us"]) / 1000.0
            t_res = med_ms - t_net
            records.append({
                **cfg,
                "status": "SUCCESS",
                "raw_runtimes_ms": [round(x, 6) for x in times],
                "raw_nfes": nfes,
                "nfe_median": nfe_med,
                "runtime_ms_median": round(med_ms, 6),
                "runtime_ms_iqr": round(iqr_ms, 6),
                "runtime_iqr_ratio": round(iqr_ratio, 6),
                "high_variability_flag": hv_flag,
                "runtime_ms_mean": round(float(statistics.mean(times)), 6),
                "runtime_ms_std": round(float(statistics.stdev(times)), 6),
                "us_per_nfe": round((med_ms * 1000.0) / nfe_med, 6),
                **tf_info,
                "t_net_hat_ms": round(t_net, 6),
                "t_residual_raw_ms_est": round(t_res, 6),
                "residual_fraction_est": round(t_res / med_ms, 6),
                "num_mse": num_err["mse"],
                "num_rel_l2": num_err["rel_l2"],
                "num_linf": num_err["linf"],
                "phys_mse": phys_err["mse"],
                "phys_rel_l2": phys_err["rel_l2"],
                "phys_linf": phys_err["linf"],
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


def execute_phase2a(manifest_path: Path, output_dir: Path) -> Path:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    msha = sha256_file(manifest_path)
    assert manifest["config_count"] == 27 and manifest["group_count"] == 9

    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    proc = ctx.Process(target=_interleaved_worker, args=(manifest, out_q, str(REF_DIR.resolve())))
    proc.start()
    try:
        msg = out_q.get(timeout=SESSION_WATCHDOG_S)
    except queue_mod.Empty as exc:
        proc.terminate()
        proc.join(timeout=5.0)
        raise TimeoutError(f"Phase 2A exceeded session watchdog ({SESSION_WATCHDOG_S}s)") from exc
    finally:
        proc.join(timeout=5.0)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=2.0)
        out_q.close()

    if not msg.get("ok"):
        raise RuntimeError(f"Phase 2A worker failed: {msg.get('error')}")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_exp4b_p2a"
    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "schema_version": "exp4b_p2a_results_v1",
        "experiment": "STAGE_1_EXP4B_PHASE2A_METHOD_A_PRIMARY",
        "run_id": run_id,
        "git_commit": get_git_commit(),
        "manifest_path": str(manifest_path),
        "manifest_sha256": msha,
        "order_seed": ORDER_SEED,
        "warmup_runs_per_config": WARMUP_RUNS,
        "measured_runs_per_config": MEASURED_RUNS,
        "environment_metadata": msg["env"],
        "isolated_tf_by_system": msg["tfs"],
        "high_variability_configs": msg["high_variability_configs"],
        "execution_log": msg["execution_log"],
        "records": msg["records"],
    }
    (run_dir / "exp4b_p2a_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    cols = [
        "config_id", "group_id", "system_key", "target_rel_l2", "solver_name", "interp",
        "requested_internal_steps", "rtol", "atol", "status",
        "nfe_median", "calib_integration_nfe", "calib_interpolation_nfe",
        "runtime_ms_median", "runtime_ms_iqr", "runtime_iqr_ratio", "high_variability_flag",
        "tf_median_us", "us_per_nfe", "t_net_hat_ms", "t_residual_raw_ms_est",
        "residual_fraction_est", "num_rel_l2", "phys_rel_l2",
    ]
    with (run_dir / "exp4b_p2a_results.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in msg["records"]:
            w.writerow(r)

    print(f"Completed 27 configs / 405 measured solves (flagged high var: {len(msg['high_variability_configs'])}). Output: {run_dir}")
    return run_dir


def main(argv: list[str] | None = None) -> int:
    global REF_DIR
    p = argparse.ArgumentParser(description="Experiment 4B Phase 2A: Primary Method A matched-accuracy benchmark.")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--ref-dir", type=Path, default=REF_DIR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--execute-phase2a", action="store_true")
    args = p.parse_args(argv)
    REF_DIR = args.ref_dir.resolve()

    if args.dry_run:
        for skey in ("lv", "fhn"):
            rp = REF_DIR / f"ref_{skey}_float64.npz"
            if not rp.is_file():
                print(f"ERROR: missing reference file: {rp}")
                return 2
        p1.enforce_cpu_single_thread()
        m = json.loads(args.manifest.read_text(encoding="utf-8"))
        print(json.dumps({
            "dry_run": True,
            "group_count": m["group_count"],
            "config_count": m["config_count"],
            "total_warmups": m["total_warmups"],
            "total_measured_solves": m["total_measured_solves"],
            "total_benchmark_solves": m["total_benchmark_solves"],
            "manifest_sha256": sha256_file(args.manifest),
            "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
        }, indent=2))
        return 0

    if not args.execute_phase2a:
        print("No action requested. Use --dry-run or --execute-phase2a.")
        return 0

    if os.environ.get("CONFIRM_EXP4B_PHASE2A") != "1":
        print("BLOCKED: set CONFIRM_EXP4B_PHASE2A=1 to authorize Experiment 4B Phase 2A benchmark.")
        return 2

    execute_phase2a(args.manifest, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
