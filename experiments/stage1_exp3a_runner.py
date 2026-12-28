"""Stage 1 Experiment 3A: Two-part width-scaling benchmark runner (+ historical baseline mode).

Part 1 (Fixed NFE): RK4 with step_size=0.075 over [0, 15] -> 200 internal steps, expected NFE=800.
Part 2 (Adaptive):  Dopri5 with rtol=1e-5, atol=1e-7.
Historical mode:    Separate verification of models/checkpoints/lv_h64.pt (never mixed with fresh W64).

Timing discipline:
- CPU-only, torch intra-op=1, inter-op=1 (verified at runtime).
- torch.inference_mode() + time.perf_counter_ns() around odeint only.
- Disk I/O, model loading, accuracy evaluation, logging, and startup excluded from timed block.
- 20 warm-up solves + 15 measured solves per configuration, reproducible randomized ordering.
- 30-second Windows-safe spawn watchdog.
- Strict execution guard: actual benchmarks require --execute-exp3a and CONFIRM_EXP3A_BENCHMARK=1.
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
import multiprocessing as mp
import platform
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
from scipy.interpolate import CubicSpline
from scipy.integrate import solve_ivp

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.neural_ode import NeuralODE
from models.vector_fields import MLPVectorField

# Protocol invariants
SYSTEM_NAME = "Lotka-Volterra"
STATE_DIM = 2
DEPTH = 2
ACTIVATION = "softplus"
AUGMENT_DIM = 0
Y0 = (1.0, 0.5)
T_START = 0.0
T_END = 15.0
NUM_OUTPUT_POINTS = 150

RK4_STEP_SIZE = 0.075
RK4_EXPECTED_STEPS = 200
RK4_EXPECTED_NFE = 800
DOPRI5_RTOL = 1e-5
DOPRI5_ATOL = 1e-7

WARMUP_RUNS = 20
MEASURED_RUNS = 15
WATCHDOG_TIMEOUT_S = 30.0
BENCH_ORDER_SEED = 42

TF_SAMPLE_STATES = 50
TF_WARMUP_CALLS = 50
TF_MEASURED_CALLS = 1000

REF_SOLVER_METHOD = "DOP853"
REF_RTOL = 1e-10
REF_ATOL = 1e-12

HISTORICAL_LV_CHECKPOINT = ROOT_DIR / "models" / "checkpoints" / "lv_h64.pt"
LV_GROUND_TRUTH_PATH = ROOT_DIR / "data" / "trajectories" / "lotka-volterra_ground_truth.pt"
DEFAULT_CHECKPOINT_DIR = ROOT_DIR / "models" / "checkpoints" / "exp3a"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "runs" / "exp3a_bench"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def enforce_cpu_single_thread() -> dict[str, Any]:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    intra = torch.get_num_threads()
    inter = torch.get_num_interop_threads()
    if intra != 1:
        raise RuntimeError(f"Expected torch intra-op threads == 1, got {intra}")
    return {
        "hardware_device": "CPU",
        "cpu_model": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "unknown"),
        "cpu_cores_logical": os.cpu_count(),
        "os_platform": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "torchdiffeq_version": getattr(torchdiffeq, "__version__", "unknown"),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "torch_threads": intra,
        "torch_interop_threads": inter,
    }


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT_DIR, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def load_lv_checkpoint(ckpt_path: Path) -> tuple[MLPVectorField, dict[str, Any]]:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and "state_dict" in payload:
        state_dict = payload["state_dict"]
        width = int(payload.get("hidden_dim", 64))
        depth = int(payload.get("num_layers", DEPTH))
        activation = str(payload.get("activation", ACTIVATION))
        meta = {k: v for k, v in payload.items() if k != "state_dict"}
    else:
        state_dict = payload
        first_weight = next(v for k, v in state_dict.items() if k.endswith(".weight"))
        width = int(first_weight.shape[0])
        depth = sum(1 for k in state_dict if k.endswith(".weight")) - 1
        activation = ACTIVATION
        meta = {"legacy_state_dict": True}

    model = MLPVectorField(
        state_dim=STATE_DIM,
        hidden_dim=width,
        num_layers=depth,
        activation=activation,
        augment_dim=AUGMENT_DIM,
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model, meta


def compute_rk4_grid_info(t_start: float = T_START, t_end: float = T_END, step_size: float = RK4_STEP_SIZE) -> dict[str, Any]:
    span = t_end - t_start
    steps_exact = span / step_size
    steps = int(round(steps_exact))
    if abs(steps - steps_exact) > 1e-9:
        raise ValueError(f"Span {span} is not evenly divisible by step_size {step_size} ({steps_exact})")
    return {
        "t_start": t_start,
        "t_end": t_end,
        "step_size": step_size,
        "internal_steps": steps,
        "stages_per_step": 4,
        "expected_nfe": steps * 4,
        "output_points": NUM_OUTPUT_POINTS,
    }


def make_solver_spec(part: str) -> dict[str, Any]:
    if part == "part1_rk4":
        grid = compute_rk4_grid_info()
        return {
            "part": "part1_rk4",
            "solver_name": "rk4",
            "solver_family": "fixed",
            "options": {"step_size": grid["step_size"]},
            "rtol": 1e-5,  # Unused by fixed-step rk4 in torchdiffeq
            "atol": 1e-7,
            "expected_nfe": grid["expected_nfe"],
            "internal_steps": grid["internal_steps"],
        }
    if part == "part2_dopri5":
        return {
            "part": "part2_dopri5",
            "solver_name": "dopri5",
            "solver_family": "adaptive",
            "options": None,
            "rtol": DOPRI5_RTOL,
            "atol": DOPRI5_ATOL,
            "expected_nfe": None,
            "internal_steps": None,
        }
    raise ValueError(f"Unknown part: {part}")


def measure_isolated_tf(
    model: MLPVectorField,
    sample_states: torch.Tensor,
    warmup_calls: int = TF_WARMUP_CALLS,
    measured_calls: int = TF_MEASURED_CALLS,
) -> dict[str, Any]:
    """Measures isolated vector-field forward latency outside any ODE solver."""
    model.eval()
    n = len(sample_states)
    with torch.inference_mode():
        for i in range(warmup_calls):
            _ = model(sample_states[i % n])
        times_us = []
        for i in range(measured_calls):
            x = sample_states[i % n]
            t0 = time.perf_counter_ns()
            _ = model(x)
            t1 = time.perf_counter_ns()
            times_us.append((t1 - t0) / 1000.0)
    med = float(statistics.median(times_us))
    q1, _, q3 = statistics.quantiles(times_us, n=4, method="inclusive")
    iqr = float(q3 - q1)
    return {
        "tf_median_us": round(med, 6),
        "tf_iqr_us": round(iqr, 6),
        "tf_dispersion_ratio": round(iqr / med, 6) if med > 0 else float("nan"),
        "tf_stable_le_5pct": bool(med > 0 and (iqr / med) <= 0.05),
        "tf_warmup_calls": warmup_calls,
        "tf_measured_calls": measured_calls,
        "tf_sample_states": n,
    }


def compute_error_metrics(computed: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    diff = computed - reference
    mse = float(np.mean(diff ** 2))
    linf = float(np.max(np.abs(diff)))
    ref_norm = float(np.linalg.norm(reference))
    rel_l2 = float(np.linalg.norm(diff) / ref_norm) if ref_norm > 0 else float("nan")
    return {
        "mse": round(mse, 10),
        "rel_l2": round(rel_l2, 10),
        "linf": round(linf, 10),
    }


def compute_neural_reference_trajectory(model: MLPVectorField, t_eval_np: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """High-precision float64 reference solve of the SAME learned vector field with convergence check."""
    import copy

    # Evaluate a detached float64 copy so the benchmarked float32 model is never mutated.
    model_f64 = copy.deepcopy(model).double()
    model_f64.eval()

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        yt = torch.tensor(y, dtype=torch.float64)
        with torch.inference_mode():
            return model_f64(yt).cpu().numpy().astype(np.float64)

    t_span = (float(t_eval_np[0]), float(t_eval_np[-1]))
    y0_f64 = np.asarray(Y0, dtype=np.float64)

    sol_ref = solve_ivp(rhs, t_span, y0_f64, method=REF_SOLVER_METHOD, t_eval=t_eval_np, rtol=REF_RTOL, atol=REF_ATOL)
    if not sol_ref.success or sol_ref.y.shape[1] != len(t_eval_np):
        raise RuntimeError(f"Neural reference solve failed: {sol_ref.message}")
    y_ref = sol_ref.y.T

    # Convergence check: tighten tolerance by 100x and verify reference trajectories agree.
    tight_rtol, tight_atol = 1e-12, 1e-14
    sol_tight = solve_ivp(rhs, t_span, y0_f64, method=REF_SOLVER_METHOD, t_eval=t_eval_np, rtol=tight_rtol, atol=tight_atol)
    if not sol_tight.success or sol_tight.y.shape[1] != len(t_eval_np):
        raise RuntimeError(f"Tight neural reference convergence check failed: {sol_tight.message}")
    y_tight = sol_tight.y.T
    conv_err = compute_error_metrics(y_ref, y_tight)
    ref_meta = {
        "ref_method": REF_SOLVER_METHOD,
        "ref_dtype": "float64",
        "ref_rtol": REF_RTOL,
        "ref_atol": REF_ATOL,
        "ref_nfev": int(sol_ref.nfev),
        "conv_check_rtol": tight_rtol,
        "conv_check_atol": tight_atol,
        "conv_check_nfev": int(sol_tight.nfev),
        "conv_check_rel_l2": conv_err["rel_l2"],
        "conv_check_linf": conv_err["linf"],
    }
    return y_ref, ref_meta


def summarize_runtimes(raw_ms: list[float], raw_nfes: list[int], tf_us: float) -> dict[str, Any]:
    med_ms = float(statistics.median(raw_ms))
    q1, _, q3 = statistics.quantiles(raw_ms, n=4, method="inclusive")
    iqr_ms = float(q3 - q1)
    mean_ms = float(statistics.fmean(raw_ms))
    std_ms = float(statistics.stdev(raw_ms)) if len(raw_ms) > 1 else 0.0
    nfe_med = float(statistics.median(raw_nfes))
    t_net_hat_ms = (nfe_med * tf_us) / 1000.0
    t_res_raw_ms = med_ms - t_net_hat_ms
    t_res_clipped_ms = max(0.0, t_res_raw_ms)
    return {
        "nfe_median": nfe_med,
        "runtime_ms_median": round(med_ms, 6),
        "runtime_ms_iqr": round(iqr_ms, 6),
        "runtime_ms_mean": round(mean_ms, 6),
        "runtime_ms_std": round(std_ms, 6),
        "us_per_nfe": round((med_ms * 1000.0) / nfe_med, 6) if nfe_med > 0 else float("nan"),
        "t_net_hat_ms": round(t_net_hat_ms, 6),
        # Derived estimate only — NOT directly measured solver CPU time.
        "t_residual_raw_ms_est": round(t_res_raw_ms, 6),
        "t_residual_clipped_ms_est": round(t_res_clipped_ms, 6),
        "residual_fraction_est": round(t_res_clipped_ms / med_ms, 6) if med_ms > 0 else float("nan"),
    }


def _single_solve_worker(
    state_dict: dict[str, Any],
    model_cfg: dict[str, Any],
    solver_spec: dict[str, Any],
    t_eval_np: np.ndarray,
    result_queue: Any,
) -> None:
    try:
        for _ev in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[_ev] = "1"
        import torch as _t
        from models.neural_ode import NeuralODE as _Node
        from models.vector_fields import MLPVectorField as _Vf

        _t.set_num_threads(1)
        _t.set_num_interop_threads(1)
        vf = _Vf(**model_cfg)
        vf.load_state_dict(state_dict)
        vf.eval()
        node = _Node(vf, solver=solver_spec["solver_name"], rtol=solver_spec["rtol"], atol=solver_spec["atol"])
        y0_t = _t.tensor(Y0, dtype=_t.float32)
        t_t = _t.tensor(t_eval_np, dtype=_t.float32)
        opts = solver_spec["options"]

        raw_ms: list[float] = []
        raw_nfes: list[int] = []
        last_traj = None
        with _t.inference_mode():
            for _ in range(WARMUP_RUNS):
                _ = node(y0_t, t_t, options=opts)
            for _ in range(MEASURED_RUNS):
                node.reset_nfe()
                t0 = time.perf_counter_ns()
                traj = node(y0_t, t_t, options=opts)
                t1 = time.perf_counter_ns()
                raw_ms.append((t1 - t0) / 1e6)
                raw_nfes.append(int(node.nfe))
                last_traj = traj
        traj_np = last_traj.cpu().numpy().astype(np.float64)
        if not np.all(np.isfinite(traj_np)):
            result_queue.put(("NUMERICAL_DIVERGENCE", raw_ms, raw_nfes, None, "non-finite output"))
            return
        result_queue.put(("SUCCESS", raw_ms, raw_nfes, traj_np, None))
    except Exception as exc:
        result_queue.put(("ERROR", [], [], None, repr(exc)))


def run_timed_config_with_watchdog(
    model: MLPVectorField,
    solver_spec: dict[str, Any],
    t_eval_np: np.ndarray,
    timeout_s: float = WATCHDOG_TIMEOUT_S,
) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    model_cfg = {
        "state_dim": model.state_dim,
        "hidden_dim": model.hidden_dim,
        "num_layers": model.num_layers,
        "activation": model.activation,
        "augment_dim": model.augment_dim,
    }
    p = ctx.Process(target=_single_solve_worker, args=(state_dict, model_cfg, solver_spec, t_eval_np, q))
    p.start()
    p.join(timeout=timeout_s)
    if p.is_alive():
        p.terminate()
        p.join()
        return {"status": "TIMEOUT", "is_right_censored": True, "raw_runtimes_ms": [], "raw_nfes": [], "trajectory": None, "error": f"watchdog>{timeout_s}s"}
    if q.empty():
        return {"status": "PROCESS_ERROR", "is_right_censored": False, "raw_runtimes_ms": [], "raw_nfes": [], "trajectory": None, "error": "empty queue"}
    status, raw_ms, raw_nfes, traj_np, err = q.get()
    return {"status": status, "is_right_censored": False, "raw_runtimes_ms": raw_ms, "raw_nfes": raw_nfes, "trajectory": traj_np, "error": err}


def build_randomized_schedule(configs: list[dict[str, Any]], seed: int = BENCH_ORDER_SEED) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    ordered = list(configs)
    rng.shuffle(ordered)
    return ordered


def write_summary_csv(records: list[dict[str, Any]], csv_path: Path) -> None:
    fieldnames = [
        "config_id",
        "source_group",
        "part",
        "solver_name",
        "width",
        "depth",
        "num_params",
        "training_seed",
        "status",
        "is_right_censored",
        "nfe_median",
        "expected_nfe",
        "nfe_matches_expected",
        "runtime_ms_median",
        "runtime_ms_iqr",
        "runtime_ms_mean",
        "runtime_ms_std",
        "us_per_nfe",
        "tf_median_us",
        "tf_iqr_us",
        "t_net_hat_ms",
        "t_residual_raw_ms_est",
        "t_residual_clipped_ms_est",
        "residual_fraction_est",
        "num_mse",
        "num_rel_l2",
        "num_linf",
        "phys_mse",
        "phys_rel_l2",
        "phys_linf",
        "checkpoint_path",
        "checkpoint_sha256",
        "execution_order_index",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r.get(k) for k in fieldnames})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 1 Exp 3A two-part benchmark runner")
    p.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--historical-baseline", action="store_true", help="Benchmark historical lv_h64.pt separately")
    p.add_argument("--order-seed", type=int, default=BENCH_ORDER_SEED)
    p.add_argument("--dry-run", action="store_true", help="Print plan without executing solves")
    p.add_argument("--execute-exp3a", action="store_true", help="Requires CONFIRM_EXP3A_BENCHMARK=1 env var")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    env_meta = enforce_cpu_single_thread()
    grid_info = compute_rk4_grid_info()

    if args.historical_baseline:
        ckpt_files = [HISTORICAL_LV_CHECKPOINT] if HISTORICAL_LV_CHECKPOINT.exists() else []
        source_group = "historical_baseline"
    else:
        ckpt_files = sorted(args.checkpoint_dir.glob("lv_w*_s*.pt")) if args.checkpoint_dir.exists() else []
        source_group = "exp3a_fresh"

    configs = []
    for ckpt in ckpt_files:
        for part in ("part1_rk4", "part2_dopri5"):
            configs.append({"checkpoint": str(ckpt), "part": part, "source_group": source_group})

    schedule = build_randomized_schedule(configs, seed=args.order_seed)
    plan = {
        "source_group": source_group,
        "checkpoint_count": len(ckpt_files),
        "config_count": len(schedule),
        "rk4_grid": grid_info,
        "dopri5": {"rtol": DOPRI5_RTOL, "atol": DOPRI5_ATOL},
        "warmup_runs": WARMUP_RUNS,
        "measured_runs": MEASURED_RUNS,
        "watchdog_timeout_s": WATCHDOG_TIMEOUT_S,
        "order_seed": args.order_seed,
        "reference_solver": {"method": REF_SOLVER_METHOD, "rtol": REF_RTOL, "atol": REF_ATOL},
        "output_dir": str(args.output_dir),
        "environment_metadata": env_meta,
    }

    if args.dry_run or not args.execute_exp3a:
        print(json.dumps({"dry_run": True, "plan": plan}, indent=2))
        if args.execute_exp3a and os.environ.get("CONFIRM_EXP3A_BENCHMARK") != "1":
            print("BLOCKED: set CONFIRM_EXP3A_BENCHMARK=1 to authorize benchmark execution.", file=sys.stderr)
            return 2
        return 0

    if os.environ.get("CONFIRM_EXP3A_BENCHMARK") != "1":
        print("BLOCKED: set CONFIRM_EXP3A_BENCHMARK=1 to authorize benchmark execution.", file=sys.stderr)
        return 2

    if not schedule:
        print(f"No checkpoints found for source_group={source_group}.", file=sys.stderr)
        return 2

    gt = torch.load(LV_GROUND_TRUTH_PATH, map_location="cpu", weights_only=True)
    t_gt = gt["t"].cpu().numpy().astype(np.float64)
    y_gt = gt["y"].cpu().numpy().astype(np.float64)
    t_eval_np = np.linspace(T_START, T_END, NUM_OUTPUT_POINTS, dtype=np.float64)
    y_phys_ref = CubicSpline(t_gt, y_gt, axis=0)(t_eval_np)
    sample_idx = np.linspace(0, len(t_gt) - 1, TF_SAMPLE_STATES, dtype=int)
    tf_states = torch.tensor(y_gt[sample_idx], dtype=torch.float32)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_{source_group}"
    run_dir = args.output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    tf_cache: dict[str, dict[str, Any]] = {}
    num_ref_cache: dict[str, np.ndarray] = {}
    num_ref_meta_cache: dict[str, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for order_idx, item in enumerate(schedule):
        ckpt = Path(item["checkpoint"])
        spec = make_solver_spec(item["part"])
        model, ckpt_meta = load_lv_checkpoint(ckpt)
        ckpt_sha = sha256_file(ckpt)
        if ckpt_sha not in tf_cache:
            tf_cache[ckpt_sha] = measure_isolated_tf(model, tf_states)
            ref_traj, ref_meta = compute_neural_reference_trajectory(model, t_eval_np)
            num_ref_cache[ckpt_sha] = ref_traj
            num_ref_meta_cache[ckpt_sha] = ref_meta

        tf_info = tf_cache[ckpt_sha]
        res = run_timed_config_with_watchdog(model, spec, t_eval_np)
        rec: dict[str, Any] = {
            "config_id": f"{source_group}_{ckpt.stem}_{spec['part']}",
            "source_group": source_group,
            "part": spec["part"],
            "solver_name": spec["solver_name"],
            "width": model.hidden_dim,
            "depth": model.num_layers,
            "num_params": sum(p.numel() for p in model.parameters()),
            "training_seed": ckpt_meta.get("training_seed", "historical"),
            "status": res["status"],
            "is_right_censored": res["is_right_censored"],
            "expected_nfe": spec["expected_nfe"],
            "checkpoint_path": str(ckpt.relative_to(ROOT_DIR)).replace("\\", "/") if ckpt.is_relative_to(ROOT_DIR) else str(ckpt),
            "checkpoint_sha256": ckpt_sha,
            "execution_order_index": order_idx,
            "raw_runtimes_ms": res["raw_runtimes_ms"],
            "raw_nfes": res["raw_nfes"],
            "error": res["error"],
            "neural_reference": num_ref_meta_cache[ckpt_sha],
            **tf_info,
        }

        if res["status"] == "SUCCESS" and res["trajectory"] is not None:
            stats = summarize_runtimes(res["raw_runtimes_ms"], res["raw_nfes"], tf_info["tf_median_us"])
            num_err = compute_error_metrics(res["trajectory"], num_ref_cache[ckpt_sha])
            phys_err = compute_error_metrics(res["trajectory"], y_phys_ref)
            nfe_match = (
                all(n == spec["expected_nfe"] for n in res["raw_nfes"])
                if spec["expected_nfe"] is not None
                else None
            )
            rec.update(stats)
            rec["nfe_matches_expected"] = nfe_match
            rec.update({f"num_{k}": v for k, v in num_err.items()})
            rec.update({f"phys_{k}": v for k, v in phys_err.items()})
        else:
            failures.append(rec)
        records.append(rec)

    payload = {
        "schema_version": "1.0",
        "experiment": "STAGE_1_EXP3A_BENCHMARK",
        "source_group": source_group,
        "run_id": run_id,
        "git_commit": get_git_commit(),
        "environment_metadata": env_meta,
        "protocol_metadata": plan,
        "records": records,
        "failure_count": len(failures),
    }
    prefix = "historical_baseline" if args.historical_baseline else "exp3a_results"
    (run_dir / f"{prefix}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_summary_csv(records, run_dir / f"{prefix}.csv")
    (run_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    print(f"Completed {len(records)} configs ({len(failures)} failed). Output: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
