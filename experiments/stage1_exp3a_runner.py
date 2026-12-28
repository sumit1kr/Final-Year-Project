"""Stage 1 Experiment 3A: Validation-aware two-part benchmark runner (+ historical baseline mode).

Part 1 (Fixed NFE): RK4 with step_size=0.075 over [0, 15] -> 200 internal steps, expected NFE=800.
Part 2 (Adaptive):  Dopri5 with rtol=1e-5, atol=1e-7.
Historical mode:    Separate verification of models/checkpoints/lv_h64.pt (never mixed with fresh models).

Key guarantees:
- Explicit --mode {pilot,final} resolves models/checkpoints/exp3a/{mode}/ by default.
- Explicit --group {primary,diagnostic} filters strictly by validation["all_tiers_passed"]
  from training_validation_report.json (never hardcoded by width) and verifies checkpoint SHA-256.
- Rejects empty checkpoint selections and blocks mixing historical lv_h64.pt into fresh groups.
- Round-based interleaved scheduling: 1 shared worker runs 20 warmups per config, then
  15 randomized rounds (1 measured solve per config per round).
- Solve-only timing boundary: torch.inference_mode() + time.perf_counter_ns() around odeint only.
- Flags IQR / median > 0.10 without dropping observations or auto-rerunning.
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
import copy
import csv
import hashlib
import json
import multiprocessing as mp
import platform
import queue as queue_mod
import random
import re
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
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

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
WATCHDOG_TIMEOUT_S = 120.0
BENCH_ORDER_SEED = 42
IQR_FLAG_THRESHOLD = 0.10

TF_SAMPLE_STATES = 50
TF_WARMUP_CALLS = 50
TF_MEASURED_CALLS = 1000

REF_SOLVER_METHOD = "DOP853"
REF_RTOL = 1e-10
REF_ATOL = 1e-12

HISTORICAL_LV_CHECKPOINT = ROOT_DIR / "models" / "checkpoints" / "lv_h64.pt"
LV_GROUND_TRUTH_PATH = ROOT_DIR / "data" / "trajectories" / "lotka-volterra_ground_truth.pt"
EXP3A_CHECKPOINT_ROOT = ROOT_DIR / "models" / "checkpoints" / "exp3a"
DEFAULT_PILOT_REPORT = ROOT_DIR / "experiments" / "logs" / "exp3a_pilot" / "training_validation_report.json"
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


def resolve_checkpoint_dir(mode: str, checkpoint_dir: Path | None) -> Path:
    if checkpoint_dir is not None:
        return checkpoint_dir
    return EXP3A_CHECKPOINT_ROOT / mode


def resolve_report_path(mode: str, report_path: Path | None) -> Path:
    if report_path is not None:
        return report_path
    if mode == "pilot":
        return DEFAULT_PILOT_REPORT
    raise ValueError("Explicit --report path is required when --mode final is used.")


def select_checkpoints_from_report(
    report_path: Path,
    checkpoint_dir: Path,
    group: str,
    verify_hashes: bool = True,
) -> list[dict[str, Any]]:
    """Selects checkpoints strictly from validation report records (never hardcoded by width)."""
    if group not in ("primary", "diagnostic"):
        raise ValueError(f"Invalid group: {group}")
    if not report_path.exists():
        raise FileNotFoundError(f"Validation report not found: {report_path}")
    if checkpoint_dir.resolve() == HISTORICAL_LV_CHECKPOINT.parent.resolve():
        raise ValueError("Refusing to mix historical checkpoints into Exp 3A fresh benchmark groups.")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    records = report.get("records", [])
    want_passed = group == "primary"
    selected: list[dict[str, Any]] = []

    for rec in records:
        all_passed = bool(rec["validation"]["all_tiers_passed"])
        if all_passed != want_passed:
            continue
        raw_path = Path(rec["checkpoint_path"])
        ckpt_path = raw_path if raw_path.is_absolute() else (ROOT_DIR / raw_path)
        if not ckpt_path.exists():
            # Fallback to explicit checkpoint_dir with matching filename only.
            candidate = checkpoint_dir / raw_path.name
            if not candidate.exists():
                raise FileNotFoundError(f"Checkpoint listed in report not found: {ckpt_path} or {candidate}")
            ckpt_path = candidate
        if ckpt_path.resolve() == HISTORICAL_LV_CHECKPOINT.resolve():
            raise ValueError("Historical lv_h64.pt cannot be selected in primary or diagnostic fresh groups.")
        expected_sha = rec.get("checkpoint_sha256")
        if verify_hashes:
            if not isinstance(expected_sha, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha.strip()):
                raise ValueError(f"Missing or invalid checkpoint_sha256 in report for {rec.get('model_id')}: {expected_sha!r}")
            actual_sha = sha256_file(ckpt_path)
            if actual_sha != expected_sha.strip().lower():
                raise ValueError(
                    f"SHA-256 mismatch for {ckpt_path}: expected {expected_sha}, got {actual_sha}"
                )
        else:
            actual_sha = expected_sha
        selected.append(
            {
                "model_id": rec["model_id"],
                "checkpoint_path": ckpt_path,
                "checkpoint_sha256": actual_sha,
                "width": int(rec["width"]),
                "training_seed": rec["training_seed"],
                "validation_status": "PASSED" if all_passed else "FAILED_VALIDATION",
                "validation_summary": rec["validation"],
            }
        )

    if not selected:
        raise ValueError(f"No checkpoints selected for group='{group}' from {report_path}.")
    return selected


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
            "rtol": 1e-5,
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


def build_interleaved_schedule(
    config_ids: list[str],
    measured_runs: int = MEASURED_RUNS,
    seed: int = BENCH_ORDER_SEED,
) -> list[dict[str, Any]]:
    """Builds a reproducible round-based interleaved schedule (1 measurement per config per round)."""
    if not config_ids:
        raise ValueError("Cannot build schedule from empty config list.")
    rng = random.Random(seed)
    schedule: list[dict[str, Any]] = []
    for round_idx in range(measured_runs):
        round_ids = list(config_ids)
        rng.shuffle(round_ids)
        for pos, cid in enumerate(round_ids):
            schedule.append({"round_idx": round_idx, "pos_in_round": pos, "config_id": cid})
    return schedule


def build_randomized_schedule(configs: list[dict[str, Any]], seed: int = BENCH_ORDER_SEED) -> list[dict[str, Any]]:
    """Legacy whole-configuration shuffle preserved for backward compatibility."""
    rng = random.Random(seed)
    ordered = list(configs)
    rng.shuffle(ordered)
    return ordered


def measure_isolated_tf(
    model: MLPVectorField,
    sample_states: torch.Tensor,
    warmup_calls: int = TF_WARMUP_CALLS,
    measured_calls: int = TF_MEASURED_CALLS,
) -> dict[str, Any]:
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
    return {"mse": round(mse, 10), "rel_l2": round(rel_l2, 10), "linf": round(linf, 10)}


def compute_neural_reference_trajectory(model: MLPVectorField, t_eval_np: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """High-precision float64 reference solve of the SAME learned vector field with convergence check."""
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

    tight_rtol, tight_atol = 1e-12, 1e-14
    sol_tight = solve_ivp(rhs, t_span, y0_f64, method=REF_SOLVER_METHOD, t_eval=t_eval_np, rtol=tight_rtol, atol=tight_atol)
    if not sol_tight.success or sol_tight.y.shape[1] != len(t_eval_np):
        raise RuntimeError(f"Tight neural reference convergence check failed: {sol_tight.message}")
    conv_err = compute_error_metrics(y_ref, sol_tight.y.T)
    return y_ref, {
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


def summarize_runtimes(
    raw_ms: list[float],
    raw_nfes: list[int],
    tf_us: float,
    iqr_flag_threshold: float = IQR_FLAG_THRESHOLD,
) -> dict[str, Any]:
    med_ms = float(statistics.median(raw_ms))
    q1, _, q3 = statistics.quantiles(raw_ms, n=4, method="inclusive")
    iqr_ms = float(q3 - q1)
    mean_ms = float(statistics.fmean(raw_ms))
    std_ms = float(statistics.stdev(raw_ms)) if len(raw_ms) > 1 else 0.0
    iqr_ratio = (iqr_ms / med_ms) if med_ms > 0 else float("nan")
    nfe_med = float(statistics.median(raw_nfes))
    t_net_hat_ms = (nfe_med * tf_us) / 1000.0
    t_res_raw_ms = med_ms - t_net_hat_ms
    t_res_clipped_ms = max(0.0, t_res_raw_ms)
    return {
        "nfe_median": nfe_med,
        "runtime_ms_median": round(med_ms, 6),
        "runtime_ms_iqr": round(iqr_ms, 6),
        "runtime_iqr_ratio": round(iqr_ratio, 6),
        "high_variability_flag": bool(np.isfinite(iqr_ratio) and iqr_ratio > iqr_flag_threshold),
        "runtime_ms_mean": round(mean_ms, 6),
        "runtime_ms_std": round(std_ms, 6),
        "us_per_nfe": round((med_ms * 1000.0) / nfe_med, 6) if nfe_med > 0 else float("nan"),
        "t_net_hat_ms": round(t_net_hat_ms, 6),
        # Derived estimate only — NOT directly measured solver CPU time.
        "t_residual_raw_ms_est": round(t_res_raw_ms, 6),
        "t_residual_clipped_ms_est": round(t_res_clipped_ms, 6),
        "residual_fraction_est": round(t_res_clipped_ms / med_ms, 6) if med_ms > 0 else float("nan"),
    }


def _interleaved_session_worker(
    config_payloads: list[dict[str, Any]],
    schedule: list[dict[str, Any]],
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
        y0_t = _t.tensor(Y0, dtype=_t.float32)
        t_t = _t.tensor(t_eval_np, dtype=_t.float32)

        nodes: dict[str, Any] = {}
        opts_map: dict[str, Any] = {}
        for cfg in config_payloads:
            cid = cfg["config_id"]
            vf = _Vf(**cfg["model_cfg"])
            vf.load_state_dict(cfg["state_dict"])
            vf.eval()
            spec = cfg["solver_spec"]
            nodes[cid] = _Node(vf, solver=spec["solver_name"], rtol=spec["rtol"], atol=spec["atol"])
            opts_map[cid] = spec["options"]

        raw_ms_map: dict[str, list[float]] = {c["config_id"]: [] for c in config_payloads}
        raw_nfe_map: dict[str, list[int]] = {c["config_id"]: [] for c in config_payloads}
        last_traj_map: dict[str, np.ndarray] = {}
        exec_log: list[dict[str, Any]] = []

        # 20 warmups per configuration before any measured observation.
        with _t.inference_mode():
            for cfg in config_payloads:
                cid = cfg["config_id"]
                for _ in range(WARMUP_RUNS):
                    _ = nodes[cid](y0_t, t_t, options=opts_map[cid])

            # 15 randomized rounds, 1 measured solve per config per round.
            for step_idx, entry in enumerate(schedule):
                cid = entry["config_id"]
                node = nodes[cid]
                node.reset_nfe()
                t0 = time.perf_counter_ns()
                traj = node(y0_t, t_t, options=opts_map[cid])
                t1 = time.perf_counter_ns()
                dt_ms = (t1 - t0) / 1e6
                nfe = int(node.nfe)
                raw_ms_map[cid].append(dt_ms)
                raw_nfe_map[cid].append(nfe)
                last_traj_map[cid] = traj.cpu().numpy().astype(np.float64)
                exec_log.append(
                    {
                        "step_idx": step_idx,
                        "round_idx": entry["round_idx"],
                        "pos_in_round": entry["pos_in_round"],
                        "config_id": cid,
                        "wall_ms": round(dt_ms, 6),
                        "nfe": nfe,
                    }
                )

        result_queue.put(("SUCCESS", raw_ms_map, raw_nfe_map, last_traj_map, exec_log, None))
    except Exception as exc:
        result_queue.put(("ERROR", {}, {}, {}, [], repr(exc)))


def run_interleaved_session_with_watchdog(
    config_payloads: list[dict[str, Any]],
    schedule: list[dict[str, Any]],
    t_eval_np: np.ndarray,
    timeout_s: float = WATCHDOG_TIMEOUT_S,
    _worker_fn: Any = _interleaved_session_worker,
) -> dict[str, Any]:
    """Runs an isolated spawn worker and drains the Queue BEFORE joining to prevent pipe deadlocks."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_worker_fn, args=(config_payloads, schedule, t_eval_np, q))
    p.start()
    try:
        # Read from the queue BEFORE p.join() so large payloads cannot block the child on a full pipe.
        status, raw_ms_map, raw_nfe_map, last_traj_map, exec_log, err = q.get(timeout=timeout_s)
    except queue_mod.Empty:
        if p.is_alive():
            p.terminate()
            p.join(timeout=5.0)
        return {"status": "TIMEOUT", "error": f"watchdog>{timeout_s}s"}
    except Exception as exc:
        if p.is_alive():
            p.terminate()
            p.join(timeout=5.0)
        return {"status": "PROCESS_ERROR", "error": repr(exc)}
    finally:
        if p.is_alive():
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5.0)
        else:
            p.join(timeout=5.0)
        q.close()
        q.join_thread()

    return {
        "status": status,
        "raw_ms_map": raw_ms_map,
        "raw_nfe_map": raw_nfe_map,
        "last_traj_map": last_traj_map,
        "exec_log": exec_log,
        "error": err,
        "exitcode": p.exitcode,
    }


def write_summary_csv(records: list[dict[str, Any]], csv_path: Path) -> None:
    fieldnames = [
        "config_id",
        "source_group",
        "validation_status",
        "part",
        "solver_name",
        "width",
        "depth",
        "num_params",
        "training_seed",
        "status",
        "nfe_median",
        "expected_nfe",
        "nfe_matches_expected",
        "runtime_ms_median",
        "runtime_ms_iqr",
        "runtime_iqr_ratio",
        "high_variability_flag",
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
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r.get(k) for k in fieldnames})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 1 Exp 3A validation-aware interleaved benchmark runner")
    p.add_argument("--mode", choices=("pilot", "final"), default="pilot")
    p.add_argument("--group", choices=("primary", "diagnostic"), default="primary")
    p.add_argument("--checkpoint-dir", type=Path, default=None)
    p.add_argument("--report", type=Path, default=None)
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
        if not HISTORICAL_LV_CHECKPOINT.exists():
            raise FileNotFoundError(f"Historical checkpoint not found: {HISTORICAL_LV_CHECKPOINT}")
        source_group = "historical_baseline"
        selected = [
            {
                "model_id": "lv_h64_historical",
                "checkpoint_path": HISTORICAL_LV_CHECKPOINT,
                "checkpoint_sha256": sha256_file(HISTORICAL_LV_CHECKPOINT),
                "width": 64,
                "training_seed": "historical",
                "validation_status": "HISTORICAL",
            }
        ]
    else:
        ckpt_dir = resolve_checkpoint_dir(args.mode, args.checkpoint_dir)
        report_path = resolve_report_path(args.mode, args.report)
        source_group = f"exp3a_{args.mode}_{args.group}"
        selected = select_checkpoints_from_report(
            report_path=report_path,
            checkpoint_dir=ckpt_dir,
            group=args.group,
            verify_hashes=True,
        )

    config_ids: list[str] = []
    config_meta: dict[str, dict[str, Any]] = {}
    for item in selected:
        for part in ("part1_rk4", "part2_dopri5"):
            cid = f"{source_group}_{item['model_id']}_{part}"
            config_ids.append(cid)
            config_meta[cid] = {"item": item, "part": part}

    schedule = build_interleaved_schedule(config_ids, measured_runs=MEASURED_RUNS, seed=args.order_seed)
    plan = {
        "source_group": source_group,
        "mode": args.mode if not args.historical_baseline else "historical",
        "group": args.group if not args.historical_baseline else "historical_baseline",
        "checkpoint_count": len(selected),
        "selected_models": [s["model_id"] for s in selected],
        "selected_widths": [s["width"] for s in selected],
        "validation_statuses": sorted({s["validation_status"] for s in selected}),
        "config_count": len(config_ids),
        "warmup_runs_per_config": WARMUP_RUNS,
        "measured_runs_per_config": MEASURED_RUNS,
        "total_planned_warmups": len(config_ids) * WARMUP_RUNS,
        "total_planned_measured": len(schedule),
        "scheduling": "round_based_interleaved_single_worker",
        "order_seed": args.order_seed,
        "iqr_flag_threshold": IQR_FLAG_THRESHOLD,
        "rk4_grid": grid_info,
        "dopri5": {"rtol": DOPRI5_RTOL, "atol": DOPRI5_ATOL},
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

    gt = torch.load(LV_GROUND_TRUTH_PATH, map_location="cpu", weights_only=True)
    t_gt = gt["t"].cpu().numpy().astype(np.float64)
    y_gt = gt["y"].cpu().numpy().astype(np.float64)
    t_eval_np = np.linspace(T_START, T_END, NUM_OUTPUT_POINTS, dtype=np.float64)
    y_phys_ref = CubicSpline(t_gt, y_gt, axis=0)(t_eval_np)
    sample_idx = np.linspace(0, len(t_gt) - 1, TF_SAMPLE_STATES, dtype=int)
    tf_states = torch.tensor(y_gt[sample_idx], dtype=torch.float32)

    tf_cache: dict[str, dict[str, Any]] = {}
    num_ref_cache: dict[str, np.ndarray] = {}
    num_ref_meta_cache: dict[str, dict[str, Any]] = {}
    config_payloads: list[dict[str, Any]] = []

    for cid in config_ids:
        item = config_meta[cid]["item"]
        spec = make_solver_spec(config_meta[cid]["part"])
        model, _ = load_lv_checkpoint(item["checkpoint_path"])
        csha = item["checkpoint_sha256"]
        if csha not in tf_cache:
            tf_cache[csha] = measure_isolated_tf(model, tf_states)
            rtraj, rmeta = compute_neural_reference_trajectory(model, t_eval_np)
            num_ref_cache[csha] = rtraj
            num_ref_meta_cache[csha] = rmeta
        config_payloads.append(
            {
                "config_id": cid,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "model_cfg": {
                    "state_dim": model.state_dim,
                    "hidden_dim": model.hidden_dim,
                    "num_layers": model.num_layers,
                    "activation": model.activation,
                    "augment_dim": model.augment_dim,
                },
                "solver_spec": spec,
            }
        )

    session = run_interleaved_session_with_watchdog(config_payloads, schedule, t_eval_np)
    if session["status"] != "SUCCESS":
        raise RuntimeError(f"Interleaved benchmark session failed: {session}")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_{source_group}"
    run_dir = args.output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    flagged: list[str] = []
    for cid in config_ids:
        item = config_meta[cid]["item"]
        spec = make_solver_spec(config_meta[cid]["part"])
        csha = item["checkpoint_sha256"]
        raw_ms = session["raw_ms_map"][cid]
        raw_nfes = session["raw_nfe_map"][cid]
        traj = session["last_traj_map"][cid]
        tf_info = tf_cache[csha]
        stats = summarize_runtimes(raw_ms, raw_nfes, tf_info["tf_median_us"])
        if stats["high_variability_flag"]:
            flagged.append(cid)
        num_err = compute_error_metrics(traj, num_ref_cache[csha])
        phys_err = compute_error_metrics(traj, y_phys_ref)
        nfe_match = (
            all(n == spec["expected_nfe"] for n in raw_nfes)
            if spec["expected_nfe"] is not None
            else None
        )
        ckpt_p = item["checkpoint_path"]
        rec = {
            "config_id": cid,
            "source_group": source_group,
            "validation_status": item["validation_status"],
            "part": spec["part"],
            "solver_name": spec["solver_name"],
            "width": item["width"],
            "depth": DEPTH,
            "num_params": (STATE_DIM * item["width"] + item["width"]) + (DEPTH - 1) * (item["width"] ** 2 + item["width"]) + (item["width"] * STATE_DIM + STATE_DIM),
            "training_seed": item["training_seed"],
            "status": "SUCCESS",
            "expected_nfe": spec["expected_nfe"],
            "nfe_matches_expected": nfe_match,
            "checkpoint_path": str(ckpt_p.relative_to(ROOT_DIR)).replace("\\", "/") if ckpt_p.is_relative_to(ROOT_DIR) else str(ckpt_p),
            "checkpoint_sha256": csha,
            "raw_runtimes_ms": raw_ms,
            "raw_nfes": raw_nfes,
            "neural_reference": num_ref_meta_cache[csha],
            **tf_info,
            **stats,
            **{f"num_{k}": v for k, v in num_err.items()},
            **{f"phys_{k}": v for k, v in phys_err.items()},
        }
        records.append(rec)

    payload = {
        "schema_version": "2.0",
        "experiment": "STAGE_1_EXP3A_BENCHMARK",
        "source_group": source_group,
        "run_id": run_id,
        "git_commit": get_git_commit(),
        "environment_metadata": env_meta,
        "protocol_metadata": plan,
        "high_variability_configs": flagged,
        "execution_log": session["exec_log"],
        "records": records,
    }
    prefix = f"{source_group}_results"
    (run_dir / f"{prefix}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_summary_csv(records, run_dir / f"{prefix}.csv")
    print(f"Completed {len(records)} configs (flagged high variability: {len(flagged)}). Output: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
