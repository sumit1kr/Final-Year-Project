"""Stage 1 Experiment 4A: Dopri5 Tolerance Sensitivity Runner.

Evaluates how adaptive tolerance requirements (rtol, atol) affect NFE,
solve-only CPU wall-clock runtime, numerical integration error, physical
trajectory prediction error, and surrogate approximation error on the two
historical validated Neural ODE checkpoints:
  - models/checkpoints/lv_h64.pt   (Lotka-Volterra, [0, 15], 150 points)
  - models/checkpoints/fhn_h64.pt  (FitzHugh-Nagumo, [0, 50], 200 points)

Key scientific guarantees:
- Precision separation: --precision {float64, float32} runs strictly separate
  studies. Default is float64 because float32 machine epsilon (~1.19e-7) sits
  at or above T4 (1e-7/1e-9) and T5 (1e-9/1e-11).
- Identical learned weights promoted to float64 via .double() when running
  float64 (original checkpoint files are never modified).
- Three separated error metrics (each with MSE, Rel-L2, L_inf):
    A. Numerical integration error (computed vs DOP853 float64 learned ref)
    B. Physical prediction error (computed vs DOP853 float64 analytical ref)
    C. Surrogate approximation error (learned ref vs analytical ref)
- Reference convergence checks at rtol=1e-13, atol=1e-15.
- Accepted / rejected steps recorded in a separate untimed diagnostic pass
  via torchdiffeq callbacks so solve-only timing is never contaminated.
- Failure isolation: each configuration runs inside its own bounded worker
  or guarded execution so a difficult tolerance (timeout, max_num_steps,
  non-finite state, dt underflow) cannot destroy other configs' evidence.
- Strict execution guard: actual benchmarking requires BOTH --execute-exp4a
  and CONFIRM_EXP4A_BENCHMARK=1.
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
from scipy.integrate import solve_ivp

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.vector_fields import MLPVectorField

# ==============================================================================
# Locked Experiment 4A Constants
# ==============================================================================

SOLVER_NAME = "dopri5"
TOLERANCE_LADDER: list[dict[str, Any]] = [
    {"tol_id": "T1", "rtol": 1e-2, "atol": 1e-4},
    {"tol_id": "T2", "rtol": 1e-3, "atol": 1e-5},
    {"tol_id": "T3", "rtol": 1e-5, "atol": 1e-7},
    {"tol_id": "T4", "rtol": 1e-7, "atol": 1e-9},
    {"tol_id": "T5", "rtol": 1e-9, "atol": 1e-11},
]

SYSTEM_CONFIGS: dict[str, dict[str, Any]] = {
    "lv": {
        "system_key": "lv",
        "system_name": "Lotka-Volterra",
        "checkpoint_path": "models/checkpoints/lv_h64.pt",
        "expected_sha256": "45beee209a40699ad196103d35396f3913154b8902b3954194d3048d147d5bcf",
        "ground_truth_path": "data/trajectories/lotka-volterra_ground_truth.pt",
        "state_dim": 2,
        "hidden_dim": 64,
        "num_layers": 2,
        "activation": "softplus",
        "expected_params": 4482,
        "y0": (1.0, 0.5),
        "t_start": 0.0,
        "t_end": 15.0,
        "num_output_points": 150,
    },
    "fhn": {
        "system_key": "fhn",
        "system_name": "FitzHugh-Nagumo",
        "checkpoint_path": "models/checkpoints/fhn_h64.pt",
        "expected_sha256": "da8e631dae4bcccb1b681a446df20977b4504969e35c8a11a240e662397e51ac",
        "ground_truth_path": "data/trajectories/fitzhugh-nagumo_ground_truth.pt",
        "state_dim": 2,
        "hidden_dim": 64,
        "num_layers": 2,
        "activation": "softplus",
        "expected_params": 4482,
        "y0": (-1.0, 1.0),
        "t_start": 0.0,
        "t_end": 50.0,
        "num_output_points": 200,
    },
}

WARMUP_RUNS = 20
MEASURED_RUNS = 15
BENCH_ORDER_SEED = 42
IQR_FLAG_THRESHOLD = 0.10
MAX_NUM_STEPS = 200_000
CONFIG_WATCHDOG_S = 60.0

TF_SAMPLE_STATES = 50
TF_WARMUP_CALLS = 50
TF_MEASURED_CALLS = 1000

REF_METHOD = "DOP853"
REF_RTOL = 1e-12
REF_ATOL = 1e-14
REF_CONV_RTOL = 1e-13
REF_CONV_ATOL = 1e-15

DEFAULT_OUTPUT_DIR = ROOT_DIR / "runs" / "exp4a_bench"


# ==============================================================================
# Helpers
# ==============================================================================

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
    return {"torch_threads": intra, "torch_interop_threads": inter}


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT_DIR,
            stderr=subprocess.DEVNULL,
        ).decode("utf-8").strip()
    except Exception:
        return "unknown"


def get_environment_metadata() -> dict[str, Any]:
    return {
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
    }


def quantile_linear(vals: list[float], p: float) -> float:
    s = sorted(vals)
    n = len(s)
    idx = p * (n - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (idx - lo) * (s[hi] - s[lo]))


def compute_error_metrics(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    """Compute MSE, Relative L2, and L_inf error between two (T, D) arrays."""
    pred64 = np.asarray(pred, dtype=np.float64)
    ref64 = np.asarray(ref, dtype=np.float64)
    if pred64.shape != ref64.shape:
        raise ValueError(f"Shape mismatch: {pred64.shape} vs {ref64.shape}")
    if not (np.all(np.isfinite(pred64)) and np.all(np.isfinite(ref64))):
        return {"mse": float("nan"), "rel_l2": float("nan"), "linf": float("nan")}
    diff = pred64 - ref64
    mse = float(np.mean(diff ** 2))
    ref_norm = float(np.linalg.norm(ref64))
    rel_l2 = float(np.linalg.norm(diff) / ref_norm) if ref_norm > 0 else float("nan")
    linf = float(np.max(np.abs(diff)))
    return {"mse": mse, "rel_l2": rel_l2, "linf": linf}


def analytical_rhs(system_key: str, _t: float, y: np.ndarray) -> np.ndarray:
    """Standard Lotka-Volterra and FitzHugh-Nagumo equations matching benchmarks/systems.py."""
    if system_key == "lv":
        # alpha=1.5, beta=1.0, gamma=3.0, delta=1.0
        x, p = float(y[0]), float(y[1])
        return np.array([1.5 * x - 1.0 * x * p, 1.0 * x * p - 3.0 * p], dtype=np.float64)
    if system_key == "fhn":
        # a=0.7, b=0.8, tau=12.5, I_ext=0.5
        v, w = float(y[0]), float(y[1])
        dv = v - (v ** 3) / 3.0 - w + 0.5
        dw = (v + 0.7 - 0.8 * w) / 12.5
        return np.array([dv, dw], dtype=np.float64)
    raise ValueError(f"Unknown system_key: {system_key}")


def build_t_eval(sys_cfg: dict[str, Any], dtype: torch.dtype) -> torch.Tensor:
    t_np = np.linspace(
        sys_cfg["t_start"],
        sys_cfg["t_end"],
        sys_cfg["num_output_points"],
        dtype=np.float64,
    )
    return torch.tensor(t_np, dtype=dtype)


def load_historical_model(sys_cfg: dict[str, Any], precision: str) -> tuple[MLPVectorField, str]:
    ckpt_path = ROOT_DIR / sys_cfg["checkpoint_path"]
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
    actual_sha = sha256_file(ckpt_path)
    if actual_sha != sys_cfg["expected_sha256"]:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch for {sys_cfg['checkpoint_path']}: "
            f"{actual_sha} != {sys_cfg['expected_sha256']}"
        )
    vf = MLPVectorField(
        state_dim=sys_cfg["state_dim"],
        hidden_dim=sys_cfg["hidden_dim"],
        num_layers=sys_cfg["num_layers"],
        activation=sys_cfg["activation"],
        augment_dim=0,
    )
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    vf.load_state_dict(state_dict)
    n_params = sum(p.numel() for p in vf.parameters())
    if n_params != sys_cfg["expected_params"]:
        raise ValueError(f"Expected {sys_cfg['expected_params']} params, got {n_params}")
    vf.eval()
    if precision == "float64":
        vf = vf.double()
    elif precision == "float32":
        vf = vf.float()
    else:
        raise ValueError(f"Unsupported precision: {precision}")
    return vf, actual_sha


class CountingFunc(torch.nn.Module):
    """Wraps a vector field to count NFE and optionally accepted/rejected steps."""

    def __init__(self, base_vf: MLPVectorField):
        super().__init__()
        self.base_vf = base_vf
        self.nfe = 0
        self.accepted_steps = 0
        self.rejected_steps = 0

    def reset_counters(self) -> None:
        self.nfe = 0
        self.accepted_steps = 0
        self.rejected_steps = 0

    def forward(self, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self.nfe += 1
        return self.base_vf(t, y)

    def callback_accept_step(self, t0: torch.Tensor, y0: torch.Tensor, dt: torch.Tensor) -> None:
        self.accepted_steps += 1

    def callback_reject_step(self, t0: torch.Tensor, y0: torch.Tensor, dt: torch.Tensor) -> None:
        self.rejected_steps += 1


def compute_reference_pair(
    system_key: str,
    sys_cfg: dict[str, Any],
    vf_f64: MLPVectorField,
) -> dict[str, Any]:
    """Compute float64 DOP853 references for both the analytical ODE and learned vector field."""
    t_eval = np.linspace(
        sys_cfg["t_start"],
        sys_cfg["t_end"],
        sys_cfg["num_output_points"],
        dtype=np.float64,
    )
    y0 = np.array(sys_cfg["y0"], dtype=np.float64)

    def phys_fn(t: float, y: np.ndarray) -> np.ndarray:
        return analytical_rhs(system_key, t, y)

    def neural_fn(t: float, y: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            yt = torch.tensor(y, dtype=torch.float64)
            tt = torch.tensor(t, dtype=torch.float64)
            return vf_f64(tt, yt).numpy()

    p_ref = solve_ivp(phys_fn, (t_eval[0], t_eval[-1]), y0, method=REF_METHOD, t_eval=t_eval, rtol=REF_RTOL, atol=REF_ATOL)
    p_chk = solve_ivp(phys_fn, (t_eval[0], t_eval[-1]), y0, method=REF_METHOD, t_eval=t_eval, rtol=REF_CONV_RTOL, atol=REF_CONV_ATOL)
    n_ref = solve_ivp(neural_fn, (t_eval[0], t_eval[-1]), y0, method=REF_METHOD, t_eval=t_eval, rtol=REF_RTOL, atol=REF_ATOL)
    n_chk = solve_ivp(neural_fn, (t_eval[0], t_eval[-1]), y0, method=REF_METHOD, t_eval=t_eval, rtol=REF_CONV_RTOL, atol=REF_CONV_ATOL)

    y_phys = p_ref.y.T
    y_neural = n_ref.y.T
    surrogate_err = compute_error_metrics(y_neural, y_phys)

    return {
        "t_eval": t_eval,
        "y_phys": y_phys,
        "y_neural": y_neural,
        "metadata": {
            "ref_method": REF_METHOD,
            "ref_dtype": "float64",
            "ref_rtol": REF_RTOL,
            "ref_atol": REF_ATOL,
            "phys_ref_nfev": int(p_ref.nfev),
            "phys_conv_check": compute_error_metrics(p_ref.y.T, p_chk.y.T),
            "neural_ref_nfev": int(n_ref.nfev),
            "neural_conv_check": compute_error_metrics(n_ref.y.T, n_chk.y.T),
            "surrogate_error_vs_phys": surrogate_err,
        },
    }


def measure_isolated_tf(
    vf: MLPVectorField,
    y_ref_np: np.ndarray,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Measure isolated forward evaluation latency T_f across sampled trajectory states."""
    idx = np.linspace(0, len(y_ref_np) - 1, TF_SAMPLE_STATES, dtype=int)
    states = [torch.tensor(y_ref_np[i], dtype=dtype) for i in idx]
    t0 = torch.tensor(0.0, dtype=dtype)
    with torch.inference_mode():
        for i in range(TF_WARMUP_CALLS):
            _ = vf(t0, states[i % len(states)])
        samples_us = []
        for i in range(TF_MEASURED_CALLS):
            s = states[i % len(states)]
            start = time.perf_counter_ns()
            _ = vf(t0, s)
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
        "tf_warmup_calls": TF_WARMUP_CALLS,
        "tf_measured_calls": TF_MEASURED_CALLS,
        "tf_sample_states": TF_SAMPLE_STATES,
    }


def build_config_list(systems: list[str], precision: str) -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    for skey in systems:
        scfg = SYSTEM_CONFIGS[skey]
        for tol in TOLERANCE_LADDER:
            configs.append({
                "config_id": f"exp4a_{precision}_{skey}_{tol['tol_id']}",
                "system_key": skey,
                "system_name": scfg["system_name"],
                "checkpoint_path": scfg["checkpoint_path"],
                "precision": precision,
                "solver_name": SOLVER_NAME,
                "tol_id": tol["tol_id"],
                "rtol": tol["rtol"],
                "atol": tol["atol"],
                "y0": list(scfg["y0"]),
                "t_start": scfg["t_start"],
                "t_end": scfg["t_end"],
                "num_output_points": scfg["num_output_points"],
                "expected_params": scfg["expected_params"],
            })
    return configs


def build_plan(systems: list[str], precision: str, output_dir: Path) -> dict[str, Any]:
    configs = build_config_list(systems, precision)
    return {
        "experiment": "STAGE_1_EXP4A",
        "solver": SOLVER_NAME,
        "precision": precision,
        "systems": systems,
        "config_count": len(configs),
        "warmup_runs_per_config": WARMUP_RUNS,
        "measured_runs_per_config": MEASURED_RUNS,
        "total_planned_warmups": len(configs) * WARMUP_RUNS,
        "total_planned_measured": len(configs) * MEASURED_RUNS,
        "total_planned_solves": len(configs) * (WARMUP_RUNS + MEASURED_RUNS),
        "scheduling": "failure_isolated_per_config_with_order_seed",
        "order_seed": BENCH_ORDER_SEED,
        "config_watchdog_s": CONFIG_WATCHDOG_S,
        "max_num_steps": MAX_NUM_STEPS,
        "iqr_flag_threshold": IQR_FLAG_THRESHOLD,
        "tolerance_ladder": TOLERANCE_LADDER,
        "reference_solver": {
            "method": REF_METHOD,
            "dtype": "float64",
            "rtol": REF_RTOL,
            "atol": REF_ATOL,
            "conv_rtol": REF_CONV_RTOL,
            "conv_atol": REF_CONV_ATOL,
        },
        "configs": configs,
        "output_dir": str(output_dir),
        "environment_metadata": get_environment_metadata(),
    }


def _single_config_worker(
    cfg: dict[str, Any],
    ref_bundle: dict[str, Any],
    tf_info: dict[str, Any],
    out_q: mp.Queue,
) -> None:
    """Execute one tolerance configuration in an isolated worker process."""
    try:
        enforce_cpu_single_thread()
        precision = cfg["precision"]
        dtype = torch.float64 if precision == "float64" else torch.float32
        sys_cfg = SYSTEM_CONFIGS[cfg["system_key"]]
        vf, ckpt_sha = load_historical_model(sys_cfg, precision)
        func = CountingFunc(vf)
        y0 = torch.tensor(sys_cfg["y0"], dtype=dtype)
        t_eval = build_t_eval(sys_cfg, dtype)
        opts = {"max_num_steps": MAX_NUM_STEPS}

        # Warmups (untimed)
        with torch.inference_mode():
            for _ in range(WARMUP_RUNS):
                func.reset_counters()
                _ = torchdiffeq.odeint(
                    func, y0, t_eval, method=SOLVER_NAME,
                    rtol=cfg["rtol"], atol=cfg["atol"], options=opts,
                )

        # Measured solves (solve-only timing boundary)
        raw_runtimes_ms: list[float] = []
        raw_nfes: list[int] = []
        last_pred_np = None
        with torch.inference_mode():
            for _ in range(MEASURED_RUNS):
                func.reset_counters()
                start = time.perf_counter_ns()
                sol = torchdiffeq.odeint(
                    func, y0, t_eval, method=SOLVER_NAME,
                    rtol=cfg["rtol"], atol=cfg["atol"], options=opts,
                )
                end = time.perf_counter_ns()
                raw_runtimes_ms.append((end - start) / 1e6)
                raw_nfes.append(int(func.nfe))
                last_pred_np = sol.detach().cpu().numpy()

        # Separate untimed diagnostic pass for accepted / rejected steps
        func.reset_counters()
        with torch.inference_mode():
            _ = torchdiffeq.odeint(
                func, y0, t_eval, method=SOLVER_NAME,
                rtol=cfg["rtol"], atol=cfg["atol"], options=opts,
            )
        accepted_steps = int(func.accepted_steps)
        rejected_steps = int(func.rejected_steps)

        med_ms = float(statistics.median(raw_runtimes_ms))
        iqr_ms = float(quantile_linear(raw_runtimes_ms, 0.75) - quantile_linear(raw_runtimes_ms, 0.25))
        iqr_ratio = iqr_ms / med_ms if med_ms > 0 else float("nan")
        nfe_med = float(statistics.median(raw_nfes))
        tf_med_us = float(tf_info["tf_median_us"])
        t_net_hat_ms = (nfe_med * tf_med_us) / 1000.0
        t_res_raw_ms = med_ms - t_net_hat_ms

        num_err = compute_error_metrics(last_pred_np, ref_bundle["y_neural"])
        phys_err = compute_error_metrics(last_pred_np, ref_bundle["y_phys"])

        record = {
            **cfg,
            "checkpoint_sha256": ckpt_sha,
            "status": "SUCCESS",
            "failure_reason": None,
            "raw_runtimes_ms": [round(x, 6) for x in raw_runtimes_ms],
            "raw_nfes": raw_nfes,
            "nfe_median": nfe_med,
            "accepted_steps_diag": accepted_steps,
            "rejected_steps_diag": rejected_steps,
            "runtime_ms_median": round(med_ms, 6),
            "runtime_ms_iqr": round(iqr_ms, 6),
            "runtime_iqr_ratio": round(iqr_ratio, 6),
            "high_variability_flag": bool(iqr_ratio > IQR_FLAG_THRESHOLD),
            "runtime_ms_mean": round(float(statistics.mean(raw_runtimes_ms)), 6),
            "runtime_ms_std": round(float(statistics.stdev(raw_runtimes_ms)), 6),
            "us_per_nfe": round((med_ms * 1000.0) / nfe_med, 6) if nfe_med > 0 else float("nan"),
            **tf_info,
            "t_net_hat_ms": round(t_net_hat_ms, 6),
            "t_residual_raw_ms_est": round(t_res_raw_ms, 6),
            "residual_fraction_est": round(t_res_raw_ms / med_ms, 6) if med_ms > 0 else float("nan"),
            "num_mse": num_err["mse"],
            "num_rel_l2": num_err["rel_l2"],
            "num_linf": num_err["linf"],
            "phys_mse": phys_err["mse"],
            "phys_rel_l2": phys_err["rel_l2"],
            "phys_linf": phys_err["linf"],
            "surrogate_mse": ref_bundle["metadata"]["surrogate_error_vs_phys"]["mse"],
            "surrogate_rel_l2": ref_bundle["metadata"]["surrogate_error_vs_phys"]["rel_l2"],
            "surrogate_linf": ref_bundle["metadata"]["surrogate_error_vs_phys"]["linf"],
        }
        out_q.put({"ok": True, "record": record})
    except Exception as exc:
        out_q.put({
            "ok": False,
            "record": {
                **cfg,
                "status": "FAILED",
                "failure_reason": f"{type(exc).__name__}: {exc}",
            },
        })


def run_config_with_watchdog(
    cfg: dict[str, Any],
    ref_bundle: dict[str, Any],
    tf_info: dict[str, Any],
    timeout_s: float = CONFIG_WATCHDOG_S,
) -> dict[str, Any]:
    """Run one config in a spawned process with safe queue drain before join."""
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    proc = ctx.Process(target=_single_config_worker, args=(cfg, ref_bundle, tf_info, out_q))
    proc.start()
    try:
        msg = out_q.get(timeout=timeout_s)
    except queue_mod.Empty:
        proc.terminate()
        proc.join(timeout=5.0)
        return {
            **cfg,
            "status": "TIMEOUT",
            "failure_reason": f"Exceeded config watchdog ({timeout_s}s)",
        }
    finally:
        proc.join(timeout=5.0)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=2.0)
        out_q.close()
    return msg["record"]


def execute_exp4a(systems: list[str], precision: str, output_dir: Path) -> Path:
    enforce_cpu_single_thread()
    plan = build_plan(systems, precision, output_dir)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_exp4a_{precision}"
    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    dtype = torch.float64 if precision == "float64" else torch.float32
    refs: dict[str, dict[str, Any]] = {}
    tfs: dict[str, dict[str, Any]] = {}
    for skey in systems:
        scfg = SYSTEM_CONFIGS[skey]
        vf_f64, _ = load_historical_model(scfg, "float64")
        refs[skey] = compute_reference_pair(skey, scfg, vf_f64)
        vf_prec, _ = load_historical_model(scfg, precision)
        tfs[skey] = measure_isolated_tf(vf_prec, refs[skey]["y_neural"], dtype)

    rng = random.Random(BENCH_ORDER_SEED)
    ordered_configs = list(plan["configs"])
    rng.shuffle(ordered_configs)

    records = []
    for cfg in ordered_configs:
        rec = run_config_with_watchdog(cfg, refs[cfg["system_key"]], tfs[cfg["system_key"]])
        records.append(rec)

    payload = {
        "schema_version": "exp4a_v1",
        "experiment": "STAGE_1_EXP4A",
        "run_id": run_id,
        "git_commit": get_git_commit(),
        "precision": precision,
        "plan": plan,
        "references": {k: v["metadata"] for k, v in refs.items()},
        "execution_order": [c["config_id"] for c in ordered_configs],
        "records": records,
    }
    json_path = run_dir / f"exp4a_{precision}_results.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    csv_path = run_dir / f"exp4a_{precision}_results.csv"
    cols = [
        "config_id", "system_key", "precision", "tol_id", "rtol", "atol", "status",
        "nfe_median", "accepted_steps_diag", "rejected_steps_diag",
        "runtime_ms_median", "runtime_ms_iqr", "runtime_iqr_ratio", "high_variability_flag",
        "tf_median_us", "us_per_nfe", "t_net_hat_ms", "t_residual_raw_ms_est",
        "residual_fraction_est", "num_rel_l2", "phys_rel_l2", "surrogate_rel_l2",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for r in records:
            writer.writerow(r)

    return run_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 1 Experiment 4A: Dopri5 tolerance sensitivity runner.")
    parser.add_argument("--precision", choices=["float64", "float32"], default="float64",
                        help="Numerical precision study to run (default: float64). Never mixed.")
    parser.add_argument("--system", choices=["lv", "fhn", "both"], default="both",
                        help="Target ODE system(s) (default: both).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Base output directory for run artifacts.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the planned configuration without running benchmarks.")
    parser.add_argument("--execute-exp4a", action="store_true",
                        help="Execute benchmark (requires CONFIRM_EXP4A_BENCHMARK=1).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    systems = ["lv", "fhn"] if args.system == "both" else [args.system]

    if args.dry_run:
        enforce_cpu_single_thread()
        plan = build_plan(systems, args.precision, args.output_dir)
        print(json.dumps({"dry_run": True, "plan": plan}, indent=2))
        return 0

    if not args.execute_exp4a:
        print("No action requested. Use --dry-run to inspect the plan, or --execute-exp4a when authorized.")
        return 0

    if os.environ.get("CONFIRM_EXP4A_BENCHMARK") != "1":
        print("BLOCKED: set CONFIRM_EXP4A_BENCHMARK=1 to authorize Experiment 4A execution.")
        return 2

    run_dir = execute_exp4a(systems, args.precision, args.output_dir)
    print(f"Completed Experiment 4A ({args.precision}). Output: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
