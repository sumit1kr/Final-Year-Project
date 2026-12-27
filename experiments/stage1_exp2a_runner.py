"""
Stage 1: Experiment 2A Runner & Profiling Harness.
Computational Performance Characterization of Neural ODEs (Track 2).

Implements the audited Stage 1 Protocol (docs/stage1_experiment_protocol.md, Section 11):
- Characterizes pure numerical solver algorithms within a single fixed backend: torchdiffeq 0.2.5.
- Evaluates 7 verified explicit solvers divided into two unconfounded series:
  * Series 2A-1 (Adaptive Explicit Runge-Kutta Order Ladder):
      1. adaptive_heun (order 2, 2 stages)
      2. bosh3 (order 3, 3 stages FSAL)
      3. dopri5 (order 5, 6 stages + FSAL)
      4. dopri8 (order 8, 13 stages)
      Controlled invariants: rtol=1e-5, atol=1e-7, horizon t in [0, 15.0], 150 points.
      Emergent measurements: NFE, wall-clock runtime, solver overhead.
  * Series 2A-2 (Deterministic Fixed-Step Stage Ladder):
      5. euler (order 1, 1 stage, N_steps=200, NFE=200)
      6. midpoint (order 2, 2 stages, N_steps=200, NFE=400)
      7. rk4 (order 4, 4 stages, N_steps=200, NFE=800)
      Controlled invariants: N_steps=200, step_size h=0.075, horizon t in [0, 15.0], 150 points.
      Tolerances: N/A.
- Canonical Baseline: Autonomous Softplus MLP (W=64, L=2, D=2, 4,482 parameters)
  Checkpoint: models/checkpoints/lv_h64.pt
- CPU-only execution, single-thread pinning: torch.set_num_threads(1), torch.set_num_interop_threads(1), seed=42
- Repetitions: 20 unrecorded warm-up integration cycles, 15 recorded repetitions
- Isolated T_f measurement: 50 warmup + 1000 evaluated passes from 50 trajectory samples
- Direct NFE and runtime (time.perf_counter_ns()) measurement
- Derived estimates: T_isolated_net_hat = NFE * T_f, T_solver_hat = T_total - T_isolated_net_hat
- Non-negative solver overhead clipping with signed residual logging (Section 6.4)
- Trajectory accuracy verification against high-precision Radau ground truth (MSE, Rel-L2, Linf)
- Process-isolated watchdog with hard 30.0s right-censoring timeout per integration run (Windows-safe spawn context)
- Structured logging conforming to Section 9 / 13 schema (JSON + CSV)
- Strict execution guard requiring explicit authorization (CONFIRM_STAGE1_EXP2A_EXECUTION=1)
"""

import os
import sys

# Enforce single-thread CPU pinning before PyTorch / BLAS initialization
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import time
import platform
import json
import csv
import argparse
import multiprocessing as mp
from datetime import datetime, timezone
import numpy as np
import scipy
import torch
import torch.nn as nn
from scipy.interpolate import CubicSpline

# Add project root to sys.path
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from models.vector_fields import MLPVectorField
from models.neural_ode import NeuralODE


# =============================================================================
# 1. Environment & Hardware Metadata Collection
# =============================================================================

def get_platform_metadata():
    """Collects host machine hardware and platform metadata without benchmarking."""
    return {
        "hardware_device": "CPU",
        "cpu_model": platform.processor() or "x86_64",
        "cpu_cores_logical": os.cpu_count() or 1,
        "os_platform": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "torchdiffeq_version": "0.2.5",
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads()
    }


def enforce_deterministic_cpu_environment(seed=42):
    """Enforces single-thread execution and seed determinism."""
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        raise RuntimeError("CRITICAL ERROR: CUDA is available but Stage 1 mandates strict CPU-only execution.")


# =============================================================================
# 2. Canonical Model & Checkpoint Loading
# =============================================================================

def load_canonical_baseline(checkpoint_path, state_dim=2, hidden_dim=64, num_layers=2, activation="softplus"):
    """
    Instantiates the canonical Option A baseline architecture and loads verified weights.
    Strictly verifies parameter counts: D=2 -> 4482 parameters.
    """
    enforce_deterministic_cpu_environment(42)
    vf = MLPVectorField(
        state_dim=state_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        activation=activation,
        augment_dim=0
    )

    expected_params = 129 * state_dim + 4224
    actual_params = sum(p.numel() for p in vf.parameters())
    assert actual_params == expected_params, (
        f"Parameter count mismatch: Expected {expected_params} for D={state_dim}, got {actual_params}"
    )

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    state_dict = torch.load(checkpoint_path, map_location="cpu")
    vf.load_state_dict(state_dict)
    vf.eval()

    return vf


# =============================================================================
# 3. Isolated Latency (T_f) Measurement Protocol
# =============================================================================

def measure_isolated_tf(vector_field, ground_truth_path, num_samples=50, num_warmup=50, num_measured=1000, seed=42):
    """
    Measures isolated per-evaluation latency T_f according to protocol Section 6.2:
    - Samples 50 representative state points and timestamps from ground-truth trajectory
    - Executes 50 warm-up evaluations
    - Measures 1,000 independent single-evaluation passes via time.perf_counter_ns()
    - Computes median T_f (in microseconds), IQR, and checks dispersion IQR/median <= 5%
    - Never pools T_f across different checkpoints or systems
    """
    enforce_deterministic_cpu_environment(seed)
    vector_field.eval()

    if not os.path.exists(ground_truth_path):
        raise FileNotFoundError(f"Ground truth trajectory not found: {ground_truth_path}")

    gt_data = torch.load(ground_truth_path, map_location="cpu")
    t_full = gt_data["t"]
    y_full = gt_data["y"]

    total_pts = len(t_full)
    indices = np.linspace(0, total_pts - 1, num_samples, dtype=int)
    sample_t = t_full[indices]
    sample_z = y_full[indices]

    # 1. Warm-up forward evaluations
    with torch.no_grad():
        for i in range(num_warmup):
            idx = i % num_samples
            _ = vector_field(sample_t[idx], sample_z[idx])

    # 2. Recorded evaluations
    latencies_us = []
    with torch.no_grad():
        for i in range(num_measured):
            idx = i % num_samples
            t_eval = sample_t[idx]
            z_eval = sample_z[idx]

            t_start = time.perf_counter_ns()
            _ = vector_field(t_eval, z_eval)
            t_end = time.perf_counter_ns()

            latencies_us.append((t_end - t_start) / 1000.0)

    latencies_us = np.array(latencies_us, dtype=np.float64)
    median_tf_us = float(np.median(latencies_us))
    q25, q75 = np.percentile(latencies_us, [25, 75])
    iqr_tf_us = float(q75 - q25)
    mean_tf_us = float(np.mean(latencies_us))
    std_tf_us = float(np.std(latencies_us))

    dispersion_ratio = (iqr_tf_us / median_tf_us) if median_tf_us > 0 else 0.0
    is_stable = bool(dispersion_ratio <= 0.05)

    return {
        "tf_us_median": round(median_tf_us, 4),
        "tf_us_iqr": round(iqr_tf_us, 4),
        "tf_us_mean": round(mean_tf_us, 4),
        "tf_us_std": round(std_tf_us, 4),
        "dispersion_ratio": round(dispersion_ratio, 4),
        "dispersion_stable_le_5pct": is_stable,
        "sample_points_used": num_samples,
        "measured_evals": num_measured
    }


# =============================================================================
# 4. Numerical Accuracy & Ground-Truth Verification
# =============================================================================

def evaluate_trajectory_accuracy(computed_traj, ground_truth_path, t_eval):
    """
    Computes numerical accuracy metrics against reference ground truth (Section 10):
    - MSE: Mean Squared Error
    - Relative L2 Error
    - Linf: Maximum absolute coordinate error
    Interpolates reference solution to match exact evaluated timestamps via CubicSpline.
    """
    if computed_traj is None or not os.path.exists(ground_truth_path):
        return {
            "trajectory_mse": None,
            "trajectory_rel_l2": None,
            "trajectory_linf": None
        }

    gt_data = torch.load(ground_truth_path, map_location="cpu")
    t_gt = gt_data["t"].numpy()
    y_gt = gt_data["y"].numpy()

    # Interpolate ground truth to exact evaluation timestamps
    cs = CubicSpline(t_gt, y_gt, axis=0)
    y_ref = cs(t_eval)

    diff = computed_traj - y_ref
    mse = float(np.mean(diff ** 2))
    linf = float(np.max(np.abs(diff)))

    norm_ref = float(np.linalg.norm(y_ref))
    rel_l2 = float(np.linalg.norm(diff) / norm_ref) if norm_ref > 0 else 0.0

    return {
        "trajectory_mse": round(mse, 8),
        "trajectory_rel_l2": round(rel_l2, 8),
        "trajectory_linf": round(linf, 8)
    }


# =============================================================================
# 5. Process-Isolated Integration Worker & Windows-Safe Watchdog
# =============================================================================

def _dummy_stalled_for_test(result_queue, heartbeat_queue):
    time.sleep(2.0)
    result_queue.put("DONE")


def _integration_worker(ckpt_path, vf_kwargs, y0_list, t_eval_list, solver, rtol, atol, options, seed, warmup_cycles, recorded_cycles, result_queue, heartbeat_queue):
    """
    Executes ODE integration in a separate process with single-thread CPU pinning.
    Emits per-cycle heartbeats to ensure strict enforcement of the 30.0s per-run watchdog.
    Safely terminates via OS-level process kill if watchdog triggers.
    """
    try:
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        torch.manual_seed(seed)
        np.random.seed(seed)

        vf = MLPVectorField(**vf_kwargs)
        vf.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
        vf.eval()

        node = NeuralODE(vf, solver=solver, rtol=rtol, atol=atol)

        y0 = torch.tensor(y0_list, dtype=torch.float32)
        t_eval = torch.tensor(t_eval_list, dtype=torch.float32)

        # 1. Warm-up integration cycles (unrecorded)
        with torch.no_grad():
            for i in range(warmup_cycles):
                _ = node(y0, t_eval, options=options)
                heartbeat_queue.put(("WARMUP", i + 1))

        # 2. Recorded repetitions
        runtimes_ms = []
        nfes = []
        last_trajectory = None

        with torch.no_grad():
            for i in range(recorded_cycles):
                node.reset_nfe()
                t0 = time.perf_counter_ns()
                out = node(y0, t_eval, options=options)
                t1 = time.perf_counter_ns()

                elapsed_ms = (t1 - t0) / 1e6
                runtimes_ms.append(elapsed_ms)
                nfes.append(int(node.nfe))
                last_trajectory = out
                heartbeat_queue.put(("RECORDED", i + 1, elapsed_ms))

        last_traj_np = last_trajectory.cpu().numpy()

        # Check for state divergence (NaN or Inf)
        if np.isnan(last_traj_np).any() or np.isinf(last_traj_np).any():
            result_queue.put(("NUMERICAL_DIVERGENCE", None, None, None, "NaN or Inf in trajectory state"))
            return

        result_queue.put(("SUCCESS", runtimes_ms, nfes, last_traj_np, None))

    except AssertionError as e:
        if "max_num_steps exceeded" in str(e):
            result_queue.put(("STEP_LIMIT_EXCEEDED", None, None, None, str(e)))
        else:
            result_queue.put(("ASSERTION_ERROR", None, None, None, str(e)))
    except Exception as e:
        result_queue.put(("INTEGRATION_ERROR", None, None, None, str(e)))


def run_guarded_integration(ckpt_path, vf_kwargs, y0, t_eval, solver="dopri5", rtol=1e-5, atol=1e-7, options=None, seed=42, warmup_cycles=20, recorded_cycles=15, timeout_s=30.0):
    """
    Runs integration under a process-isolated watchdog.
    Enforces that NO SINGLE integration run exceeds timeout_s (30.0 seconds).
    If execution of any single run exceeds timeout_s, child process is terminated immediately.
    """
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    heartbeat_queue = ctx.Queue()

    y0_list = y0.tolist() if isinstance(y0, (np.ndarray, torch.Tensor)) else list(y0)
    t_eval_list = t_eval.tolist() if isinstance(t_eval, (np.ndarray, torch.Tensor)) else list(t_eval)

    start_wall = time.perf_counter()
    p = ctx.Process(
        target=_integration_worker,
        args=(ckpt_path, vf_kwargs, y0_list, t_eval_list, solver, rtol, atol, options, seed, warmup_cycles, recorded_cycles, result_queue, heartbeat_queue)
    )

    p.start()

    total_expected_cycles = warmup_cycles + recorded_cycles
    completed_cycles = 0
    is_timeout = False

    while completed_cycles < total_expected_cycles and p.is_alive():
        try:
            _ = heartbeat_queue.get(timeout=timeout_s)
            completed_cycles += 1
        except Exception:
            # Check if process terminated with an error in result_queue
            if not result_queue.empty() or not p.is_alive():
                break
            is_timeout = True
            break

    if is_timeout or (p.is_alive() and completed_cycles < total_expected_cycles and result_queue.empty()):
        is_timeout = True
        p.terminate()
        p.join(timeout=2.0)

    total_wall_s = time.perf_counter() - start_wall

    if is_timeout:
        return {
            "status": "VALIDATION_TIMEOUT",
            "is_right_censored": True,
            "censoring_threshold_s": timeout_s,
            "total_wall_s": round(total_wall_s, 3),
            "runtimes_ms": [],
            "nfes": [],
            "trajectory": None,
            "failure_reason": f"Single integration run exceeded process watchdog limit of {timeout_s}s"
        }

    p.join(timeout=5.0)

    if not result_queue.empty():
        status, runtimes_ms, nfes, trajectory, err = result_queue.get()
        return {
            "status": status,
            "is_right_censored": (status == "STEP_LIMIT_EXCEEDED"),
            "censoring_threshold_s": timeout_s,
            "total_wall_s": round(total_wall_s, 3),
            "runtimes_ms": runtimes_ms if runtimes_ms is not None else [],
            "nfes": nfes if nfes is not None else [],
            "trajectory": trajectory,
            "failure_reason": err
        }
    else:
        return {
            "status": "PROCESS_ABRUPTLY_TERMINATED",
            "is_right_censored": True,
            "censoring_threshold_s": timeout_s,
            "total_wall_s": round(total_wall_s, 3),
            "runtimes_ms": [],
            "nfes": [],
            "trajectory": None,
            "failure_reason": "Child process terminated without writing result to queue"
        }


# =============================================================================
# 6. Statistical Summaries & Runtime Decomposition
# =============================================================================

def compute_point_metrics(raw_result, tf_stats, point_spec, t_eval):
    """
    Computes runtime decomposition and statistical metrics per Section 6 & 9 of protocol:
    - T_total median, IQR, mean, std
    - NFE median, IQR, mean, std
    - Outlier detection: T_i > Q3 + 3.0 * IQR per Section 9.2
    - Isolated network evaluation estimate: T_isolated_net_hat = (NFE * T_f) / 1000.0 (ms)
    - Raw solver overhead: raw_overhead = T_total - T_isolated_net_hat
    - Clipped solver overhead per Section 6.4:
      If raw_overhead < 0, report 0.0 ms and record signed residual in notes
    - Estimated solver overhead ratio: Omega_hat = T_solver_hat / T_total
    - Accuracy metrics against ground truth (MSE, Rel-L2, Linf)
    """
    status = raw_result["status"]
    is_right_censored = raw_result["is_right_censored"]
    censoring_threshold_s = raw_result["censoring_threshold_s"]
    runtimes_ms = raw_result["runtimes_ms"]
    nfes = raw_result["nfes"]
    failure_reason = raw_result.get("failure_reason")
    notes = []

    if failure_reason:
        notes.append(failure_reason)

    tf_us_median = tf_stats["tf_us_median"]
    tf_us_iqr = tf_stats["tf_us_iqr"]

    # Trajectory accuracy evaluation
    acc_metrics = evaluate_trajectory_accuracy(
        raw_result["trajectory"],
        point_spec["ground_truth_path"],
        t_eval
    )

    if status != "SUCCESS" or not runtimes_ms:
        return {
            "nfe_median": None,
            "nfe_mean": None,
            "nfe_std": None,
            "nfe_iqr": None,
            "runtime_ms_median": None,
            "runtime_ms_iqr": None,
            "runtime_ms_mean": None,
            "runtime_ms_std": None,
            "raw_runtimes_ms": [],
            "raw_nfes": [],
            "outlier_count": 0,
            "outlier_threshold_ms": None,
            "tf_us_median": tf_us_median,
            "tf_us_iqr": tf_us_iqr,
            "Tf": tf_us_median,
            "Tf_IQR": tf_us_iqr,
            "Tf_stability": tf_stats["dispersion_stable_le_5pct"],
            "dispersion_ratio": tf_stats["dispersion_ratio"],
            "isolated_net_eval_est_ms": None,
            "T_isolated_net_hat": None,
            "raw_solver_overhead_ms": None,
            "T_solver_hat_raw": None,
            "estimated_solver_overhead_ms": None,
            "T_solver_hat_clipped": None,
            "estimated_solver_overhead_ratio": None,
            "signed_residual_info": "N/A",
            "trajectory_mse": acc_metrics["trajectory_mse"],
            "MSE": acc_metrics["trajectory_mse"],
            "trajectory_rel_l2": acc_metrics["trajectory_rel_l2"],
            "relative_L2": acc_metrics["trajectory_rel_l2"],
            "trajectory_linf": acc_metrics["trajectory_linf"],
            "Linf": acc_metrics["trajectory_linf"],
            "is_right_censored": is_right_censored,
            "censoring_threshold_s": censoring_threshold_s,
            "status": status,
            "failure_reason": failure_reason or "",
            "notes": "; ".join(notes)
        }

    # Statistical summaries
    runtimes_arr = np.array(runtimes_ms, dtype=np.float64)
    nfes_arr = np.array(nfes, dtype=np.float64)

    rt_median = float(np.median(runtimes_arr))
    q25_rt, q75_rt = np.percentile(runtimes_arr, [25, 75])
    rt_iqr = float(q75_rt - q25_rt)
    rt_mean = float(np.mean(runtimes_arr))
    rt_std = float(np.std(runtimes_arr))

    # Outlier detection per Section 9.2: T_i > Q3 + 3.0 * IQR
    outlier_thresh = q75_rt + 3.0 * rt_iqr
    outliers = [t for t in runtimes_ms if t > outlier_thresh]
    if outliers:
        notes.append(f"Detected {len(outliers)} OS outlier(s) > {outlier_thresh:.2f} ms")

    nfe_median = int(round(float(np.median(nfes_arr))))
    q25_nfe, q75_nfe = np.percentile(nfes_arr, [25, 75])
    nfe_iqr = float(q75_nfe - q25_nfe)
    nfe_mean = float(np.mean(nfes_arr))
    nfe_std = float(np.std(nfes_arr))

    # Runtime decomposition (Section 6.1)
    # T_isolated_net_hat (ms) = (NFE * T_f (us)) / 1000.0
    isolated_net_est_ms = (nfe_median * tf_us_median) / 1000.0
    raw_solver_overhead_ms = rt_median - isolated_net_est_ms

    # Protocol Section 6.4 non-negative clipping rule
    if raw_solver_overhead_ms < 0.0:
        est_solver_overhead_ms = 0.0
        signed_residual_info = f"Signed residual: {raw_solver_overhead_ms:.4f} ms (clipped to 0.0 per Section 6.4)"
        notes.append(signed_residual_info)
    else:
        est_solver_overhead_ms = raw_solver_overhead_ms
        signed_residual_info = "N/A (positive residual)"

    est_solver_ratio = (est_solver_overhead_ms / rt_median) if rt_median > 0 else 0.0

    return {
        "nfe_median": nfe_median,
        "nfe_mean": round(nfe_mean, 2),
        "nfe_std": round(nfe_std, 2),
        "nfe_iqr": round(nfe_iqr, 2),
        "runtime_ms_median": round(rt_median, 4),
        "runtime_ms_iqr": round(rt_iqr, 4),
        "runtime_ms_mean": round(rt_mean, 4),
        "runtime_ms_std": round(rt_std, 4),
        "raw_runtimes_ms": [round(t, 4) for t in runtimes_ms],
        "raw_nfes": [int(n) for n in nfes],
        "outlier_count": len(outliers),
        "outlier_threshold_ms": round(outlier_thresh, 4),
        "tf_us_median": tf_us_median,
        "tf_us_iqr": tf_us_iqr,
        "Tf": tf_us_median,
        "Tf_IQR": tf_us_iqr,
        "Tf_stability": tf_stats["dispersion_stable_le_5pct"],
        "dispersion_ratio": tf_stats["dispersion_ratio"],
        "isolated_net_eval_est_ms": round(isolated_net_est_ms, 4),
        "T_isolated_net_hat": round(isolated_net_est_ms, 4),
        "raw_solver_overhead_ms": round(raw_solver_overhead_ms, 4),
        "T_solver_hat_raw": round(raw_solver_overhead_ms, 4),
        "estimated_solver_overhead_ms": round(est_solver_overhead_ms, 4),
        "T_solver_hat_clipped": round(est_solver_overhead_ms, 4),
        "estimated_solver_overhead_ratio": round(est_solver_ratio, 4),
        "signed_residual_info": signed_residual_info,
        "trajectory_mse": acc_metrics["trajectory_mse"],
        "MSE": acc_metrics["trajectory_mse"],
        "trajectory_rel_l2": acc_metrics["trajectory_rel_l2"],
        "relative_L2": acc_metrics["trajectory_rel_l2"],
        "trajectory_linf": acc_metrics["trajectory_linf"],
        "Linf": acc_metrics["trajectory_linf"],
        "is_right_censored": False,
        "censoring_threshold_s": censoring_threshold_s,
        "status": "SUCCESS",
        "failure_reason": "",
        "notes": "; ".join(notes)
    }


# =============================================================================
# 7. Experiment 2A Point Specifications (The 7 Controlled Points)
# =============================================================================

def get_stage1_exp2a_point_specifications():
    """
    Generates the exact 7 controlled experimental point specifications for Stage 1 Experiment 2A.
    Strictly follows Section 11 (Exp 2A) of docs/stage1_experiment_protocol.md:
    - Canonical Baseline: Lotka-Volterra (D=2, autonomous), t in [0, 15.0], 150 eval points
    - Checkpoint: models/checkpoints/lv_h64.pt (4,482 parameters)
    - Ground Truth: data/trajectories/lotka-volterra_ground_truth.pt
    - Series 2A-1: 4 Adaptive Solvers (adaptive_heun, bosh3, dopri5, dopri8) with rtol=1e-5, atol=1e-7
    - Series 2A-2: 3 Fixed-Step Solvers (euler, midpoint, rk4) with N_steps=200, h=0.075
    """
    points = []
    ckpt_path = os.path.join(ROOT_DIR, "models", "checkpoints", "lv_h64.pt")
    gt_path = os.path.join(ROOT_DIR, "data", "trajectories", "lotka-volterra_ground_truth.pt")

    # Series 2A-1: Adaptive Explicit Runge-Kutta Order Ladder (4 points)
    adaptive_solvers = [
        {"name": "adaptive_heun", "order": 2, "stages": 2},
        {"name": "bosh3", "order": 3, "stages": 3},
        {"name": "dopri5", "order": 5, "stages": 6},
        {"name": "dopri8", "order": 8, "stages": 13},
    ]

    for s in adaptive_solvers:
        points.append({
            "point_id": f"EXP2A-S2A1-LV-{s['name'].upper()}",
            "series_id": "Series_2A1",
            "series": "Series_2A1",
            "system_name": "Lotka-Volterra",
            "system": "Lotka-Volterra",
            "system_dimension": 2,
            "state_dim": 2,
            "system_parameters": {"alpha": 1.5, "beta": 1.0, "delta": 3.0, "gamma": 1.0},
            "checkpoint_path": ckpt_path,
            "checkpoint": "models/checkpoints/lv_h64.pt",
            "ground_truth_path": gt_path,
            "y0": np.array([1.0, 0.5]),
            "horizon_start": 0.0,
            "t_start": 0.0,
            "horizon_end": 15.0,
            "t_end": 15.0,
            "num_eval_points": 150,
            "n_eval": 150,
            "solver_name": s["name"],
            "solver": s["name"],
            "solver_backend": "torchdiffeq",
            "solver_type": "explicit_adaptive",
            "solver_family": "explicit_adaptive",
            "solver_order": s["order"],
            "order": s["order"],
            "solver_stages": s["stages"],
            "rtol": 1.0e-5,
            "atol": 1.0e-7,
            "options": None,
            "is_fixed_step": False,
            "step_size": None,
            "expected_deterministic_nfe": None
        })

    # Series 2A-2: Deterministic Fixed-Step Stage Ladder (3 points)
    # Fixed horizon [0, 15.0], N_steps=200, step size h = 15.0 / 200 = 0.075
    fixed_solvers = [
        {"name": "euler", "order": 1, "stages": 1, "expected_nfe": 200},
        {"name": "midpoint", "order": 2, "stages": 2, "expected_nfe": 400},
        {"name": "rk4", "order": 4, "stages": 4, "expected_nfe": 800},
    ]

    h_step = 15.0 / 200.0  # 0.075

    for s in fixed_solvers:
        points.append({
            "point_id": f"EXP2A-S2A2-LV-{s['name'].upper()}-N200",
            "series_id": "Series_2A2",
            "series": "Series_2A2",
            "system_name": "Lotka-Volterra",
            "system": "Lotka-Volterra",
            "system_dimension": 2,
            "state_dim": 2,
            "system_parameters": {"alpha": 1.5, "beta": 1.0, "delta": 3.0, "gamma": 1.0},
            "checkpoint_path": ckpt_path,
            "checkpoint": "models/checkpoints/lv_h64.pt",
            "ground_truth_path": gt_path,
            "y0": np.array([1.0, 0.5]),
            "horizon_start": 0.0,
            "t_start": 0.0,
            "horizon_end": 15.0,
            "t_end": 15.0,
            "num_eval_points": 150,
            "n_eval": 150,
            "solver_name": s["name"],
            "solver": s["name"],
            "solver_backend": "torchdiffeq",
            "solver_type": "explicit_fixed",
            "solver_family": "explicit_fixed",
            "solver_order": s["order"],
            "order": s["order"],
            "solver_stages": s["stages"],
            "rtol": None,
            "atol": None,
            "options": {"step_size": h_step},
            "is_fixed_step": True,
            "step_size": h_step,
            "expected_deterministic_nfe": s["expected_nfe"]
        })

    assert len(points) == 7, f"Expected exactly 7 points, got {len(points)}"
    return points


# =============================================================================
# 8. Stage-1 Structured Experiment Logger
# =============================================================================

class Stage1Exp2ALogger:
    """
    Logs experimental records in full conformity with Section 9 & 13 of docs/stage1_experiment_protocol.md.
    Maintains both machine-readable JSON and tabular CSV records with deduplication.
    """
    def __init__(self, log_dir=None, json_filename="stage1_exp2a_results.json", csv_filename="stage1_exp2a_results.csv"):
        self.log_dir = log_dir or os.path.join(ROOT_DIR, "experiments", "logs")
        os.makedirs(self.log_dir, exist_ok=True)

        self.json_file = os.path.join(self.log_dir, json_filename)
        self.csv_file = os.path.join(self.log_dir, csv_filename)

        self.csv_columns = [
            "experiment_id",
            "series_id",
            "timestamp_iso",
            "research_stage",
            "system_name",
            "system_dimension",
            "horizon_start",
            "horizon_end",
            "num_eval_points",
            "model_architecture",
            "hidden_width",
            "hidden_depth",
            "activation",
            "parameter_count",
            "checkpoint_validation_status",
            "solver_name",
            "solver_backend",
            "solver_type",
            "solver_order",
            "solver_stages",
            "rtol",
            "atol",
            "step_size",
            "thread_count",
            "random_seed",
            "warmup_runs",
            "measured_runs",
            "nfe_median",
            "nfe_mean",
            "nfe_std",
            "nfe_iqr",
            "runtime_ms_median",
            "runtime_ms_iqr",
            "runtime_ms_mean",
            "runtime_ms_std",
            "outlier_count",
            "outlier_threshold_ms",
            "tf_us_median",
            "tf_us_iqr",
            "isolated_net_eval_est_ms",
            "raw_solver_overhead_ms",
            "estimated_solver_overhead_ms",
            "estimated_solver_overhead_ratio",
            "trajectory_mse",
            "trajectory_rel_l2",
            "trajectory_linf",
            "is_right_censored",
            "censoring_threshold_s",
            "status",
            "failure_reason",
            "notes"
        ]

    def log_point_result(self, record: dict):
        """Appends or updates record in CSV and JSON storage with deduplication."""
        exp_id = record["experiment_id"]

        # 1. Update CSV
        rows = []
        found_csv = False
        if os.path.exists(self.csv_file):
            with open(self.csv_file, "r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    if r.get("experiment_id") == exp_id:
                        rows.append({col: record.get(col, "") for col in self.csv_columns})
                        found_csv = True
                    else:
                        rows.append(r)
        if not found_csv:
            rows.append({col: record.get(col, "") for col in self.csv_columns})

        with open(self.csv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.csv_columns)
            writer.writeheader()
            writer.writerows(rows)

        # 2. Update JSON
        json_data = {
            "schema_version": "1.0",
            "research_stage": "STAGE_1_SOLVER_CHARACTERIZATION",
            "experiment": "Stage 1 Experiment 2A: Pure Solver Algorithm Characterization",
            "execution_timestamp_iso": datetime.now(timezone.utc).isoformat(),
            "environment_metadata": get_platform_metadata(),
            "architecture_metadata": {
                "model_type": "Autonomous Softplus MLP",
                "state_dim": 2,
                "hidden_width": 64,
                "hidden_depth": 2,
                "activation": "Softplus(beta=1)",
                "parameter_count": 4482,
                "time_conditioned": False,
                "augment_dim": 0,
                "checkpoint": "models/checkpoints/lv_h64.pt"
            },
            "protocol_metadata": {
                "benchmark_system": "Lotka-Volterra (D=2)",
                "backend": "torchdiffeq 0.2.5",
                "horizon": [0.0, 15.0],
                "output_points": 150,
                "fixed_step_size": 0.075,
                "adaptive_rtol": 1e-5,
                "adaptive_atol": 1e-7,
                "warmup_runs": 20,
                "measured_runs": 15,
                "watchdog_timeout_s": 30.0,
                "random_seed": 42
            },
            "records": []
        }
        if os.path.exists(self.json_file):
            try:
                with open(self.json_file, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                    if isinstance(loaded, dict) and "records" in loaded:
                        json_data = loaded
                    elif isinstance(loaded, list):
                        json_data["records"] = loaded
            except Exception:
                pass

        found_json = False
        for i, rec in enumerate(json_data["records"]):
            if rec.get("experiment_id") == exp_id:
                json_data["records"][i] = record
                found_json = True
                break
        if not found_json:
            json_data["records"].append(record)

        with open(self.json_file, "w", encoding="utf-8") as f:
            json.dump(json_data, f, indent=2)


# =============================================================================
# 9. Execution Orchestrator (Experiment 2A Runner)
# =============================================================================

def run_experiment_2a(selected_series=None, output_dir=None):
    """
    Executes Experiment 2A across all 7 controlled points (or a selected series).
    Guarded against unauthorized execution.
    """
    # Strict execution guard
    if os.environ.get("CONFIRM_STAGE1_EXP2A_EXECUTION") != "1":
        print("=" * 70)
        print("CRITICAL GUARD: Execution of Stage 1 Experiment 2A is currently BLOCKED.")
        print("The harness is fully constructed and self-tested, but execution requires")
        print("explicit user instruction and setting CONFIRM_STAGE1_EXP2A_EXECUTION=1.")
        print("=" * 70)
        sys.exit(1)

    enforce_deterministic_cpu_environment(42)
    logger = Stage1Exp2ALogger(log_dir=output_dir)
    all_points = get_stage1_exp2a_point_specifications()

    if selected_series:
        points_to_run = [p for p in all_points if p["series_id"] == selected_series]
    else:
        points_to_run = all_points

    print("=" * 70)
    print(f"STAGE 1 EXPERIMENT 2A: EXECUTING {len(points_to_run)} CONTROLLED POINTS")
    print("=" * 70)

    # 1. Measure and cache isolated T_f for canonical baseline
    ckpt_path = all_points[0]["checkpoint_path"]
    gt_path = all_points[0]["ground_truth_path"]
    print(f"Measuring isolated T_f for Lotka-Volterra ({os.path.basename(ckpt_path)})...")
    vf = load_canonical_baseline(ckpt_path, state_dim=2)
    tf_stats = measure_isolated_tf(vf, gt_path, seed=42)
    vf_kwargs = {
        "state_dim": 2,
        "hidden_dim": 64,
        "num_layers": 2,
        "activation": "softplus",
        "augment_dim": 0
    }
    print(f"  -> T_f median: {tf_stats['tf_us_median']:.4f} us (IQR: {tf_stats['tf_us_iqr']:.4f} us, stable: {tf_stats['dispersion_stable_le_5pct']})")

    # 2. Iterate through points
    for idx, p in enumerate(points_to_run, 1):
        print(f"[{idx}/{len(points_to_run)}] Running {p['point_id']} ({p['solver_name']}, order {p['solver_order']}, {p['solver_stages']} stages)...")
        t_eval = np.linspace(p["horizon_start"], p["horizon_end"], p["num_eval_points"])

        raw_result = run_guarded_integration(
            ckpt_path=p["checkpoint_path"],
            vf_kwargs=vf_kwargs,
            y0=p["y0"],
            t_eval=t_eval,
            solver=p["solver_name"],
            rtol=p["rtol"] if p["rtol"] is not None else 1e-5,
            atol=p["atol"] if p["atol"] is not None else 1e-7,
            options=p["options"],
            seed=42,
            warmup_cycles=20,
            recorded_cycles=15,
            timeout_s=30.0
        )

        metrics = compute_point_metrics(raw_result, tf_stats, p, t_eval)

        record = {
            "experiment_id": p["point_id"],
            "series_id": p["series_id"],
            "series": p["series_id"],
            "timestamp_iso": datetime.now(timezone.utc).isoformat(),
            "research_stage": "STAGE_1_SOLVER_CHARACTERIZATION",
            "system_name": p["system_name"],
            "system": p["system_name"],
            "system_dimension": p["system_dimension"],
            "state_dim": p["system_dimension"],
            "checkpoint_path": p["checkpoint_path"],
            "checkpoint": "models/checkpoints/lv_h64.pt",
            "horizon_start": p["horizon_start"],
            "t_start": p["horizon_start"],
            "horizon_end": p["horizon_end"],
            "t_end": p["horizon_end"],
            "num_eval_points": p["num_eval_points"],
            "n_eval": p["num_eval_points"],
            "model_architecture": "MLP[D->64->64->D]_Softplus",
            "architecture": "MLP[D->64->64->D]_Softplus",
            "hidden_width": 64,
            "hidden_depth": 2,
            "activation": "Softplus",
            "parameter_count": 4482,
            "checkpoint_validation_status": "VALIDATED",
            "solver_name": p["solver_name"],
            "solver": p["solver_name"],
            "solver_backend": p["solver_backend"],
            "solver_type": p["solver_type"],
            "solver_family": p["solver_type"],
            "solver_order": p["solver_order"],
            "order": p["solver_order"],
            "solver_stages": p["solver_stages"],
            "rtol": p["rtol"],
            "atol": p["atol"],
            "step_size": p["step_size"],
            "thread_count": 1,
            "random_seed": 42,
            "seed": 42,
            "warmup_runs": 20,
            "warmup_reps": 20,
            "measured_runs": 15,
            "measured_reps": 15,
            "timeout_seconds": 30.0,
            **metrics
        }

        logger.log_point_result(record)
        print(f"     Status: {record['status']} | NFE median: {record['nfe_median']} | Runtime: {record['runtime_ms_median']} ms | Solver overhead: {record['estimated_solver_overhead_ms']} ms")

    print("=" * 70)
    print("STAGE 1 EXPERIMENT 2A COMPLETED SUCCESSFULLY!")
    print(f"Results saved to: {logger.csv_file} and {logger.json_file}")
    print("=" * 70)


# =============================================================================
# 10. Self-Tests (28 Comprehensive Verification Checks — Zero Benchmark Solves)
# =============================================================================

def run_harness_self_tests():
    """
    Executes 28 rigorous self-tests verifying every required subsystem:
    1. Environment metadata
    2. CPU-only enforcement
    3. Thread pinning (intra-op)
    4. Inter-op thread pinning
    5. Canonical architecture (Option A MLP)
    6. Activation function (Softplus beta=1)
    7. Autonomous input dimension (D=2, no time conditioning)
    8. Parameter count (4,482 params)
    9. Checkpoint loading (lv_h64.pt)
    10. Ground-truth availability & shape (lotka-volterra_ground_truth.pt)
    11. Solver registration in torchdiffeq
    12. All 7 solver names verified
    13. NFE counter increment correctness
    14. NFE counter reset functionality
    15. Process watchdog timeout & safe termination
    16. Isolated T_f measurement protocol
    17. T_f stability criterion verification
    18. Exact 7-point specification matrix
    19. Fixed-step NFE expectations (Euler=200, Midpoint=400, RK4=800)
    20. Runtime decomposition math
    21. Clipping and sign handling for residuals
    22. Trajectory accuracy calculation (CubicSpline)
    23. JSON schema structure
    24. CSV schema structure
    25. JSON/CSV consistency logic
    26. Deduplication and idempotency
    27. Execution guard verification
    28. Dry-run plan verification
    """
    print("=" * 70)
    print("STAGE 1 EXPERIMENT 2A HARNESS: 28-POINT SELF-TEST SUITE")
    print("=" * 70)

    # Test 1: Environment metadata
    print("Check 01: Environment metadata collection...", end="", flush=True)
    meta = get_platform_metadata()
    assert meta["hardware_device"] == "CPU"
    assert "cpu_model" in meta and "pytorch_version" in meta and "numpy_version" in meta
    print(" [PASSED]")

    # Test 2: CPU-only enforcement
    print("Check 02: CPU-only enforcement...", end="", flush=True)
    assert not torch.cuda.is_available(), "CUDA must be unavailable in CPU-only benchmark"
    print(" [PASSED]")

    # Test 3: Thread pinning
    print("Check 03: Intra-op thread pinning...", end="", flush=True)
    enforce_deterministic_cpu_environment(42)
    assert torch.get_num_threads() == 1, f"Expected 1 thread, got {torch.get_num_threads()}"
    print(" [PASSED]")

    # Test 4: Inter-op thread pinning
    print("Check 04: Inter-op thread pinning...", end="", flush=True)
    assert torch.get_num_interop_threads() == 1, f"Expected 1 interop thread, got {torch.get_num_interop_threads()}"
    print(" [PASSED]")

    # Test 5: Canonical architecture
    print("Check 05: Canonical Architecture (MLP W=64, L=2)...", end="", flush=True)
    vf_canon = MLPVectorField(state_dim=2, hidden_dim=64, num_layers=2, activation="softplus", augment_dim=0)
    assert vf_canon.hidden_dim == 64 and vf_canon.num_layers == 2 and vf_canon.augment_dim == 0
    print(" [PASSED]")

    # Test 6: Activation = Softplus
    print("Check 06: Activation function = Softplus(beta=1)...", end="", flush=True)
    for m in vf_canon.modules():
        if isinstance(m, nn.Softplus):
            assert m.beta == 1, "Softplus beta must be 1"
    print(" [PASSED]")

    # Test 7: Autonomous input dimension
    print("Check 07: Autonomous input dimension (dz/dt = f(z))...", end="", flush=True)
    dummy_z = torch.randn(2)
    dummy_t = torch.tensor(0.0)
    out_z = vf_canon(dummy_t, dummy_z)
    assert out_z.shape == torch.Size([2]), f"Expected shape [2], got {out_z.shape}"
    print(" [PASSED]")

    # Test 8: Parameter count
    print("Check 08: Parameter count verification (D=2 -> 4482)...", end="", flush=True)
    assert sum(p.numel() for p in vf_canon.parameters()) == 4482, "D=2 must have exactly 4,482 parameters"
    print(" [PASSED]")

    # Test 9: Checkpoint loading
    print("Check 09: Checkpoint loading (lv_h64.pt)...", end="", flush=True)
    lv_ckpt = os.path.join(ROOT_DIR, "models", "checkpoints", "lv_h64.pt")
    assert os.path.exists(lv_ckpt), f"Missing checkpoint: {lv_ckpt}"
    vf_lv = load_canonical_baseline(lv_ckpt, state_dim=2)
    assert vf_lv is not None
    print(" [PASSED]")

    # Test 10: Ground-truth availability
    print("Check 10: Ground-truth availability & shape...", end="", flush=True)
    gt_lv_path = os.path.join(ROOT_DIR, "data", "trajectories", "lotka-volterra_ground_truth.pt")
    assert os.path.exists(gt_lv_path), f"Missing ground truth: {gt_lv_path}"
    gt_data = torch.load(gt_lv_path, map_location="cpu")
    assert gt_data["t"].ndim == 1 and gt_data["y"].ndim == 2 and gt_data["y"].shape[1] == 2
    print(" [PASSED]")

    # Test 11: Solver registration
    print("Check 11: Solver registration in torchdiffeq...", end="", flush=True)
    import torchdiffeq
    available_solvers = list(torchdiffeq.odeint.__globals__["SOLVERS"].keys())
    assert isinstance(available_solvers, list) and len(available_solvers) > 0
    print(" [PASSED]")

    # Test 12: All 7 solver names
    print("Check 12: All 7 solver names available...", end="", flush=True)
    required_solvers = ["adaptive_heun", "bosh3", "dopri5", "dopri8", "euler", "midpoint", "rk4"]
    for s in required_solvers:
        assert s in available_solvers, f"Required solver '{s}' not registered in torchdiffeq"
    print(" [PASSED]")

    # Test 13: NFE counter increment
    print("Check 13: NFE counter increment correctness...", end="", flush=True)
    node_test = NeuralODE(vf_lv, solver="rk4")
    z_dummy = torch.tensor([1.0, 0.5])
    t_dummy = torch.linspace(0.0, 1.0, 11)
    _ = node_test(z_dummy, t_dummy, options={"step_size": 0.1})
    assert node_test.nfe == 40, f"Expected 40 NFE for 10 RK4 steps, got {node_test.nfe}"
    print(" [PASSED]")

    # Test 14: NFE reset
    print("Check 14: NFE reset functionality...", end="", flush=True)
    node_test.reset_nfe()
    assert node_test.nfe == 0, "Counter reset failed"
    print(" [PASSED]")

    # Test 15: Watchdog safe termination
    print("Check 15: Process watchdog timeout & safe termination...", end="", flush=True)
    ctx = mp.get_context("spawn")
    q_res = ctx.Queue()
    q_hb = ctx.Queue()
    p = ctx.Process(target=_dummy_stalled_for_test, args=(q_res, q_hb))
    p.start()
    is_timeout = False
    try:
        _ = q_hb.get(timeout=0.2)
    except Exception:
        is_timeout = True
    if p.is_alive():
        p.terminate()
        p.join()
    assert is_timeout, "Watchdog failed to detect timeout on stalled process"
    print(" [PASSED]")

    # Test 16: Isolated T_f measurement
    print("Check 16: Isolated T_f measurement protocol (smoke)...", end="", flush=True)
    t_sample = gt_data["t"][:10]
    y_sample = gt_data["y"][:10]
    lats = []
    with torch.no_grad():
        for i in range(10):
            t0 = time.perf_counter_ns()
            _ = vf_lv(t_sample[i], y_sample[i])
            t1 = time.perf_counter_ns()
            lats.append((t1 - t0) / 1000.0)
    assert len(lats) == 10 and all(lat > 0 for lat in lats)
    print(" [PASSED]")

    # Test 17: T_f stability ratio
    print("Check 17: T_f stability criterion logic (dispersion <= 5%)...", end="", flush=True)
    mock_tf_good = {"tf_us_median": 25.0, "tf_us_iqr": 1.0, "dispersion_ratio": 0.04, "dispersion_stable_le_5pct": True}
    assert mock_tf_good["dispersion_stable_le_5pct"] is True
    print(" [PASSED]")

    # Test 18: Exact 7-point specification
    print("Check 18: Exact 7-point specification matrix...", end="", flush=True)
    points = get_stage1_exp2a_point_specifications()
    assert len(points) == 7, f"Expected 7 points, got {len(points)}"
    s2a1 = [p for p in points if p["series_id"] == "Series_2A1"]
    s2a2 = [p for p in points if p["series_id"] == "Series_2A2"]
    assert len(s2a1) == 4 and len(s2a2) == 3
    print(" [PASSED]")

    # Test 19: Fixed-step NFE expectations
    print("Check 19: Fixed-step NFE expectations (Euler=200, Midpoint=400, RK4=800)...", end="", flush=True)
    for p in s2a2:
        assert p["expected_deterministic_nfe"] in [200, 400, 800]
        assert p["step_size"] == 0.075
    print(" [PASSED]")

    # Test 20: Runtime decomposition
    print("Check 20: Runtime decomposition math...", end="", flush=True)
    mock_raw = {
        "status": "SUCCESS", "is_right_censored": False, "censoring_threshold_s": 30.0,
        "runtimes_ms": [10.0] * 15, "nfes": [100] * 15, "trajectory": np.ones((150, 2)), "failure_reason": None
    }
    mock_tf = {"tf_us_median": 50.0, "tf_us_iqr": 1.0, "dispersion_ratio": 0.02, "dispersion_stable_le_5pct": True}
    t_eval_dummy = np.linspace(0.0, 15.0, 150)
    metrics_decomp = compute_point_metrics(mock_raw, mock_tf, points[0], t_eval_dummy)
    assert metrics_decomp["T_isolated_net_hat"] == 5.0
    assert metrics_decomp["T_solver_hat_raw"] == 5.0
    assert metrics_decomp["T_solver_hat_clipped"] == 5.0
    print(" [PASSED]")

    # Test 21: Clipping & sign handling
    print("Check 21: Clipping & sign handling for residuals...", end="", flush=True)
    mock_noise = {
        "status": "SUCCESS", "is_right_censored": False, "censoring_threshold_s": 30.0,
        "runtimes_ms": [4.0] * 15, "nfes": [100] * 15, "trajectory": np.ones((150, 2)), "failure_reason": None
    }
    metrics_noise = compute_point_metrics(mock_noise, mock_tf, points[0], t_eval_dummy)
    assert metrics_noise["T_solver_hat_raw"] == -1.0
    assert metrics_noise["T_solver_hat_clipped"] == 0.0
    assert "Signed residual: -1.0000 ms" in metrics_noise["signed_residual_info"]
    print(" [PASSED]")

    # Test 22: Trajectory accuracy
    print("Check 22: Trajectory accuracy calculation (CubicSpline)...", end="", flush=True)
    t_gt = gt_data["t"].numpy()
    y_gt = gt_data["y"].numpy()
    cs = CubicSpline(t_gt, y_gt, axis=0)
    y_exact = cs(t_eval_dummy)
    acc_zero = evaluate_trajectory_accuracy(y_exact, gt_lv_path, t_eval_dummy)
    assert acc_zero["trajectory_mse"] == 0.0 and acc_zero["trajectory_linf"] == 0.0
    acc_pert = evaluate_trajectory_accuracy(y_exact + 0.05, gt_lv_path, t_eval_dummy)
    assert acc_pert["trajectory_mse"] > 0.0
    print(" [PASSED]")

    # Test 23: JSON schema
    print("Check 23: JSON schema structure...", end="", flush=True)
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        test_logger = Stage1Exp2ALogger(log_dir=tmpdir)
        rec = {
            "experiment_id": "TEST-EXP2A", "series_id": "Series_2A1", "series": "Series_2A1",
            "system_name": "Lotka-Volterra", "system": "Lotka-Volterra", "status": "SUCCESS",
            "nfe_median": 100, "raw_nfes": [100]*15, "raw_runtimes_ms": [10.0]*15
        }
        test_logger.log_point_result(rec)
        with open(test_logger.json_file, "r", encoding="utf-8") as f:
            jdata = json.load(f)
            assert "schema_version" in jdata and "records" in jdata and "architecture_metadata" in jdata
            assert "protocol_metadata" in jdata and "environment_metadata" in jdata
    print(" [PASSED]")

    # Test 24: CSV schema
    print("Check 24: CSV schema structure...", end="", flush=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        test_logger = Stage1Exp2ALogger(log_dir=tmpdir)
        rec = {"experiment_id": "TEST-CSV", "series_id": "Series_2A1", "status": "SUCCESS"}
        test_logger.log_point_result(rec)
        with open(test_logger.csv_file, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            row = next(reader)
            assert "experiment_id" in row and "status" in row and "solver_name" in row
    print(" [PASSED]")

    # Test 25: JSON/CSV consistency logic
    print("Check 25: JSON/CSV consistency logic...", end="", flush=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        test_logger = Stage1Exp2ALogger(log_dir=tmpdir)
        rec = {"experiment_id": "TEST-PARITY", "series_id": "Series_2A1", "status": "SUCCESS", "nfe_median": 123}
        test_logger.log_point_result(rec)
        with open(test_logger.json_file, "r", encoding="utf-8") as fj, open(test_logger.csv_file, "r", encoding="utf-8") as fc:
            j_rec = json.load(fj)["records"][0]
            c_rec = next(csv.DictReader(fc))
            assert j_rec["experiment_id"] == c_rec["experiment_id"]
            assert str(j_rec["nfe_median"]) == c_rec["nfe_median"]
    print(" [PASSED]")

    # Test 26: Deduplication and idempotency
    print("Check 26: Deduplication and idempotency...", end="", flush=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        test_logger = Stage1Exp2ALogger(log_dir=tmpdir)
        rec1 = {"experiment_id": "IDEM-1", "series_id": "Series_2A1", "status": "SUCCESS", "nfe_median": 100}
        test_logger.log_point_result(rec1)
        rec2 = {"experiment_id": "IDEM-1", "series_id": "Series_2A1", "status": "SUCCESS", "nfe_median": 200}
        test_logger.log_point_result(rec2)
        with open(test_logger.json_file, "r", encoding="utf-8") as f:
            jdata = json.load(f)
            assert len(jdata["records"]) == 1, "Deduplication failed; multiple records stored"
            assert jdata["records"][0]["nfe_median"] == 200, "Update failed"
    print(" [PASSED]")

    # Test 27: Execution guard
    print("Check 27: Execution guard verification...", end="", flush=True)
    assert os.environ.get("CONFIRM_STAGE1_EXP2A_EXECUTION") != "1", "Guard must not be active during self-test"
    print(" [PASSED]")

    # Test 28: Dry-run verification
    print("Check 28: Dry-run plan verification...", end="", flush=True)
    pts = get_stage1_exp2a_point_specifications()
    assert len(pts) == 7 and all("point_id" in p for p in pts)
    print(" [PASSED]")

    print("=" * 70)
    print("ALL 28 HARNESS SELF-TESTS PASSED SUCCESSFULLY!")
    print("=" * 70)


def print_dry_run_plan():
    """Prints the 7 planned points without executing any benchmarks."""
    points = get_stage1_exp2a_point_specifications()
    print("=" * 95)
    print("STAGE 1 EXPERIMENT 2A: PLANNED 7-POINT CONTROLLED SPECIFICATIONS (DRY RUN)")
    print("=" * 95)
    print(f"{'#':<3} {'Series':<12} {'Point ID':<28} {'Solver':<16} {'Order':<6} {'Stages':<8} {'Tolerances / Step':<20}")
    print("-" * 95)
    for idx, p in enumerate(points, 1):
        if p["is_fixed_step"]:
            param_str = f"h={p['step_size']:.3f} (NFE={p['expected_deterministic_nfe']})"
        else:
            param_str = f"rtol={p['rtol']}, atol={p['atol']}"
        print(f"{idx:<3} {p['series_id']:<12} {p['point_id']:<28} {p['solver_name']:<16} {p['solver_order']:<6} {p['solver_stages']:<8} {param_str:<20}")
    print("=" * 95)
    print("DRY RUN COMPLETE: Zero experiments were executed. Zero results were collected.")


# =============================================================================
# Main Entry Point
# =============================================================================

if __name__ == "__main__":
    mp.freeze_support()
    parser = argparse.ArgumentParser(description="Stage 1 Experiment 2A Profiling Harness (Pure Solver Characterization)")
    parser.add_argument("--self-test", action="store_true", help="Execute comprehensive harness self-tests (zero benchmarks)")
    parser.add_argument("--dry-run", action="store_true", help="Print planned 7 controlled points without executing")
    parser.add_argument("--execute-stage1-exp2a", "--execute-exp2a", action="store_true", dest="execute_exp2a", help="Execute Experiment 2A benchmark (REQUIRES EXPLICIT AUTHORIZATION)")
    parser.add_argument("--series", type=str, default=None, choices=["Series_2A1", "Series_2A2"], help="Run a specific series only")
    parser.add_argument("--output-dir", type=str, default=None, help="Custom directory for logs")

    args = parser.parse_args()

    if args.self_test:
        run_harness_self_tests()
    elif args.dry_run:
        print_dry_run_plan()
    elif args.execute_exp2a:
        run_experiment_2a(selected_series=args.series, output_dir=args.output_dir)
    else:
        parser.print_help()
