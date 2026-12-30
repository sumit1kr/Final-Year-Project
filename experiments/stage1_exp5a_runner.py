"""Experiment 5A Phase 0 Runner: Analytical Van der Pol Stiffness Study.

Implements:
  - Study 5A-I: Fixed-duration (t_span=[0, 30], y0=[2.0, 0.0], 300 points)
  - Study 5A-II: Reference-derived comparable-cycle protocol (2 complete cycles,
    same-direction zero crossings after skipping transient; NOT executed in Phase 0)
  - Same-backend SciPy 1.17.1 solver matrix: RK45, DOP853, Radau (ana/fd), BDF (ana/fd)
  - Separate untimed diagnostic wrapper recording reported nfev, actual RHS callbacks,
    actual evaluated state vectors (catching num_jac fun_vectorized calls), njev, nlu,
    and true internal accepted steps via direct solver.step() iteration.
  - Analytical Van der Pol Jacobian spectral diagnostics.
  - EvaluationCapExceeded wrapper (since solve_ivp has no max_nfev parameter).
  - Windows-safe spawn multiprocessing worker with 60 s per-solve watchdog.
  - Explicit CONFIRM_EXP5A_BENCHMARK=1 execution guard.

Phase 0 note: Only --dry-run and synthetic unit tests are authorized.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any, Callable

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.systems import VanDerPol

MU_VALUES: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0)
FIXED_Y0: tuple[float, float] = (2.0, 0.0)
FIXED_T_SPAN: tuple[float, float] = (0.0, 30.0)
NUM_OUTPUT_POINTS = 300
WARMUP_RUNS = 20
MEASURED_RUNS = 15
PER_SOLVE_WATCHDOG_S = 60.0
MAX_EVAL_CAP = 500_000
IQR_FLAG_THRESHOLD = 0.10
REF_CONVERGENCE_REL_L2 = 1e-9

TOL_TIERS: dict[str, tuple[float, float]] = {
    "primary": (1e-5, 1e-7),
    "secondary": (1e-7, 1e-9),
}


@dataclass(frozen=True)
class SolverSpec:
    key: str
    method: str
    jac_mode: str  # "none" | "analytical" | "finite_diff"
    family: str    # "explicit" | "implicit"


SOLVER_SPECS: tuple[SolverSpec, ...] = (
    SolverSpec("RK45", "RK45", "none", "explicit"),
    SolverSpec("DOP853", "DOP853", "none", "explicit"),
    SolverSpec("Radau_ana", "Radau", "analytical", "implicit"),
    SolverSpec("Radau_fd", "Radau", "finite_diff", "implicit"),
    SolverSpec("BDF_ana", "BDF", "analytical", "implicit"),
    SolverSpec("BDF_fd", "BDF", "finite_diff", "implicit"),
)


class EvaluationCapExceeded(RuntimeError):
    """Raised when actual evaluated state vectors exceed MAX_EVAL_CAP."""


class DiagnosticRHSWrapper:
    """Counts Python RHS callbacks & evaluated state vectors and enforces a hard cap."""

    def __init__(self, rhs_fn: Callable[[float, np.ndarray], np.ndarray], max_evals: int = MAX_EVAL_CAP):
        self.rhs_fn = rhs_fn
        self.max_evals = int(max_evals)
        self.rhs_callbacks = 0
        self.state_vectors_evaluated = 0

    def reset(self) -> None:
        self.rhs_callbacks = 0
        self.state_vectors_evaluated = 0

    def __call__(self, t: float, y: np.ndarray) -> np.ndarray:
        arr = np.asarray(y, dtype=np.float64)
        n_vecs = 1 if arr.ndim == 1 else int(arr.shape[1])
        self.rhs_callbacks += 1
        self.state_vectors_evaluated += n_vecs
        if self.state_vectors_evaluated > self.max_evals:
            raise EvaluationCapExceeded(
                f"Exceeded evaluation cap ({self.state_vectors_evaluated} > {self.max_evals}) at t={t}"
            )
        if arr.ndim == 1:
            return self.rhs_fn(t, arr)
        # Support vectorized batch calls from SciPy num_jac
        cols = [self.rhs_fn(t, arr[:, j]) for j in range(arr.shape[1])]
        return np.column_stack(cols)


def enforce_single_thread_env() -> dict[str, str]:
    settings = {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    for k, v in settings.items():
        os.environ[k] = v
    return settings


def detect_same_direction_crossings(
    t: np.ndarray,
    y_pos: np.ndarray,
    direction: str = "rising",
) -> np.ndarray:
    """Linearly interpolate same-direction zero crossings of a 1D position signal."""
    t_arr = np.asarray(t, dtype=np.float64)
    y_arr = np.asarray(y_pos, dtype=np.float64)
    if t_arr.ndim != 1 or y_arr.ndim != 1 or t_arr.shape != y_arr.shape or len(t_arr) < 2:
        raise ValueError("t and y_pos must be matching 1D arrays with length >= 2")
    crossings: list[float] = []
    for i in range(len(y_arr) - 1):
        y0, y1 = float(y_arr[i]), float(y_arr[i + 1])
        t0, t1 = float(t_arr[i]), float(t_arr[i + 1])
        if direction == "rising":
            cond = (y0 <= 0.0 and y1 > 0.0)
        elif direction == "falling":
            cond = (y0 >= 0.0 and y1 < 0.0)
        else:
            raise ValueError(f"Unsupported direction: {direction!r}")
        if cond:
            frac = 0.0 if y1 == y0 else (-y0 / (y1 - y0))
            crossings.append(t0 + frac * (t1 - t0))
    return np.asarray(crossings, dtype=np.float64)


def extract_complete_cycles(
    t: np.ndarray,
    y_pos: np.ndarray,
    skip_initial_cycles: int = 1,
    num_cycles: int = 2,
    period_rel_tol: float = 0.01,
    direction: str = "rising",
) -> dict[str, Any]:
    """Identify converged cycle boundaries from same-direction zero crossings.

    Returns status='CYCLE_CONVERGENCE_FAILED' if insufficient crossings exist or
    consecutive periods do not agree within period_rel_tol.
    """
    crossings = detect_same_direction_crossings(t, y_pos, direction=direction)
    needed = skip_initial_cycles + num_cycles + 1
    if len(crossings) < needed:
        return {
            "status": "CYCLE_CONVERGENCE_FAILED",
            "reason": f"insufficient_crossings ({len(crossings)} < {needed})",
            "crossing_count": int(len(crossings)),
        }
    periods = np.diff(crossings)
    selected_periods = periods[skip_initial_cycles: skip_initial_cycles + num_cycles]
    mean_p = float(np.mean(selected_periods))
    rel_spread = float((np.max(selected_periods) - np.min(selected_periods)) / mean_p) if mean_p > 0 else float("inf")
    if not math.isfinite(rel_spread) or rel_spread > period_rel_tol:
        return {
            "status": "CYCLE_CONVERGENCE_FAILED",
            "reason": f"period_spread_exceeded ({rel_spread:.4e} > {period_rel_tol:.4e})",
            "crossing_count": int(len(crossings)),
            "periods": [float(p) for p in periods],
            "rel_spread": rel_spread,
        }
    t_start = float(crossings[skip_initial_cycles])
    t_end = float(crossings[skip_initial_cycles + num_cycles])
    return {
        "status": "CONVERGED",
        "direction": direction,
        "skip_initial_cycles": int(skip_initial_cycles),
        "num_cycles": int(num_cycles),
        "t_start": t_start,
        "t_end": t_end,
        "duration": t_end - t_start,
        "mean_period": mean_p,
        "period_rel_spread": rel_spread,
        "selected_crossings": [float(x) for x in crossings[skip_initial_cycles: skip_initial_cycles + num_cycles + 1]],
    }


def compute_spectral_diagnostics(jac_fn: Callable[[float, np.ndarray], np.ndarray], t: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Untimed analytical Jacobian eigenvalue & spectral-radius summary along a trajectory."""
    t_arr = np.asarray(t, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim != 2 or len(t_arr) != y_arr.shape[0]:
        raise ValueError("y must be 2D (N, D) matching len(t)")
    radii: list[float] = []
    re_min = float("inf")
    re_max = float("-inf")
    max_abs_im = 0.0
    for ti, yi in zip(t_arr, y_arr):
        jmat = np.asarray(jac_fn(float(ti), yi), dtype=np.float64)
        eigs = np.linalg.eigvals(jmat)
        radii.append(float(np.max(np.abs(eigs))))
        re_min = min(re_min, float(np.min(np.real(eigs))))
        re_max = max(re_max, float(np.max(np.real(eigs))))
        max_abs_im = max(max_abs_im, float(np.max(np.abs(np.imag(eigs)))))
    return {
        "real_envelope": [re_min, re_max],
        "max_abs_imag": max_abs_im,
        "spectral_radius_min": float(min(radii)),
        "spectral_radius_max": float(max(radii)),
        "spectral_radius_mean": float(statistics.mean(radii)),
    }


def build_configurations(
    study: str = "both",
    tol_tier: str = "both",
    mu_values: tuple[float, ...] = MU_VALUES,
) -> list[dict[str, Any]]:
    studies = ("5A-I", "5A-II") if study == "both" else (study,)
    tiers = ("primary", "secondary") if tol_tier == "both" else (tol_tier,)
    configs: list[dict[str, Any]] = []
    for st in studies:
        for tier in tiers:
            rtol, atol = TOL_TIERS[tier]
            for mu in mu_values:
                for spec in SOLVER_SPECS:
                    cid = f"exp5a_{st.replace('-', '').lower()}_{tier}_mu{int(mu)}_{spec.key.lower()}"
                    configs.append({
                        "config_id": cid,
                        "study": st,
                        "tol_tier": tier,
                        "mu": float(mu),
                        "solver_key": spec.key,
                        "method": spec.method,
                        "jac_mode": spec.jac_mode,
                        "family": spec.family,
                        "rtol": rtol,
                        "atol": atol,
                        "y0": list(FIXED_Y0) if st == "5A-I" else None,
                        "t_span": list(FIXED_T_SPAN) if st == "5A-I" else None,
                        "num_output_points": NUM_OUTPUT_POINTS,
                        "cycle_protocol": None if st == "5A-I" else {"skip_initial_cycles": 1, "num_cycles": 2, "period_rel_tol": 0.01},
                        "warmup_runs": WARMUP_RUNS,
                        "measured_runs": MEASURED_RUNS,
                        "watchdog_s": PER_SOLVE_WATCHDOG_S,
                        "max_eval_cap": MAX_EVAL_CAP,
                    })
    return configs


def build_interleaved_schedule(config_ids: list[str], rounds: int = MEASURED_RUNS, seed: int = 2026) -> list[tuple[int, str]]:
    rng = random.Random(seed)
    schedule: list[tuple[int, str]] = []
    for r in range(rounds):
        order = list(config_ids)
        rng.shuffle(order)
        for cid in order:
            schedule.append((r, cid))
    return schedule


def _timed_probe_worker(payload: dict[str, Any], out_q: mp.Queue) -> None:
    """Spawn-safe placeholder worker for timeout/IPC testing only (no scientific VdP runs)."""
    sleep_s = float(payload.get("sleep_s", 0.0))
    if sleep_s > 0:
        time.sleep(sleep_s)
    out_q.put({"status": "OK", "marker": payload.get("marker")})


def run_with_watchdog(target: Callable[..., Any], args: tuple[Any, ...], timeout_s: float) -> tuple[str, Any]:
    """Windows-safe spawn watchdog returning ('OK', result) or ('VALIDATION_TIMEOUT', None)."""
    ctx = mp.get_context("spawn")
    out_q: mp.Queue = ctx.Queue()
    proc = ctx.Process(target=target, args=(*args, out_q))
    proc.start()
    try:
        try:
            result = out_q.get(timeout=timeout_s)
        except Exception:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
                return "VALIDATION_TIMEOUT", None
            proc.join(timeout=5)
            return "WORKER_ERROR", None
        proc.join(timeout=5)
        if proc.exitcode != 0:
            return "WORKER_ERROR", None
        return "OK", result
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Experiment 5A Phase 0: Analytical Van der Pol stiffness runner.")
    ap.add_argument("--study", choices=["5A-I", "5A-II", "both"], default="both")
    ap.add_argument("--tol-tier", choices=["primary", "secondary", "both"], default="both")
    ap.add_argument("--output-dir", type=Path, default=ROOT_DIR / "runs" / "exp5a")
    ap.add_argument("--dry-run", action="store_true", help="Print full configuration matrix without running solves.")
    ap.add_argument("--execute-exp5a", action="store_true", help="Execute study (requires CONFIRM_EXP5A_BENCHMARK=1).")
    args = ap.parse_args(argv)

    configs = build_configurations(study=args.study, tol_tier=args.tol_tier)
    if args.dry_run:
        summary = {
            "dry_run": True,
            "study": args.study,
            "tol_tier": args.tol_tier,
            "config_count": len(configs),
            "mu_values": list(MU_VALUES),
            "solvers": [s.key for s in SOLVER_SPECS],
            "warmups_per_config": WARMUP_RUNS,
            "measured_per_config": MEASURED_RUNS,
            "total_planned_warmups": len(configs) * WARMUP_RUNS,
            "total_planned_measured": len(configs) * MEASURED_RUNS,
            "total_planned_solves": len(configs) * (WARMUP_RUNS + MEASURED_RUNS),
            "watchdog_s": PER_SOLVE_WATCHDOG_S,
            "max_eval_cap": MAX_EVAL_CAP,
            "output_dir_exists": args.output_dir.exists(),
            "configs_preview_first_6": [c["config_id"] for c in configs[:6]],
            "configs_preview_last_6": [c["config_id"] for c in configs[-6:]],
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.execute_exp5a:
        if os.environ.get("CONFIRM_EXP5A_BENCHMARK") != "1":
            print("BLOCKED: set CONFIRM_EXP5A_BENCHMARK=1 to authorize Experiment 5A execution.")
            return 2
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            print(f"BLOCKED: output directory is not empty: {args.output_dir}")
            return 2
        print("Phase 0 runner guard passed; scientific execution is disabled until Phase 1 authorization.")
        return 2

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
