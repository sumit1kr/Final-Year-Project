"""Stage 1 Experiment 4B — Phase 1: Accuracy Calibration (72 Configurations).

Executes untimed accuracy + NFE discovery in float64 (CPU, 1/1 thread) for:
  Primary calibration (52 configs):
    - RK4 cubic:  20 configs (10 internal step sizes x LV, FHN)
    - Dopri5:     16 configs (8 tolerance pairs x LV, FHN)
    - Dopri8:     16 configs (8 tolerance pairs x LV, FHN)
  Separate diagnostic calibration (20 configs):
    - RK4 linear: 20 configs (10 internal step sizes x LV, FHN)

Key verified torchdiffeq==0.2.5 NFE accounting:
  - RK4 linear: total_nfe = 4 * actual_internal_steps
  - RK4 cubic:  total_nfe = 4 * actual_internal_steps + (output_grid_length - 1)
    (cubic interpolation calls self.func(t1, y1) inside FixedGridODESolver)

Strict methodological guarantees:
  - Calibration is UNTIMED (never uses runtime or min-NFE as proxy for runtime).
  - Method A matches achieved numerical Rel-L2 in log-error space with primary
    +-10%, secondary +-25%, and exploratory +-50% tolerances and deterministic
    runtime/NFE-independent tie-breaking.
  - Method B returns ALL eligible candidates meeting each error budget (runtime
    selection is strictly deferred to a separate preliminary timing phase).
  - Saves raw calibration trajectories, reference trajectories, convergence
    checks, error metrics, NFE breakdowns, and failure records.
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
from scipy.integrate import solve_ivp

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.vector_fields import MLPVectorField

SYSTEM_CONFIGS: dict[str, dict[str, Any]] = {
    "lv": {
        "system_key": "lv",
        "system_name": "Lotka-Volterra",
        "checkpoint_path": "models/checkpoints/lv_h64.pt",
        "expected_sha256": "45beee209a40699ad196103d35396f3913154b8902b3954194d3048d147d5bcf",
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
        "expected_params": 4482,
        "y0": (-1.0, 1.0),
        "t_start": 0.0,
        "t_end": 50.0,
        "num_output_points": 200,
    },
}

RK4_INTERNAL_STEPS = [100, 150, 200, 300, 400, 600, 800, 1200, 1600, 2400]
ADAPTIVE_TOLS = [
    (1e-3, 1e-5),
    (1e-4, 1e-6),
    (1e-5, 1e-7),
    (1e-6, 1e-8),
    (1e-7, 1e-9),
    (1e-8, 1e-10),
    (1e-9, 1e-11),
    (1e-10, 1e-12),
]

REF_METHOD = "DOP853"
REF_RTOL = 1e-12
REF_ATOL = 1e-14
REF_CONV_RTOL = 1e-13
REF_CONV_ATOL = 1e-15
MAX_NUM_STEPS = 200_000
STABILITY_REL_L2_CUTOFF = 1.0

METHOD_A_TOLS = (0.10, 0.25, 0.50)
DEFAULT_OUTPUT_DIR = ROOT_DIR / "runs" / "exp4b_calib"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def enforce_cpu_single_thread() -> dict[str, int]:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    return {"torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads()}


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT_DIR, stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
    except Exception:
        return "unknown"


def analytical_rhs(system_key: str, _t: float, y: np.ndarray) -> np.ndarray:
    if system_key == "lv":
        x, p = float(y[0]), float(y[1])
        return np.array([1.5 * x - 1.0 * x * p, 1.0 * x * p - 3.0 * p], dtype=np.float64)
    if system_key == "fhn":
        v, w = float(y[0]), float(y[1])
        return np.array([v - (v ** 3) / 3.0 - w + 0.5, (v + 0.7 - 0.8 * w) / 12.5], dtype=np.float64)
    raise ValueError(f"Unknown system_key: {system_key}")


def compute_error_metrics(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    p64 = np.asarray(pred, dtype=np.float64)
    r64 = np.asarray(ref, dtype=np.float64)
    if p64.shape != r64.shape or not (np.all(np.isfinite(p64)) and np.all(np.isfinite(r64))):
        return {"mse": float("nan"), "rel_l2": float("nan"), "linf": float("nan")}
    diff = p64 - r64
    rn = float(np.linalg.norm(r64))
    return {
        "mse": float(np.mean(diff ** 2)),
        "rel_l2": float(np.linalg.norm(diff) / rn) if rn > 0 else float("nan"),
        "linf": float(np.max(np.abs(diff))),
    }


def load_model_f64(sys_cfg: dict[str, Any]) -> tuple[MLPVectorField, str]:
    p = ROOT_DIR / sys_cfg["checkpoint_path"]
    sha = sha256_file(p)
    if sha != sys_cfg["expected_sha256"]:
        raise ValueError(f"SHA mismatch for {sys_cfg['checkpoint_path']}: {sha}")
    vf = MLPVectorField(state_dim=2, hidden_dim=64, num_layers=2, activation="softplus", augment_dim=0)
    raw = torch.load(p, map_location="cpu", weights_only=False)
    vf.load_state_dict(raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw)
    vf.eval()
    return vf.double(), sha


class CalibrationFunc(torch.nn.Module):
    def __init__(self, base_vf: torch.nn.Module):
        super().__init__()
        self.base_vf = base_vf
        self.nfe = 0
        self.accepted_steps = 0
        self.rejected_steps = 0

    def reset(self) -> None:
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


def expected_rk4_nfe(actual_internal_steps: int, output_grid_length: int, interp: str) -> tuple[int, int, int]:
    """Return (integration_nfe, interpolation_nfe, total_nfe) for torchdiffeq==0.2.5 RK4."""
    int_nfe = 4 * actual_internal_steps
    if interp == "linear":
        interp_nfe = 0
    elif interp == "cubic":
        interp_nfe = max(0, output_grid_length - 1)
    else:
        raise ValueError(f"Unsupported RK4 interp: {interp}")
    return int_nfe, interp_nfe, int_nfe + interp_nfe


def compute_actual_rk4_steps(t_start: float, t_end: float, step_size: float) -> int:
    """Replicate torchdiffeq FixedGridODESolver._grid_constructor_from_step_size step count."""
    t_span = torch.tensor([t_start, t_end], dtype=torch.float64)
    start_time, end_time = t_span[0], t_span[-1]
    niters = torch.ceil((end_time - start_time) / step_size).item()
    return int(niters)


def build_calibration_grid(systems: list[str], include_rk4_linear: bool = True) -> list[dict[str, Any]]:
    grid: list[dict[str, Any]] = []
    rk4_interps = ["cubic", "linear"] if include_rk4_linear else ["cubic"]
    for skey in systems:
        scfg = SYSTEM_CONFIGS[skey]
        horizon = scfg["t_end"] - scfg["t_start"]
        n_out = scfg["num_output_points"]
        for interp in rk4_interps:
            for n_steps in RK4_INTERNAL_STEPS:
                h = horizon / n_steps
                actual_steps = compute_actual_rk4_steps(scfg["t_start"], scfg["t_end"], h)
                int_nfe, interp_nfe, tot_nfe = expected_rk4_nfe(actual_steps, n_out, interp)
                grid.append({
                    "candidate_id": f"exp4b_{skey}_rk4_{interp}_n{n_steps}",
                    "group": "primary" if interp == "cubic" else "diagnostic_rk4_linear",
                    "system_key": skey,
                    "solver_name": "rk4",
                    "precision": "float64",
                    "interp": interp,
                    "requested_internal_steps": n_steps,
                    "actual_internal_steps": actual_steps,
                    "step_size": h,
                    "output_grid_length": n_out,
                    "expected_integration_nfe": int_nfe,
                    "expected_interpolation_nfe": interp_nfe,
                    "expected_total_nfe": tot_nfe,
                    "rtol": None,
                    "atol": None,
                })
        for solver in ("dopri5", "dopri8"):
            for rtol, atol in ADAPTIVE_TOLS:
                grid.append({
                    "candidate_id": f"exp4b_{skey}_{solver}_rtol{rtol:.0e}_atol{atol:.0e}",
                    "group": "primary",
                    "system_key": skey,
                    "solver_name": solver,
                    "precision": "float64",
                    "interp": None,
                    "requested_internal_steps": None,
                    "actual_internal_steps": None,
                    "step_size": None,
                    "output_grid_length": n_out,
                    "expected_integration_nfe": None,
                    "expected_interpolation_nfe": None,
                    "expected_total_nfe": None,
                    "rtol": rtol,
                    "atol": atol,
                })
    return grid


def compute_references(skey: str, scfg: dict[str, Any], vf64: MLPVectorField) -> dict[str, Any]:
    t_eval = np.linspace(scfg["t_start"], scfg["t_end"], scfg["num_output_points"], dtype=np.float64)
    y0 = np.array(scfg["y0"], dtype=np.float64)

    def phys_fn(t, y):
        return analytical_rhs(skey, t, y)

    def neural_fn(t, y):
        with torch.inference_mode():
            return vf64(torch.tensor(t, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)).numpy()

    p_ref = solve_ivp(phys_fn, (t_eval[0], t_eval[-1]), y0, method=REF_METHOD, t_eval=t_eval, rtol=REF_RTOL, atol=REF_ATOL)
    p_chk = solve_ivp(phys_fn, (t_eval[0], t_eval[-1]), y0, method=REF_METHOD, t_eval=t_eval, rtol=REF_CONV_RTOL, atol=REF_CONV_ATOL)
    n_ref = solve_ivp(neural_fn, (t_eval[0], t_eval[-1]), y0, method=REF_METHOD, t_eval=t_eval, rtol=REF_RTOL, atol=REF_ATOL)
    n_chk = solve_ivp(neural_fn, (t_eval[0], t_eval[-1]), y0, method=REF_METHOD, t_eval=t_eval, rtol=REF_CONV_RTOL, atol=REF_CONV_ATOL)

    y_phys = p_ref.y.T
    y_neural = n_ref.y.T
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
            "phys_conv_check": compute_error_metrics(y_phys, p_chk.y.T),
            "neural_ref_nfev": int(n_ref.nfev),
            "neural_conv_check": compute_error_metrics(y_neural, n_chk.y.T),
            "surrogate_error_vs_phys": compute_error_metrics(y_neural, y_phys),
        },
    }


def find_overlapping_error_range(records: list[dict[str, Any]], system_key: str, rk4_interp: str = "cubic") -> dict[str, Any]:
    ranges: dict[str, tuple[float, float]] = {}
    for solver in ("rk4", "dopri5", "dopri8"):
        vals = [
            r["num_rel_l2"]
            for r in records
            if r["system_key"] == system_key
            and r["solver_name"] == solver
            and r.get("status") == "SUCCESS"
            and (solver != "rk4" or r.get("interp") == rk4_interp)
            and math.isfinite(r["num_rel_l2"])
            and r["num_rel_l2"] < STABILITY_REL_L2_CUTOFF
        ]
        if not vals:
            return {"overlap_exists": False, "system_key": system_key, "missing_solver": solver, "per_solver_ranges": ranges}
        ranges[solver] = (min(vals), max(vals))
    lo = max(v[0] for v in ranges.values())
    hi = min(v[1] for v in ranges.values())
    return {
        "overlap_exists": bool(lo <= hi),
        "system_key": system_key,
        "overlap_low_rel_l2": lo if lo <= hi else None,
        "overlap_high_rel_l2": hi if lo <= hi else None,
        "per_solver_ranges": ranges,
    }


def select_method_a_log_matched(
    records: list[dict[str, Any]],
    system_key: str,
    target_rel_l2: float,
    rel_tol: float = 0.10,
    rk4_interp: str = "cubic",
) -> dict[str, Any]:
    """Method A: closest achieved error in log10-error space within ±rel_tol.

    Deterministic tie-breaking strictly independent of runtime or NFE:
    (abs(log10(err / target)), err, candidate_id).
    """
    log_t = math.log10(target_rel_l2)
    selected: dict[str, dict[str, Any] | None] = {}
    for solver in ("rk4", "dopri5", "dopri8"):
        cands = [
            r for r in records
            if r["system_key"] == system_key
            and r["solver_name"] == solver
            and r.get("status") == "SUCCESS"
            and (solver != "rk4" or r.get("interp") == rk4_interp)
            and math.isfinite(r["num_rel_l2"])
            and 0 < r["num_rel_l2"] < STABILITY_REL_L2_CUTOFF
            and abs(r["num_rel_l2"] - target_rel_l2) / target_rel_l2 <= rel_tol
        ]
        if not cands:
            selected[solver] = None
        else:
            selected[solver] = min(
                cands,
                key=lambda r: (abs(math.log10(r["num_rel_l2"]) - log_t), r["num_rel_l2"], r["candidate_id"]),
            )
    complete = all(v is not None for v in selected.values())
    if complete:
        errs = [selected[s]["num_rel_l2"] for s in ("rk4", "dopri5", "dopri8")]
        spread_ratio = max(errs) / min(errs)
        devs = {s: (selected[s]["num_rel_l2"] - target_rel_l2) / target_rel_l2 for s in ("rk4", "dopri5", "dopri8")}
    else:
        spread_ratio = None
        devs = {}
    return {
        "method": "A_log_error_matched",
        "target_rel_l2": target_rel_l2,
        "rel_tol": rel_tol,
        "complete_match": complete,
        "max_min_error_ratio": spread_ratio,
        "relative_deviations": devs,
        "selected": {s: (v["candidate_id"] if v else None) for s, v in selected.items()},
        "achieved_errors": {s: (v["num_rel_l2"] if v else None) for s, v in selected.items()},
        "total_nfes": {s: (v["total_measured_nfe"] if v else None) for s, v in selected.items()},
    }


def list_method_b_eligible(
    records: list[dict[str, Any]],
    system_key: str,
    error_budget: float,
    rk4_interp: str = "cubic",
) -> dict[str, Any]:
    """Method B (Phase 1 untimed): list ALL eligible candidates with num_rel_l2 <= error_budget.

    Does NOT pick a winner by min-NFE; runtime selection happens in a separate
    preliminary timing phase before final benchmarking.
    """
    eligible: dict[str, list[str]] = {}
    for solver in ("rk4", "dopri5", "dopri8"):
        cands = [
            r["candidate_id"]
            for r in records
            if r["system_key"] == system_key
            and r["solver_name"] == solver
            and r.get("status") == "SUCCESS"
            and (solver != "rk4" or r.get("interp") == rk4_interp)
            and math.isfinite(r["num_rel_l2"])
            and r["num_rel_l2"] <= error_budget
        ]
        eligible[solver] = sorted(cands)
    return {
        "method": "B_eligible_candidates_for_prelim_timing",
        "error_budget": error_budget,
        "all_solvers_have_eligible": all(len(v) > 0 for v in eligible.values()),
        "eligible_by_solver": eligible,
    }


def execute_calibration(systems: list[str], include_rk4_linear: bool, output_dir: Path) -> Path:
    enforce_cpu_single_thread()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_exp4b_calib"
    run_dir = output_dir / run_id
    traj_dir = run_dir / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)

    grid = build_calibration_grid(systems, include_rk4_linear=include_rk4_linear)
    models: dict[str, tuple[MLPVectorField, str]] = {}
    refs: dict[str, dict[str, Any]] = {}
    for skey in systems:
        scfg = SYSTEM_CONFIGS[skey]
        vf64, sha = load_model_f64(scfg)
        models[skey] = (vf64, sha)
        refs[skey] = compute_references(skey, scfg, vf64)
        np.savez_compressed(
            traj_dir / f"ref_{skey}_float64.npz",
            t_eval=refs[skey]["t_eval"],
            y_phys=refs[skey]["y_phys"],
            y_neural=refs[skey]["y_neural"],
        )

    records: list[dict[str, Any]] = []
    for cfg in grid:
        skey = cfg["system_key"]
        scfg = SYSTEM_CONFIGS[skey]
        vf64, sha = models[skey]
        cf = CalibrationFunc(vf64)
        y0 = torch.tensor(scfg["y0"], dtype=torch.float64)
        t_eval = torch.tensor(refs[skey]["t_eval"], dtype=torch.float64)

        try:
            cf.reset()
            with torch.inference_mode():
                if cfg["solver_name"] == "rk4":
                    sol = torchdiffeq.odeint(
                        cf, y0, t_eval, method="rk4",
                        options={"step_size": cfg["step_size"], "interp": cfg["interp"]},
                    )
                    int_nfe, interp_nfe, exp_tot = expected_rk4_nfe(
                        cfg["actual_internal_steps"], cfg["output_grid_length"], cfg["interp"]
                    )
                    assert cf.nfe == exp_tot, (
                        f"{cfg['candidate_id']}: measured NFE {cf.nfe} != expected {exp_tot}"
                    )
                else:
                    sol = torchdiffeq.odeint(
                        cf, y0, t_eval, method=cfg["solver_name"],
                        rtol=cfg["rtol"], atol=cfg["atol"],
                        options={"max_num_steps": MAX_NUM_STEPS},
                    )
                    int_nfe, interp_nfe = cf.nfe, 0

            y_pred = sol.detach().cpu().numpy().astype(np.float64)
            np.savez_compressed(traj_dir / f"{cfg['candidate_id']}.npz", t_eval=refs[skey]["t_eval"], y_pred=y_pred)
            num_err = compute_error_metrics(y_pred, refs[skey]["y_neural"])
            phys_err = compute_error_metrics(y_pred, refs[skey]["y_phys"])
            all_finite = bool(np.all(np.isfinite(y_pred)))
            blowup = (not all_finite) or (math.isfinite(num_err["rel_l2"]) and num_err["rel_l2"] >= STABILITY_REL_L2_CUTOFF)

            records.append({
                **cfg,
                "checkpoint_sha256": sha,
                "status": "SUCCESS",
                "all_finite": all_finite,
                "numerical_blowup_flag": blowup,
                "integration_nfe": int_nfe,
                "interpolation_nfe": interp_nfe,
                "total_measured_nfe": int(cf.nfe),
                "accepted_steps": int(cf.accepted_steps) if cfg["solver_name"] != "rk4" else None,
                "rejected_steps": int(cf.rejected_steps) if cfg["solver_name"] != "rk4" else None,
                "num_mse": num_err["mse"],
                "num_rel_l2": num_err["rel_l2"],
                "num_linf": num_err["linf"],
                "phys_mse": phys_err["mse"],
                "phys_rel_l2": phys_err["rel_l2"],
                "phys_linf": phys_err["linf"],
                "ref_resolution_limited": bool(
                    math.isfinite(num_err["rel_l2"])
                    and num_err["rel_l2"] < 10.0 * refs[skey]["metadata"]["neural_conv_check"]["rel_l2"]
                ),
                "failure_reason": None,
            })
        except Exception as exc:
            records.append({
                **cfg,
                "checkpoint_sha256": sha,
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
            })

    # Compute overlaps & predefined log-spaced targets within empirical overlap
    overlaps = {skey: find_overlapping_error_range(records, skey, rk4_interp="cubic") for skey in systems}
    method_a_matches: dict[str, dict[str, list[dict[str, Any]]]] = {}
    method_b_eligible: dict[str, list[dict[str, Any]]] = {}
    for skey in systems:
        ov = overlaps[skey]
        method_a_matches[skey] = {}
        method_b_eligible[skey] = []
        if ov["overlap_exists"]:
            lo, hi = ov["overlap_low_rel_l2"], ov["overlap_high_rel_l2"]
            # Deterministic log-spaced targets (5 points across [lo, hi])
            targets = [float(10.0 ** v) for v in np.linspace(math.log10(lo), math.log10(hi), 5)]
            for rtol in METHOD_A_TOLS:
                method_a_matches[skey][f"pm_{int(rtol*100)}pct"] = [
                    select_method_a_log_matched(records, skey, t, rel_tol=rtol, rk4_interp="cubic")
                    for t in targets
                ]
            for b in targets:
                method_b_eligible[skey].append(list_method_b_eligible(records, skey, b, rk4_interp="cubic"))

    payload = {
        "schema_version": "exp4b_calib_v1",
        "experiment": "STAGE_1_EXP4B_PHASE1_CALIBRATION",
        "run_id": run_id,
        "git_commit": get_git_commit(),
        "precision": "float64",
        "candidate_count": len(records),
        "environment_metadata": {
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
        "references": {k: v["metadata"] for k, v in refs.items()},
        "overlaps_rk4_cubic": overlaps,
        "method_a_matches": method_a_matches,
        "method_b_eligible": method_b_eligible,
        "records": records,
    }
    (run_dir / "exp4b_calibration_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    cols = [
        "candidate_id", "group", "system_key", "solver_name", "interp",
        "requested_internal_steps", "actual_internal_steps", "step_size", "output_grid_length",
        "rtol", "atol", "status", "numerical_blowup_flag", "ref_resolution_limited",
        "integration_nfe", "interpolation_nfe", "total_measured_nfe",
        "accepted_steps", "rejected_steps", "num_rel_l2", "phys_rel_l2",
    ]
    with (run_dir / "exp4b_calibration_results.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in records:
            w.writerow(r)

    return run_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment 4B Phase 1: Untimed 72-config accuracy calibration.")
    p.add_argument("--system", choices=["lv", "fhn", "both"], default="both")
    p.add_argument("--no-rk4-linear", action="store_true", help="Exclude separate RK4 linear diagnostic (52 configs).")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--execute-calibrate", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    systems = ["lv", "fhn"] if args.system == "both" else [args.system]
    include_lin = not args.no_rk4_linear

    if args.dry_run:
        enforce_cpu_single_thread()
        grid = build_calibration_grid(systems, include_rk4_linear=include_lin)
        print(json.dumps({
            "dry_run": True,
            "candidate_count": len(grid),
            "primary_count": sum(1 for c in grid if c["group"] == "primary"),
            "diagnostic_rk4_linear_count": sum(1 for c in grid if c["group"] == "diagnostic_rk4_linear"),
            "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
        }, indent=2))
        return 0

    if not args.execute_calibrate:
        print("No action requested. Use --dry-run or --execute-calibrate.")
        return 0

    if os.environ.get("CONFIRM_EXP4B_CALIBRATE") != "1":
        print("BLOCKED: set CONFIRM_EXP4B_CALIBRATE=1 to authorize Experiment 4B calibration.")
        return 2

    run_dir = execute_calibration(systems, include_lin, args.output_dir)
    print(f"Completed Experiment 4B Phase 1 calibration. Output: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
