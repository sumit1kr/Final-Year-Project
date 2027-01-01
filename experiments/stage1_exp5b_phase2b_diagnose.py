"""Experiment 5B Phase 2B: Frozen-Checkpoint Failure Investigation & Diagnostics.

STRICTLY READ-ONLY on all datasets, checkpoints, and Phase 2 evidence.
Zero retraining, zero optimizer updates, zero timed scientific benchmarks.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import queue as queue_mod
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
from scipy.integrate import solve_ivp
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.systems import VanDerPol
from experiments.stage1_exp5b_phase2_train import (
    build_model,
    build_transition_grid,
    derivative_metrics,
    phys_jacobian_ad,
    phys_rhs_np,
    safe_json_val,
    set_single_thread,
    sha256_file,
    trapz_rel_l2,
    upward_zero_crossings,
    write_strict_json,
)

DEFAULT_P1_DIR = ROOT / "runs" / "exp5b_phase1_data" / "pilot_v3"
DEFAULT_P2_DIR = ROOT / "runs" / "exp5b_phase2_train" / "20261231T063736Z_pilot_4model"


def _solve_worker(
    mu: int,
    ckpt_str: str,
    ds_str: str,
    dur: float,
    method: str,
    jac_mode: str,
    rtol: float,
    atol: float,
    max_rhs_evals: int,
    out_traj_path: str | None,
    q: Any,
) -> None:
    try:
        set_single_thread()
        z = np.load(ds_str, allow_pickle=True)
        xm, xs, ym, ys = z["x_mean"], z["x_std"], z["y_mean"], z["y_std"]
        model = build_model(seed=42, dtype=torch.float64)
        model.load_state_dict(torch.load(ckpt_str, map_location="cpu", weights_only=True))
        model.to(dtype=torch.float64).eval()

        # Instrumentation state
        actual_rhs = [0]
        last_t = [0.0]
        last_y = [np.array([2.0, 0.0], dtype=np.float64)]
        max_y_abs = [2.0]
        max_dy_abs = [0.0]
        cap_hit = [False]
        t_hist: list[float] = []
        y_hist: list[np.ndarray] = []

        def wrapped_rhs(t: float, y: np.ndarray) -> np.ndarray:
            actual_rhs[0] += 1
            if actual_rhs[0] > max_rhs_evals:
                cap_hit[0] = True
                raise RuntimeError(f"MAX_RHS_EVALS_EXCEEDED_{max_rhs_evals}")
            dy = phys_rhs_np(model, y, xm, xs, ym, ys)
            y_arr = np.asarray(y, dtype=np.float64)
            if np.all(np.isfinite(y_arr)) and np.all(np.isfinite(dy)):
                last_t[0] = float(t)
                last_y[0] = y_arr.copy()
                max_y_abs[0] = max(max_y_abs[0], float(np.max(np.abs(y_arr))))
                max_dy_abs[0] = max(max_dy_abs[0], float(np.max(np.abs(dy))))
                if len(t_hist) == 0 or (float(t) - t_hist[-1]) >= dur / 2000.0:
                    if len(t_hist) < 2500:
                        t_hist.append(float(t))
                        y_hist.append(y_arr.copy())
            return dy

        jac_arg = None
        if jac_mode == "ad":
            def jac_ad(t: float, y: np.ndarray) -> np.ndarray:
                return phys_jacobian_ad(model, y, xm, xs, ym, ys)
            jac_arg = jac_ad

        y0 = np.array([2.0, 0.0], dtype=np.float64)
        kwargs: dict[str, Any] = {"method": method, "rtol": rtol, "atol": atol, "dense_output": True}
        if method in ("Radau", "BDF") and jac_arg is not None:
            kwargs["jac"] = jac_arg

        status = "CONVERGED"
        msg = ""
        sol = None
        try:
            sol = solve_ivp(wrapped_rhs, (0.0, dur), y0, **kwargs)
            if not sol.success:
                status = "SOLVER_FAILED"
                msg = str(sol.message)
        except Exception as e:
            status = "MAX_EVAL_CAP" if cap_hit[0] else "EXCEPTION"
            msg = f"{type(e).__name__}: {e}"

        # Local Jacobian spectrum at last valid state
        j_last = phys_jacobian_ad(model, last_y[0], xm, xs, ym, ys)
        ev_last = np.linalg.eigvals(j_last) if np.all(np.isfinite(j_last)) else np.array([np.nan, np.nan])
        rec: dict[str, Any] = {
            "mu": mu,
            "method": method,
            "jac_mode": jac_mode,
            "rtol": rtol,
            "atol": atol,
            "max_rhs_evals": max_rhs_evals,
            "status": status,
            "message": msg,
            "t_req": float(dur),
            "t_achieved": float(sol.t[-1]) if (sol is not None and len(sol.t) > 0) else float(last_t[0]),
            "horizon_frac": float((sol.t[-1] if (sol is not None and len(sol.t) > 0) else last_t[0]) / dur),
            "reported_nfev": int(sol.nfev) if sol is not None else None,
            "actual_rhs_evals": int(actual_rhs[0]),
            "njev": int(sol.njev) if (sol is not None and hasattr(sol, "njev")) else None,
            "nlu": int(sol.nlu) if (sol is not None and hasattr(sol, "nlu")) else None,
            "accepted_internal_steps": int(len(sol.t) - 1) if (sol is not None and len(sol.t) > 1) else None,
            "dt_min": None,
            "dt_median": None,
            "dt_max": None,
            "last_valid_state": last_y[0].tolist(),
            "max_state_abs": float(max_y_abs[0]),
            "max_deriv_abs": float(max_dy_abs[0]),
            "jac_last_eig_real": [float(np.real(e)) for e in ev_last] if np.all(np.isfinite(ev_last)) else None,
            "jac_last_eig_imag": [float(np.imag(e)) for e in ev_last] if np.all(np.isfinite(ev_last)) else None,
            "jac_last_rho": float(np.max(np.abs(ev_last))) if np.all(np.isfinite(ev_last)) else None,
            "cap_hit": bool(cap_hit[0]),
            "watchdog_timeout": False,
        }
        if sol is not None and len(sol.t) > 2:
            dts = np.diff(sol.t)
            rec["dt_min"] = float(np.min(dts))
            rec["dt_median"] = float(np.median(dts))
            rec["dt_max"] = float(np.max(dts))

        if out_traj_path is not None:
            if sol is not None and sol.success:
                tp = np.linspace(0.0, dur, 1500, dtype=np.float64)
                np.savez_compressed(out_traj_path, t=tp, y=sol.sol(tp), t_mesh=sol.t, y_mesh=sol.y, status="CONVERGED")
            elif len(t_hist) >= 2:
                np.savez_compressed(out_traj_path, t=np.array(t_hist), y=np.array(y_hist).T, status=status)
        q.put(rec)
    except Exception as e:
        q.put({
            "mu": mu, "method": method, "jac_mode": jac_mode, "rtol": rtol, "atol": atol,
            "status": "WORKER_ERROR", "message": f"{type(e).__name__}: {e}",
            "watchdog_timeout": False,
        })


def run_solve_watchdog(
    mu: int, ckpt: Path, ds: Path, dur: float, method: str, jac_mode: str,
    rtol: float, atol: float, max_rhs_evals: int, out_traj: Path | None, timeout_sec: float = 120.0,
) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(
        target=_solve_worker,
        args=(mu, str(ckpt), str(ds), dur, method, jac_mode, rtol, atol, max_rhs_evals, str(out_traj) if out_traj else None, q),
    )
    p.start()
    try:
        rec = q.get(timeout=timeout_sec)
        p.join(timeout=10.0)
        return rec
    except queue_mod.Empty:
        if p.is_alive():
            p.terminate()
            p.join(timeout=5.0)
        return {
            "mu": mu, "method": method, "jac_mode": jac_mode, "rtol": rtol, "atol": atol,
            "max_rhs_evals": max_rhs_evals, "status": "WATCHDOG_TIMEOUT",
            "message": f"Terminated after {timeout_sec}s", "watchdog_timeout": True,
        }


def analyze_mu10_drift(p1_dir: Path, p2_dir: Path, dur: float) -> dict[str, Any]:
    vdp = VanDerPol(mu=10.0)
    z = np.load(p1_dir / "vdp_mu10_dataset.npz", allow_pickle=True)
    xm, xs, ym, ys = z["x_mean"], z["x_std"], z["y_mean"], z["y_std"]
    model = build_model(seed=42, dtype=torch.float64)
    model.load_state_dict(torch.load(p2_dir / "mu_10" / "vdp_mu10_w64_best.pt", map_location="cpu", weights_only=True))
    model.to(dtype=torch.float64).eval()

    def l_rhs(t: float, y: np.ndarray) -> np.ndarray:
        return phys_rhs_np(model, y, xm, xs, ym, ys)

    def l_jac(t: float, y: np.ndarray) -> np.ndarray:
        return phys_jacobian_ad(model, y, xm, xs, ym, ys)

    y0 = np.array([2.0, 0.0], dtype=np.float64)
    sa = solve_ivp(vdp.rhs, (0.0, dur), y0, method="Radau", jac=vdp.jacobian, rtol=1e-12, atol=1e-14, dense_output=True)
    sl = solve_ivp(l_rhs, (0.0, dur), y0, method="Radau", jac=l_jac, rtol=1e-11, atol=1e-13, dense_output=True)

    tg = build_transition_grid(dur, sa.sol, sl.sol, 10.0, level=8)
    ya, yl = sa.sol(tg), sl.sol(tg)
    unaligned_l2 = trapz_rel_l2(tg, yl, ya)
    x_l2 = float(math.sqrt(np.trapezoid((yl[0] - ya[0]) ** 2, tg) / float(np.trapezoid(ya[0] ** 2, tg))))
    v_l2 = float(math.sqrt(np.trapezoid((yl[1] - ya[1]) ** 2, tg) / float(np.trapezoid(ya[1] ** 2, tg))))

    # Upward and downward zero crossings of x(t)
    def crossings(t_arr: np.ndarray, x_arr: np.ndarray, upward: bool) -> list[float]:
        out = []
        for i in range(len(x_arr) - 1):
            cond = (x_arr[i] <= 0.0 and x_arr[i + 1] > 0.0) if upward else (x_arr[i] >= 0.0 and x_arr[i + 1] < 0.0)
            if cond and abs(x_arr[i + 1] - x_arr[i]) > 1e-15:
                out.append(float(t_arr[i] + (-x_arr[i]) / (x_arr[i + 1] - x_arr[i]) * (t_arr[i + 1] - t_arr[i])))
        return out

    za_up, zl_up = crossings(tg, ya[0], True), crossings(tg, yl[0], True)
    za_dn, zl_dn = crossings(tg, ya[0], False), crossings(tg, yl[0], False)

    # First-cycle vs second-cycle error (using half-period boundary at first upward crossing)
    half_t = float(za_up[0]) if za_up else dur / 2.0
    m1, m2 = tg <= half_t, tg >= half_t
    cyc1_l2 = trapz_rel_l2(tg[m1], yl[:, m1], ya[:, m1])
    cyc2_l2 = trapz_rel_l2(tg[m2], yl[:, m2], ya[:, m2])

    # Transition-resolved global phase alignment using first downward crossing (first jump!)
    shift_dn1 = float(zl_dn[0] - za_dn[0])
    shift_up1 = float(zl_up[0] - za_up[0])
    # Optimal global time shift on transition-resolved grid
    shifts = np.linspace(-2.5, 0.5, 121, dtype=np.float64)
    best_sh, best_err = 0.0, float("inf")
    for sh in shifts:
        t_lo, t_hi = max(0.0, -sh), min(dur, dur - sh)
        tg_s = build_transition_grid(t_hi - t_lo, lambda t: sa.sol(t + t_lo), lambda t: sl.sol(t + t_lo + sh), 10.0, level=2)
        e = trapz_rel_l2(tg_s, sl.sol(tg_s + t_lo + sh), sa.sol(tg_s + t_lo))
        if e < best_err:
            best_err, best_sh = e, float(sh)

    # Individual-cycle optimal alignment (period scaling)
    per_a = float(za_up[1] - za_up[0]) if len(za_up) >= 2 else float(dur / 2.0)
    per_l = float(zl_up[1] - zl_up[0]) if len(zl_up) >= 2 else float(dur / 2.0)
    scale = per_l / per_a
    t_end_sc = min(dur, dur / scale)
    tg_sc = build_transition_grid(t_end_sc, sa.sol, lambda t: sl.sol(t * scale), 10.0, level=4)
    period_scaled_l2 = trapz_rel_l2(tg_sc, sl.sol(tg_sc * scale), sa.sol(tg_sc))
    period_scaled_x_l2 = float(math.sqrt(np.trapezoid((sl.sol(tg_sc * scale)[0] - sa.sol(tg_sc)[0]) ** 2, tg_sc) / float(np.trapezoid(sa.sol(tg_sc)[0] ** 2, tg_sc))))
    period_scaled_v_l2 = float(math.sqrt(np.trapezoid((sl.sol(tg_sc * scale)[1] - sa.sol(tg_sc)[1]) ** 2, tg_sc) / float(np.trapezoid(sa.sol(tg_sc)[1] ** 2, tg_sc))))

    # Transition-duration proxy
    def tdur(t_arr, v_arr):
        va = np.abs(v_arr)
        return float(np.trapezoid((va >= 0.1 * np.max(va)).astype(np.float64), t_arr))

    return {
        "unaligned_two_cycle_rel_l2": unaligned_l2,
        "unaligned_x_rel_l2": x_l2,
        "unaligned_v_rel_l2": v_l2,
        "cycle1_rel_l2": cyc1_l2,
        "cycle2_rel_l2": cyc2_l2,
        "ana_down_crossings": za_dn,
        "lrn_down_crossings": zl_dn,
        "ana_up_crossings": za_up,
        "lrn_up_crossings": zl_up,
        "shift_first_down_crossing": shift_dn1,
        "shift_first_up_crossing": shift_up1,
        "period_ana": per_a,
        "period_lrn": per_l,
        "period_ratio_lrn_to_ana": scale,
        "period_error_pct": 100.0 * abs(per_l - per_a) / per_a,
        "best_global_shift": best_sh,
        "best_global_shift_rel_l2": best_err,
        "period_scaled_rel_l2": period_scaled_l2,
        "period_scaled_x_rel_l2": period_scaled_x_l2,
        "period_scaled_v_rel_l2": period_scaled_v_l2,
        "peak_v_pos_ana": float(np.max(ya[1])),
        "peak_v_pos_lrn": float(np.max(yl[1])),
        "peak_v_neg_ana": float(np.min(ya[1])),
        "peak_v_neg_lrn": float(np.min(yl[1])),
        "trans_dur_ana": tdur(tg, ya[1]),
        "trans_dur_lrn": tdur(tg, yl[1]),
        "slow_dur_ana": float(dur - tdur(tg, ya[1])),
        "slow_dur_lrn": float(dur - tdur(tg, yl[1])),
        "cross_data_saved": True,
    }


def analyze_regional_loss_and_grads(p1_dir: Path, p2_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    crit = nn.MSELoss(reduction="none")
    for mu in (1, 10, 50, 100):
        z = np.load(p1_dir / f"vdp_mu{mu}_dataset.npz", allow_pickle=True)
        xm, xs, ym, ys = z["x_mean"], z["x_std"], z["y_mean"], z["y_std"]
        tx, ty, tc = z["train_x"], z["train_y"], z["train_cats"]
        model = build_model(seed=42, dtype=torch.float32)
        model.load_state_dict(torch.load(p2_dir / f"mu_{mu}" / f"vdp_mu{mu}_w64_best.pt", map_location="cpu", weights_only=True))
        model.eval()

        txn = torch.tensor((tx - xm) / xs, dtype=torch.float32)
        tyn = torch.tensor((ty - ym) / ys, dtype=torch.float32)
        with torch.no_grad():
            pred_n = model(txn)
            sq_err = (pred_n - tyn) ** 2  # (N, 2)
            total_loss_sum = float(sq_err.sum().item())

        cats_info = {}
        for reg in ("slow", "trans_pos", "trans_neg", "transient", "off_traj"):
            m = tc == reg
            idx = torch.tensor(np.where(m)[0], dtype=torch.long)
            # Loss contribution (fraction of total training MSE sum)
            reg_sum = float(sq_err[idx].sum().item())
            reg_mse_x = float(sq_err[idx, 0].mean().item())
            reg_mse_v = float(sq_err[idx, 1].mean().item())
            # Frozen-checkpoint gradient norm (NO optimizer step!)
            model.zero_grad(set_to_none=True)
            loss_r = crit(model(txn[idx]), tyn[idx]).mean()
            loss_r.backward()
            gn = float(math.sqrt(sum(float((p.grad ** 2).sum().item()) for p in model.parameters() if p.grad is not None)))
            model.zero_grad(set_to_none=True)
            # Physical relative error (component-wise with stable floor)
            yp_phys = ym + ys * pred_n[idx].numpy().astype(np.float64)
            yt_phys = ty[m]
            v_rel = float(np.linalg.norm(yp_phys[:, 1] - yt_phys[:, 1]) / max(float(np.linalg.norm(yt_phys[:, 1])), 1e-6))
            x_rel = float(np.linalg.norm(yp_phys[:, 0] - yt_phys[:, 0]) / max(float(np.linalg.norm(yt_phys[:, 0])), 1e-6))
            joint_rel = float(np.linalg.norm(yp_phys - yt_phys) / max(float(np.linalg.norm(yt_phys)), 1e-6))
            cats_info[reg] = {
                "count": int(np.sum(m)),
                "loss_share_pct": 100.0 * reg_sum / max(total_loss_sum, 1e-30),
                "std_mse_x": reg_mse_x,
                "std_mse_v": reg_mse_v,
                "grad_norm_frozen": gn,
                "phys_x_rel_l2": x_rel,
                "phys_v_rel_l2": v_rel,
                "phys_joint_rel_l2": joint_rel,
                "phys_v_rmse": float(math.sqrt(np.mean((yp_phys[:, 1] - yt_phys[:, 1]) ** 2))),
                "phys_v_max_abs": float(np.max(np.abs(yp_phys[:, 1] - yt_phys[:, 1]))),
            }
        out[str(mu)] = {
            "total_std_mse": total_loss_sum / (2.0 * len(tx)),
            "x_std": xs.tolist(),
            "y_std": ys.tolist(),
            "by_category": cats_info,
        }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--p1-dir", type=Path, default=DEFAULT_P1_DIR)
    parser.add_argument("--p2-dir", type=Path, default=DEFAULT_P2_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.dry_run:
        print(json.dumps({"dry_run": True, "p1_dir": str(args.p1_dir), "p2_dir": str(args.p2_dir)}, indent=2))
        return 0

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.output_dir or (ROOT / "runs" / "exp5b_phase2b_diag" / f"{ts}_diagnostics")
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"BLOCKED: non-empty output dir: {out_dir}")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_dir = out_dir / "trajs"
    traj_dir.mkdir(parents=True, exist_ok=True)

    p1_meta = json.loads((args.p1_dir / "phase1_dataset_summary.json").read_text(encoding="utf-8"))

    # Part 3: Solver diagnostic matrix for mu=50 and mu=100
    solver_records = []
    diag_plan = [
        # Repro original cap
        ("Radau", "fd", 1e-9, 1e-11, 200_000),
        # Tolerance ladder with AD vs FD Jacobian
        ("Radau", "ad", 1e-5, 1e-7, 1_000_000),
        ("Radau", "ad", 1e-7, 1e-9, 1_000_000),
        ("Radau", "ad", 1e-9, 1e-11, 1_000_000),
        ("BDF", "ad", 1e-5, 1e-7, 1_000_000),
        ("BDF", "ad", 1e-7, 1e-9, 1_000_000),
        ("BDF", "ad", 1e-9, 1e-11, 1_000_000),
        ("BDF", "fd", 1e-5, 1e-7, 500_000),
        ("DOP853", "none", 1e-5, 1e-7, 200_000),
    ]
    for mu in (50, 100):
        dur = float(p1_meta["by_mu"][str(mu)]["two_cycle_duration"])
        ckpt = args.p2_dir / f"mu_{mu}" / f"vdp_mu{mu}_w64_best.pt"
        ds = args.p1_dir / f"vdp_mu{mu}_dataset.npz"
        for method, jmode, rtol, atol, cap in diag_plan:
            tp = traj_dir / f"mu{mu}_{method}_{jmode}_{rtol:.0e}.npz"
            print(f"[SOLVE mu={mu:3d}] {method:6s} jac={jmode:4s} rtol={rtol:.0e} cap={cap} ...")
            rec = run_solve_watchdog(mu, ckpt, ds, dur, method, jmode, rtol, atol, cap, tp, timeout_sec=120.0)
            rec["traj_file"] = tp.name if tp.exists() else None
            print(f"  -> {rec['status']:16s} t={rec.get('horizon_frac', 0.0)*100:5.1f}% rhs={rec.get('actual_rhs_evals')} steps={rec.get('accepted_internal_steps')} njev={rec.get('njev')}")
            solver_records.append(rec)

    # Part 5: mu=10 drift & phase decomposition
    print("\n[MU=10] running crossing-time & period-scaling decomposition...")
    dur10 = float(p1_meta["by_mu"]["10"]["two_cycle_duration"])
    mu10_diag = analyze_mu10_drift(args.p1_dir, args.p2_dir, dur10)
    print(f"  unaligned={mu10_diag['unaligned_two_cycle_rel_l2']:.4f} | best_shift={mu10_diag['best_global_shift']:.3f} ({mu10_diag['best_global_shift_rel_l2']:.4f}) | period_scaled={mu10_diag['period_scaled_rel_l2']:.4f}")

    # Part 6: Regional loss contribution & frozen-checkpoint gradient norms
    print("\n[REGIONAL] computing category loss shares and frozen-checkpoint gradient norms...")
    regional = analyze_regional_loss_and_grads(args.p1_dir, args.p2_dir)

    summary = {
        "schema_version": "exp5b_phase2b_diag_v1",
        "created_utc": ts,
        "p1_dir": str(args.p1_dir),
        "p2_dir": str(args.p2_dir),
        "solver_diagnostics": solver_records,
        "mu10_drift_analysis": mu10_diag,
        "regional_loss_and_grads": regional,
    }
    sp = out_dir / "phase2b_diagnostics.json"
    write_strict_json(sp, summary)
    cp = out_dir / "solver_diagnostics.csv"
    keys = ["mu", "method", "jac_mode", "rtol", "atol", "max_rhs_evals", "status", "horizon_frac", "reported_nfev", "actual_rhs_evals", "njev", "nlu", "accepted_internal_steps", "dt_min", "dt_median", "dt_max", "max_state_abs", "max_deriv_abs", "jac_last_rho", "watchdog_timeout"]
    with cp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(safe_json_val(solver_records))
    (out_dir / "checksums.sha256").write_text(
        f"{sha256_file(sp)}  phase2b_diagnostics.json\n{sha256_file(cp)}  solver_diagnostics.csv\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"\n[DONE] Phase 2B diagnostics saved to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
