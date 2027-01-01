"""Experiment 5B Phase 2D: Frozen-Checkpoint Structural Failure Isolation (V0/V1/V2/V3).

Zero training, zero optimizer updates, zero runtime benchmarks.
Evaluates four physical-coordinate vector fields:
  V0: Analytical reference      [v, mu*(1-x^2)*v - x]
  V1: Frozen neural model       [NN_1(x,v), NN_2(x,v)]
  V2: Exact kinematic identity  [v, NN_2(x,v)]
  V3: Analytical acceleration   [NN_1(x,v), mu*(1-x^2)*v - x]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar, root
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.systems import VanDerPol
from experiments.stage1_exp5b_phase2_train import (
    build_model,
    build_transition_grid,
    phys_jacobian_ad,
    phys_rhs_np,
    safe_json_val,
    set_single_thread,
    sha256_file,
    trapz_rel_l2,
    upward_zero_crossings,
    write_strict_json,
)

DEFAULT_PROTOCOL = ROOT / "experiments" / "logs" / "exp5b" / "phase2d" / "frozen_phase2d_structural_protocol.json"
DEFAULT_P1_DIR = ROOT / "runs" / "exp5b_phase1_data" / "pilot_v3"
DEFAULT_P2_DIR = ROOT / "runs" / "exp5b_phase2_train" / "20261231T063736Z_pilot_4model"
DEFAULT_P2C_DIR = ROOT / "runs" / "exp5b_phase2c_ablation" / "20261231T070634Z_abc_5model"


def make_variant_callables(
    variant: str,
    vdp: VanDerPol,
    model: torch.nn.Module,
    xm: np.ndarray,
    xs: np.ndarray,
    ym: np.ndarray,
    ys: np.ndarray,
) -> tuple[Callable[[float, np.ndarray], np.ndarray], Callable[[float, np.ndarray], np.ndarray]]:
    """Return physical-coordinate (rhs, jacobian) for V0, V1, V2, or V3."""
    if variant == "V0":
        return vdp.rhs, vdp.jacobian

    def rhs_fn(t: float, y: np.ndarray) -> np.ndarray:
        y_arr = np.asarray(y, dtype=np.float64)
        if variant == "V1":
            return phys_rhs_np(model, y_arr, xm, xs, ym, ys)
        if variant == "V2":
            nn_out = phys_rhs_np(model, y_arr, xm, xs, ym, ys)
            return np.array([y_arr[1], nn_out[1]], dtype=np.float64)
        if variant == "V3":
            nn_out = phys_rhs_np(model, y_arr, xm, xs, ym, ys)
            fa = vdp.rhs(0.0, y_arr)
            return np.array([nn_out[0], fa[1]], dtype=np.float64)
        raise ValueError(f"Unknown variant: {variant}")

    def jac_fn(t: float, y: np.ndarray) -> np.ndarray:
        y_arr = np.asarray(y, dtype=np.float64)
        if variant == "V1":
            return phys_jacobian_ad(model, y_arr, xm, xs, ym, ys)
        if variant == "V2":
            jn = phys_jacobian_ad(model, y_arr, xm, xs, ym, ys)
            return np.array([[0.0, 1.0], [jn[1, 0], jn[1, 1]]], dtype=np.float64)
        if variant == "V3":
            jn = phys_jacobian_ad(model, y_arr, xm, xs, ym, ys)
            ja = vdp.jacobian(0.0, y_arr)
            return np.array([[jn[0, 0], jn[0, 1]], [ja[1, 0], ja[1, 1]]], dtype=np.float64)
        raise ValueError(f"Unknown variant: {variant}")

    return rhs_fn, jac_fn


def classify_stability(eigvals: np.ndarray) -> str:
    re = np.real(eigvals)
    im = np.imag(eigvals)
    is_complex = bool(np.any(np.abs(im) > 1e-8))
    if np.all(re < -1e-8):
        return "STABLE_FOCUS" if is_complex else "STABLE_NODE"
    if np.all(re > 1e-8):
        return "UNSTABLE_FOCUS" if is_complex else "UNSTABLE_NODE"
    if np.any(re > 1e-8) and np.any(re < -1e-8):
        return "SADDLE"
    return "NON_HYPERBOLIC"


def find_equilibria(
    variant: str,
    rhs_fn: Callable[[float, np.ndarray], np.ndarray],
    jac_fn: Callable[[float, np.ndarray], np.ndarray],
    extra_starts: list[list[float]] | None = None,
) -> dict[str, Any]:
    """Deterministic multi-start equilibrium search + V2 1D root scan NN_2(x, 0) = 0."""
    xs_g = np.linspace(-3.0, 3.0, 13)
    vs_g = np.linspace(-1.0, 1.0, 7)
    starts = [[0.0, 0.0]] + [[float(x), float(v)] for x in xs_g for v in vs_g]
    if extra_starts:
        starts.extend(extra_starts)

    # Origin check
    f0 = rhs_fn(0.0, np.array([0.0, 0.0]))
    j0 = jac_fn(0.0, np.array([0.0, 0.0]))
    ev0 = np.linalg.eigvals(j0)
    origin_info = {
        "residual_norm": float(np.linalg.norm(f0)),
        "eig_real": [float(np.real(e)) for e in ev0],
        "eig_imag": [float(np.imag(e)) for e in ev0],
        "stability": classify_stability(ev0),
    }

    found: list[dict[str, Any]] = []
    def _try_add(y_cand: np.ndarray) -> None:
        if not np.all(np.isfinite(y_cand)):
            return
        if abs(y_cand[0]) > 4.0 or abs(y_cand[1]) > 4.0:
            return
        fc = rhs_fn(0.0, y_cand)
        rn = float(np.linalg.norm(fc))
        if rn > 1e-6:
            return
        for ex in found:
            if float(np.linalg.norm(y_cand - np.array(ex["state"]))) < 1e-3:
                return
        jc = jac_fn(0.0, y_cand)
        ev = np.linalg.eigvals(jc)
        found.append({
            "state": [float(y_cand[0]), float(y_cand[1])],
            "residual_norm": rn,
            "eig_real": [float(np.real(e)) for e in ev],
            "eig_imag": [float(np.imag(e)) for e in ev],
            "rho": float(np.max(np.abs(ev))),
            "stability": classify_stability(ev),
            "is_origin": bool(float(np.linalg.norm(y_cand)) < 1e-2),
        })

    for st in starts:
        try:
            sol = root(lambda y: rhs_fn(0.0, y), np.array(st, dtype=np.float64), tol=1e-10)
            if sol.success:
                _try_add(sol.x)
        except Exception:
            continue

    # Specific 1D root scan for V2: NN_2(x, 0) = 0 on [-3, 3]
    v2_scan_roots: list[float] = []
    if variant == "V2":
        x_scan = np.linspace(-3.0, 3.0, 241)
        g_vals = np.array([rhs_fn(0.0, np.array([xi, 0.0]))[1] for xi in x_scan])
        for i in range(len(x_scan) - 1):
            if g_vals[i] == 0.0:
                v2_scan_roots.append(float(x_scan[i]))
            elif g_vals[i] * g_vals[i + 1] < 0.0:
                try:
                    rx = float(brentq(lambda x: rhs_fn(0.0, np.array([x, 0.0]))[1], x_scan[i], x_scan[i + 1]))
                    v2_scan_roots.append(rx)
                    _try_add(np.array([rx, 0.0]))
                except Exception:
                    pass

    found.sort(key=lambda e: (not e["is_origin"], e["state"][0]))
    return {
        "origin": origin_info,
        "equilibria": found,
        "num_equilibria": len(found),
        "num_artificial_stable": sum(1 for e in found if (not e["is_origin"]) and e["stability"].startswith("STABLE")),
        "v2_1d_roots_x": v2_scan_roots if variant == "V2" else None,
    }


def _exact_peak_v(sol: Any, t_end: float) -> float:
    t40 = np.linspace(0.0, t_end, 40_000, dtype=np.float64)
    v40 = np.abs(sol(t40)[1])
    idx = int(np.argmax(v40))
    lo, hi = float(t40[max(0, idx - 20)]), float(t40[min(len(t40) - 1, idx + 20)])
    if hi > lo + 1e-12:
        res = minimize_scalar(lambda t: -abs(float(sol(t)[1])), bounds=(lo, hi), method="bounded")
        return float(-res.fun)
    return float(v40[idx])


def eval_variant_rollouts(
    mu: int,
    variant: str,
    rhs_fn: Callable[[float, np.ndarray], np.ndarray],
    jac_fn: Callable[[float, np.ndarray], np.ndarray],
    vdp: VanDerPol,
    dur_2cyc: float,
    out_traj_path: Path | None = None,
) -> dict[str, Any]:
    period_ref = dur_2cyc / 2.0
    horizons = {
        "short": (np.array([2.0, 0.0]), min(2.0, 0.25 * period_ref)),
        "fixed_30": (np.array([2.0, 0.0]), 30.0),
        "two_cycle": (np.array([2.0, 0.0]), dur_2cyc),
        "held_out_val": (np.array([2.15, -0.10]), dur_2cyc),
    }
    res: dict[str, Any] = {}
    for hname, (y0, t_end) in horizons.items():
        sa = solve_ivp(vdp.rhs, (0.0, t_end), y0, method="Radau", jac=vdp.jacobian, rtol=1e-12, atol=1e-14, dense_output=True)
        cnt = [0]
        def wr(t: float, y: np.ndarray) -> np.ndarray:
            cnt[0] += 1
            if cnt[0] > 300_000:
                raise RuntimeError("MAX_RHS_EVALS_300K")
            return rhs_fn(t, y)
        try:
            sl = solve_ivp(wr, (0.0, t_end), y0, method="Radau", jac=jac_fn, rtol=1e-9, atol=1e-11, dense_output=True)
            if not sl.success or not np.all(np.isfinite(sl.y)):
                res[hname] = {"status": f"SOLVER_FAILED: {sl.message}", "actual_rhs": cnt[0]}
                continue
        except Exception as e:
            res[hname] = {"status": f"{type(e).__name__}: {e}", "actual_rhs": cnt[0]}
            continue

        tg = build_transition_grid(t_end, sa.sol, sl.sol, float(mu), level=4)
        ya, yl = sa.sol(tg), sl.sol(tg)
        rel_l2 = trapz_rel_l2(tg, yl, ya)
        x_l2 = float(math.sqrt(np.trapezoid((yl[0] - ya[0]) ** 2, tg) / max(float(np.trapezoid(ya[0] ** 2, tg)), 1e-30)))
        v_l2 = float(math.sqrt(np.trapezoid((yl[1] - ya[1]) ** 2, tg) / max(float(np.trapezoid(ya[1] ** 2, tg)), 1e-30)))
        pk_a, pk_l = _exact_peak_v(sa.sol, t_end), _exact_peak_v(sl.sol, t_end)
        pk_err = 100.0 * abs(pk_l - pk_a) / max(pk_a, 1e-12)
        za = upward_zero_crossings(tg, ya[0])
        zl = upward_zero_crossings(tg, yl[0])
        per_a = float(np.median(np.diff(za))) if len(za) >= 2 else None
        per_l = float(np.median(np.diff(zl))) if len(zl) >= 2 else None
        per_err = (100.0 * abs(per_l - per_a) / per_a) if (per_a and per_l) else None
        # BDF cross-check on two_cycle
        bdf_agree = None
        if hname == "two_cycle":
            try:
                sb = solve_ivp(rhs_fn, (0.0, t_end), y0, method="BDF", jac=jac_fn, rtol=1e-9, atol=1e-11, dense_output=True)
                if sb.success and np.all(np.isfinite(sb.y)):
                    bdf_agree = trapz_rel_l2(tg, sl.sol(tg), sb.sol(tg))
            except Exception:
                bdf_agree = None
        res[hname] = {
            "status": "CONVERGED", "actual_rhs": cnt[0], "accepted_steps": int(len(sl.t) - 1),
            "rel_l2": rel_l2, "x_rel_l2": x_l2, "v_rel_l2": v_l2,
            "peak_v_ana": pk_a, "peak_v_lrn": pk_l, "peak_vel_err_pct": pk_err,
            "n_upward_zc_ref": int(len(za)), "n_upward_zc_lrn": int(len(zl)),
            "completed_oscillations": max(0, int(len(zl)) - 1),
            "period_ref": per_a, "period_lrn": per_l, "period_err_pct": per_err,
            "radau_vs_bdf_rel_l2": bdf_agree,
            "y_end": sl.y[:, -1].tolist(),
        }
        if hname == "two_cycle" and out_traj_path is not None:
            tp = np.linspace(0.0, t_end, 1200, dtype=np.float64)
            np.savez_compressed(out_traj_path, t=tp, ya=sa.sol(tp), yl=sl.sol(tp))
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--p1-dir", type=Path, default=DEFAULT_P1_DIR)
    parser.add_argument("--p2-dir", type=Path, default=DEFAULT_P2_DIR)
    parser.add_argument("--p2c-dir", type=Path, default=DEFAULT_P2C_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.dry_run:
        print(json.dumps({"dry_run": True, "variants": ["V0", "V1", "V2", "V3"], "primary_mus": [1, 10, 50, 100], "secondary_arm_b": [50, 100]}, indent=2))
        return 0

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.output_dir or (ROOT / "runs" / "exp5b_phase2d_struct" / f"{ts}_v0123")
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"BLOCKED: non-empty output dir: {out_dir}")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "trajs").mkdir(parents=True, exist_ok=True)

    set_single_thread()
    p1 = json.loads((args.p1_dir / "phase1_dataset_summary.json").read_text(encoding="utf-8"))

    targets: list[tuple[str, int, Path]] = [
        ("A", 1, args.p2_dir / "mu_1" / "vdp_mu1_w64_best.pt"),
        ("A", 10, args.p2_dir / "mu_10" / "vdp_mu10_w64_best.pt"),
        ("A", 50, args.p2_dir / "mu_50" / "vdp_mu50_w64_best.pt"),
        ("A", 100, args.p2_dir / "mu_100" / "vdp_mu100_w64_best.pt"),
        ("B", 50, args.p2c_dir / "B_mu_50" / "vdp_mu50_B_best.pt"),
        ("B", 100, args.p2c_dir / "B_mu_100" / "vdp_mu100_B_best.pt"),
    ]
    known_eq = {50: [[2.1293, 0.0107]], 100: [[2.4274, -0.0429]]}

    results: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    for arm, mu, ckpt in targets:
        key = f"{arm}_{mu}"
        print(f"\n=== [{key}] V0 / V1 / V2 / V3 ===")
        vdp = VanDerPol(mu=float(mu))
        z = np.load(args.p1_dir / f"vdp_mu{mu}_dataset.npz", allow_pickle=True)
        xm, xs, ym, ys = z["x_mean"], z["x_std"], z["y_mean"], z["y_std"]
        dur = float(p1["by_mu"][str(mu)]["two_cycle_duration"])
        model = build_model(seed=42, dtype=torch.float64)
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        model.eval()

        # Slow-manifold identity error & acceleration error on test slow split
        tx_e, ty_e, tc_e = z["test_x"], z["test_y"], z["test_cats"]
        mk_s = tc_e == "slow"
        yp_s = phys_rhs_np(model, tx_e[mk_s], xm, xs, ym, ys)
        id_err = yp_s[:, 0] - tx_e[mk_s, 1]
        acc_err = yp_s[:, 1] - ty_e[mk_s, 1]
        geom = {
            "slow_kinematic_id_max_abs": float(np.max(np.abs(id_err))),
            "slow_kinematic_id_rmse": float(math.sqrt(np.mean(id_err ** 2))),
            "slow_accel_max_abs": float(np.max(np.abs(acc_err))),
            "slow_accel_rmse": float(math.sqrt(np.mean(acc_err ** 2))),
        }

        v_out: dict[str, Any] = {}
        for var in ("V0", "V1", "V2", "V3"):
            rfn, jfn = make_variant_callables(var, vdp, model, xm, xs, ym, ys)
            eq_info = find_equilibria(var, rfn, jfn, extra_starts=known_eq.get(mu))
            ro_info = eval_variant_rollouts(mu, var, rfn, jfn, vdp, dur, out_dir / "trajs" / f"{key}_{var}.npz")
            tc = ro_info.get("two_cycle", {})
            print(
                f"  {var}: eq={eq_info['num_equilibria']} (art_stab={eq_info['num_artificial_stable']}) | "
                f"orig={eq_info['origin']['stability']:14s} | 2cyc={tc.get('status'):9s} "
                f"L2={str(round(tc['rel_l2'],4)) if tc.get('rel_l2') is not None else 'None':>6s} "
                f"per%={str(round(tc['period_err_pct'],2)) if tc.get('period_err_pct') is not None else 'None':>5s} "
                f"pk%={str(round(tc['peak_vel_err_pct'],2)) if tc.get('peak_vel_err_pct') is not None else 'None':>6s} "
                f"zc={tc.get('n_upward_zc_lrn')}/{tc.get('n_upward_zc_ref')}"
            )
            v_out[var] = {"equilibria": eq_info, "rollouts": ro_info}
            csv_rows.append({
                "key": key, "arm": arm, "mu": mu, "variant": var,
                "num_eq": eq_info["num_equilibria"], "num_art_stable": eq_info["num_artificial_stable"],
                "origin_stability": eq_info["origin"]["stability"],
                "two_cyc_status": tc.get("status"), "two_cyc_rel_l2": tc.get("rel_l2"),
                "x_rel_l2": tc.get("x_rel_l2"), "v_rel_l2": tc.get("v_rel_l2"),
                "period_err_pct": tc.get("period_err_pct"), "peak_vel_err_pct": tc.get("peak_vel_err_pct"),
                "n_upward_zc_lrn": tc.get("n_upward_zc_lrn"), "completed_osc": tc.get("completed_oscillations"),
            })
        results[key] = {"arm": arm, "mu": mu, "ckpt_sha256": sha256_file(ckpt), "slow_geometry": geom, "variants": v_out}

    summary = {"schema_version": "exp5b_phase2d_results_v1", "created_utc": ts, "models": results}
    sp = out_dir / "phase2d_summary.json"
    write_strict_json(sp, summary)
    cp = out_dir / "phase2d_summary.csv"
    with cp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(safe_json_val(csv_rows))
    (out_dir / "checksums.sha256").write_text(
        f"{sha256_file(sp)}  phase2d_summary.json\n{sha256_file(cp)}  phase2d_summary.csv\n",
        encoding="utf-8", newline="\n",
    )
    print(f"\n[COMPLETE] Phase 2D results saved to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
