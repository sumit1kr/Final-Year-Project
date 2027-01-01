"""Experiment 5B Phase 3D-v2: Corrected Strictly Nested Transition-Resolved Validation.

Fixes BOTH defects found in Phase 3D:
  1. Freezes transition intervals ONCE from the union of reference & candidate solver meshes
     (+ dense scan), then refines by EXACT midpoint insertion (strictly nested nodes:
     every node at level k is preserved identically at level 2k).
  2. Requires the FINAL TWO consecutive refinement deltas to BOTH be < 1% (never allowing
     earlier doublings to override a later jump).

Safety & portability:
  - --dry-run performs zero integrations and zero writes.
  - --execute requires CONFIRM_EXP5B_PHASE3D_V2=1 environment variable.
  - --output-dir defaults to an isolated timestamped runs/exp5b_phase3d_v2/<UTC>/ directory
    and rejects existing non-empty output directories.
  - Never writes fresh results into published experiments/logs/ evidence by default.
  - Validates solver success, full integration interval coverage, and finite outputs.
  - Applies evaluation-cap and wall-clock watchdog protection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.systems import VanDerPol
from experiments.stage1_exp5b_phase2_train import set_single_thread, trapz_rel_l2
from experiments.stage1_exp5b_phase2g_e3 import build_e3_model
from experiments.stage1_exp5b_phase3a_pilot import _make_system_fns

DEFAULT_PUB_DIR = ROOT / "experiments" / "logs" / "exp5b"
CONFIRM_ENV_VAR = "CONFIRM_EXP5B_PHASE3D_V2"
FLOOR = 1e-12
THRESHOLDS = (1e-2, 1e-3, 1e-4)
DEFAULT_MAX_EVALS = 500_000
DEFAULT_WATCHDOG_SEC = 120.0


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def default_output_dir() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return ROOT / "runs" / "exp5b_phase3d_v2" / stamp


def ensure_empty_output_dir(out_dir: Path) -> Path:
    resolved = out_dir.resolve()
    if resolved.exists():
        if not resolved.is_dir():
            raise ValueError(f"Output path exists and is not a directory: {resolved}")
        if any(resolved.iterdir()):
            raise ValueError(f"Refusing to write into non-empty output directory: {resolved}")
    return resolved


def validate_solution(sol: Any, t_end: float, label: str, interval_tol: float = 1e-9) -> None:
    """Validate solver success, full [0, t_end] coverage, and finite state values."""
    if not getattr(sol, "success", False):
        raise RuntimeError(f"Solver failed for {label}: {getattr(sol, 'message', 'unknown')}")
    t_arr = np.asarray(sol.t, dtype=np.float64)
    y_arr = np.asarray(sol.y, dtype=np.float64)
    if t_arr.size < 2 or not np.all(np.isfinite(t_arr)) or not np.all(np.isfinite(y_arr)):
        raise RuntimeError(f"Non-finite or empty solution for {label}")
    if abs(float(t_arr[0]) - 0.0) > interval_tol or abs(float(t_arr[-1]) - float(t_end)) > interval_tol:
        raise RuntimeError(
            f"Incomplete integration interval for {label}: [{t_arr[0]}, {t_arr[-1]}] != [0.0, {t_end}]"
        )
    if getattr(sol, "sol", None) is None:
        raise RuntimeError(f"Missing dense_output interpolant for {label}")


def wrap_rhs_with_guards(rf: Any, max_evals: int, deadline: float, label: str) -> Any:
    """Wrap RHS with evaluation cap and wall-clock watchdog."""
    count = 0

    def guarded(t: float, y: np.ndarray) -> np.ndarray:
        nonlocal count
        count += 1
        if count > max_evals:
            raise RuntimeError(f"Evaluation cap ({max_evals}) exceeded for {label}")
        if time.perf_counter() > deadline:
            raise TimeoutError(f"Watchdog timeout exceeded for {label}")
        return rf(t, y)

    return guarded


def build_frozen_base_grid(t_end: float, ref_sol: Any, cand_sol: Any, mu: float) -> np.ndarray:
    """Detect transition regions ONCE from solver meshes + dense scan and build a frozen base grid."""
    pts = [
        np.linspace(0.0, t_end, 401, dtype=np.float64),
        np.asarray(ref_sol.t, dtype=np.float64),
        np.asarray(cand_sol.t, dtype=np.float64),
    ]
    t_scan = np.linspace(0.0, t_end, 20_000, dtype=np.float64)
    if mu > 1.5:
        for sol_obj in (ref_sol, cand_sol):
            va = np.abs(sol_obj.sol(t_scan)[1])
            thr = 0.08 * max(float(np.max(va)), 1e-12)
            idx = np.where(va >= thr)[0]
            if len(idx) > 0:
                dt_s = float(t_scan[1] - t_scan[0])
                for chunk in np.split(idx, np.where(np.diff(idx) > 2)[0] + 1):
                    t0 = max(0.0, float(t_scan[chunk[0]]) - 3.0 * dt_s)
                    t1 = min(t_end, float(t_scan[chunk[-1]]) + 3.0 * dt_s)
                    pts.append(np.linspace(t0, t1, 41, dtype=np.float64))
    return np.unique(np.clip(np.concatenate(pts), 0.0, t_end))


def refine_midpoint_nested(grid: np.ndarray) -> np.ndarray:
    """Insert exact midpoints between consecutive nodes (strictly nested superset)."""
    mids = 0.5 * (grid[:-1] + grid[1:])
    return np.unique(np.concatenate([grid, mids]))


def is_strictly_final_two_converged(deltas: list[float], tol: float = 0.01) -> bool:
    return len(deltas) >= 2 and all(math.isfinite(d) and d >= 0.0 for d in deltas) and deltas[-1] < tol and deltas[-2] < tol


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 3D-v2 strictly midpoint-nested validation")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Inspect inputs and plan without running integrations or writing files")
    mode.add_argument("--execute", action="store_true", help=f"Execute integrations (requires {CONFIRM_ENV_VAR}=1)")
    ap.add_argument("--pub-dir", type=Path, default=DEFAULT_PUB_DIR, help="Base public Exp 5B directory")
    ap.add_argument("--p1-summary", type=Path, default=None, help="Override phase1_dataset_summary.json path")
    ap.add_argument("--p2g-summary", type=Path, default=None, help="Override phase2g_summary.json path")
    ap.add_argument("--p3b-summary", type=Path, default=None, help="Override phase3b_full_summary.json path")
    ap.add_argument("--ckpt-dir", type=Path, default=None, help="Override E3 checkpoints directory")
    ap.add_argument("--output-dir", type=Path, default=None, help="Isolated output directory (default: runs/exp5b_phase3d_v2/<UTC>/)")
    ap.add_argument("--max-evals", type=int, default=DEFAULT_MAX_EVALS, help="Per-solve RHS evaluation cap")
    ap.add_argument("--watchdog-sec", type=float, default=DEFAULT_WATCHDOG_SEC, help="Per-solve wall-clock watchdog (seconds)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.dry_run and not args.execute:
        print("Specify --dry-run (safe inspection) or --execute (with CONFIRM_EXP5B_PHASE3D_V2=1).")
        return 0

    pub_dir: Path = args.pub_dir
    p1_path = args.p1_summary or (pub_dir / "phase1" / "phase1_dataset_summary.json")
    p2g_path = args.p2g_summary or (pub_dir / "phase2g" / "phase2g_summary.json")
    p3b_path = args.p3b_summary or (pub_dir / "phase3b" / "phase3b_full_summary.json")
    ckpt_dir = args.ckpt_dir or (pub_dir / "phase2g" / "checkpoints")
    out_dir = ensure_empty_output_dir(args.output_dir or default_output_dir())

    for p in (p1_path, p2g_path, p3b_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required input file: {p}")
    for mu in (10, 50, 100):
        ck = ckpt_dir / f"vdp_mu{mu}_E3_best.pt"
        if not ck.is_file():
            raise FileNotFoundError(f"Missing required E3 checkpoint: {ck}")

    p3b = json.loads(p3b_path.read_text(encoding="utf-8"))
    rows = p3b["rows"]
    if len(rows) != 144:
        raise ValueError(f"Expected 144 Phase 3B rows, got {len(rows)}")

    if args.dry_run:
        plan = {
            "mode": "DRY_RUN",
            "integrations_executed": 0,
            "files_written": 0,
            "configs_planned": len(rows),
            "p1_summary": str(p1_path),
            "p2g_summary": str(p2g_path),
            "p3b_summary": str(p3b_path),
            "ckpt_dir": str(ckpt_dir),
            "default_output_dir": str(out_dir),
            "max_evals": args.max_evals,
            "watchdog_sec": args.watchdog_sec,
            "confirm_env_var": CONFIRM_ENV_VAR,
        }
        print(json.dumps(plan, indent=2))
        return 0

    if os.environ.get(CONFIRM_ENV_VAR) != "1":
        raise PermissionError(f"Refusing --execute without {CONFIRM_ENV_VAR}=1")

    t0 = time.perf_counter()
    set_single_thread()
    p1 = json.loads(p1_path.read_text(encoding="utf-8"))
    p2g = json.loads(p2g_path.read_text(encoding="utf-8"))

    e3_models = {}
    dur_2cyc = {}
    for mu in (10, 50, 100):
        dur_2cyc[mu] = float(p1["by_mu"][str(mu)]["two_cycle_duration"])
        tr = p2g["e3_training"][f"E3_{mu}"]
        ckpt = ckpt_dir / f"vdp_mu{mu}_E3_best.pt"
        m = build_e3_model(seed=42, dtype=torch.float64)
        m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        m.eval()
        e3_models[mu] = (m, float(tr["x_mean"]), float(tr["x_std"]), float(tr["c_scale"]))

    def get_dur(mu: int, hor: str) -> float:
        return 30.0 if hor == "fixed_30" else dur_2cyc[mu]

    y0 = np.array([2.0, 0.0], dtype=np.float64)
    refs = {}
    for mu in (10, 50, 100):
        for hor in ("fixed_30", "two_cycle"):
            dur = get_dur(mu, hor)
            vdp = VanDerPol(mu=float(mu))
            lbl_a = f"ref_mu{mu}_analytical_{hor}"
            sa = solve_ivp(
                wrap_rhs_with_guards(vdp.rhs, args.max_evals, time.perf_counter() + args.watchdog_sec, lbl_a),
                (0.0, dur), y0, method="Radau", jac=vdp.jacobian, rtol=1e-12, atol=1e-14, dense_output=True,
            )
            validate_solution(sa, dur, lbl_a)
            refs[(mu, "analytical", hor)] = sa

            m, xm, xs, cs = e3_models[mu]
            rf, jf = _make_system_fns("E3", mu, m, xm, xs, cs)
            lbl_e = f"ref_mu{mu}_E3_{hor}"
            se = solve_ivp(
                wrap_rhs_with_guards(rf, args.max_evals, time.perf_counter() + args.watchdog_sec, lbl_e),
                (0.0, dur), y0, method="Radau", jac=jf, rtol=1e-11, atol=1e-13, dense_output=True,
            )
            validate_solution(se, dur, lbl_e)
            refs[(mu, "E3", hor)] = se

    vdp100 = VanDerPol(mu=100.0)
    ref100 = refs[(100, "analytical", "two_cycle")]
    lbl_dop = "crosscheck_mu100_DOP853_two_cycle"
    dop100 = solve_ivp(
        wrap_rhs_with_guards(vdp100.rhs, args.max_evals, time.perf_counter() + args.watchdog_sec, lbl_dop),
        (0.0, dur_2cyc[100]), y0, method="DOP853", rtol=1e-12, atol=1e-14, dense_output=True,
    )
    validate_solution(dop100, dur_2cyc[100], lbl_dop)
    g_chk = refine_midpoint_nested(refine_midpoint_nested(build_frozen_base_grid(dur_2cyc[100], ref100, dop100, 100.0)))
    mu100_ref_crosscheck = trapz_rel_l2(g_chk, dop100.sol(g_chk), ref100.sol(g_chk))

    records = []
    conv_cnt = 0
    for i, r in enumerate(rows):
        mu, sys_n, hor = r["mu"], r["system"], r["horizon"]
        dur = get_dur(mu, hor)
        m, xm, xs, cs = e3_models[mu]
        rf, jf = _make_system_fns(sys_n, mu, m if sys_n == "E3" else None, xm, xs, cs)
        kw: dict[str, Any] = {"method": r["method"], "rtol": r["rtol"], "atol": r["atol"], "dense_output": True}
        if r["jac_mode"] in ("analytical", "ad"):
            kw["jac"] = jf
        lbl = r["config_id"]
        sol = solve_ivp(
            wrap_rhs_with_guards(rf, args.max_evals, time.perf_counter() + args.watchdog_sec, lbl),
            (0.0, dur), y0, **kw,
        )
        validate_solution(sol, dur, lbl)
        ref = refs[(mu, sys_n, hor)]

        g = build_frozen_base_grid(dur, ref, sol, float(mu))
        qvals = [trapz_rel_l2(g, sol.sol(g), ref.sol(g))]
        deltas: list[float] = []
        lvl_names = ["1x"]
        for lvl in ("2x", "4x", "8x", "16x", "32x"):
            g_next = refine_midpoint_nested(g)
            assert np.all(np.isin(g, g_next)), "Nesting violated!"
            g = g_next
            val = trapz_rel_l2(g, sol.sol(g), ref.sol(g))
            d = abs(val - qvals[-1]) / max(val, FLOOR)
            qvals.append(val)
            deltas.append(d)
            lvl_names.append(lvl)
            if lvl in ("4x", "8x", "16x", "32x") and is_strictly_final_two_converged(deltas, 0.01):
                break
        conv = is_strictly_final_two_converged(deltas, 0.01)
        if conv:
            conv_cnt += 1
        y_c, y_r = sol.sol(g), ref.sol(g)
        x_err = float(math.sqrt(np.trapezoid((y_c[0] - y_r[0]) ** 2, g) / max(float(np.trapezoid(y_r[0] ** 2, g)), 1e-30)))
        v_err = float(math.sqrt(np.trapezoid((y_c[1] - y_r[1]) ** 2, g) / max(float(np.trapezoid(y_r[1] ** 2, g)), 1e-30)))
        records.append({
            "config_id": r["config_id"], "mu": mu, "system": sys_n, "solver_label": r["solver_label"],
            "tier": r["tier"], "horizon": hor, "timed_nfev": r["reported_nfev"],
            "dense_diag_nfev": int(sol.nfev), "orig_300pt_err": r["num_err_same_field_teval"],
            "nested_tr_err": qvals[-1], "nested_x_err": x_err, "nested_v_err": v_err,
            "final_level": lvl_names[-1], "n_quad_pts": int(len(g)),
            "deltas": deltas, "final_two_converged": conv, "median_ms": r["median_ms"],
        })

    by_id = {x["config_id"]: x for x in records}
    winners = {}
    changes = {}
    for thr in THRESHOLDS:
        tk = f"{thr:.0e}"
        winners[tk] = {}
        changes[tk] = []
        for mu in (10, 50, 100):
            for sys_n in ("analytical", "E3"):
                for tier in ("primary", "secondary"):
                    for hor in ("fixed_30", "two_cycle"):
                        gk = f"mu{mu}_{sys_n}_{tier}_{hor}"
                        grp = [r for r in rows if r["mu"] == mu and r["system"] == sys_n and r["tier"] == tier and r["horizon"] == hor]
                        eo = [r for r in grp if r["num_err_same_field_teval"] <= thr]
                        en = [r for r in grp if by_id[r["config_id"]]["nested_tr_err"] <= thr]
                        wo = min(eo, key=lambda x: x["median_ms"])["solver_label"] if eo else "NONE"
                        wn = min(en, key=lambda x: x["median_ms"])["solver_label"] if en else "NONE"
                        winners[tk][gk] = {"orig_300pt_winner": wo, "nested_v2_winner": wn, "nested_n_elig": len(en)}
                        if wo != wn:
                            changes[tk].append({"group": gk, "orig": wo, "nested_v2": wn})

    out_dir.mkdir(parents=True, exist_ok=True)
    rep = {
        "schema_version": "exp5b_phase3d_v2_nested_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_sec": time.perf_counter() - t0,
        "configs_validated": len(records),
        "final_two_converged_count": conv_cnt,
        "strict_midpoint_nesting_asserted": True,
        "mu100_ana_2cyc_radau_vs_dop853_rel_l2": mu100_ref_crosscheck,
        "winner_changes_vs_300pt": changes,
        "group_winners": winners,
        "validation_records": records,
    }
    sp = out_dir / "phase3d_v2_nested_summary.json"
    sp.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    (out_dir / "phase3d_v2_nested_summary.json.sha256").write_text(
        f"{sha256_file(sp)}  {sp.name}\n", encoding="utf-8"
    )
    print(f"[COMPLETE] Phase 3D-v2: {conv_cnt}/{len(records)} final-two converged -> {sp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
