"""Experiment 5B Phase 3D-v2: Corrected Strictly Nested Transition-Resolved Validation.

Fixes BOTH defects found in Phase 3D:
  1. Freezes transition intervals ONCE from the union of reference & candidate solver meshes
     (+ dense scan), then refines by EXACT midpoint insertion (strictly nested nodes:
     every node at level k is preserved identically at level 2k).
  2. Requires the FINAL TWO consecutive refinement deltas to BOTH be < 1% (never allowing
     earlier doublings to override a later jump).

Also cross-checks the mu=100 analytical two_cycle reference against DOP853 (1e-12/1e-14).
Preserves original Phase 3B and Phase 3D evidence byte-exact.
"""
from __future__ import annotations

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

PUB_DIR = ROOT / "experiments" / "logs" / "exp5b"
FLOOR = 1e-12
THRESHOLDS = (1e-2, 1e-3, 1e-4)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    grid = np.unique(np.clip(np.concatenate(pts), 0.0, t_end))
    return grid


def refine_midpoint_nested(grid: np.ndarray) -> np.ndarray:
    """Insert exact midpoints between consecutive nodes (strictly nested superset)."""
    mids = 0.5 * (grid[:-1] + grid[1:])
    return np.unique(np.concatenate([grid, mids]))


def is_strictly_final_two_converged(deltas: list[float], tol: float = 0.01) -> bool:
    return len(deltas) >= 2 and deltas[-1] < tol and deltas[-2] < tol


def main() -> int:
    t0 = time.perf_counter()
    set_single_thread()
    p1 = json.loads((PUB_DIR / "phase1" / "phase1_dataset_summary.json").read_text(encoding="utf-8"))
    p2g = json.loads((PUB_DIR / "phase2g" / "phase2g_summary.json").read_text(encoding="utf-8"))
    p3b = json.loads((PUB_DIR / "phase3b" / "phase3b_full_summary.json").read_text(encoding="utf-8"))
    rows = p3b["rows"]

    e3_models = {}
    dur_2cyc = {}
    for mu in (10, 50, 100):
        dur_2cyc[mu] = float(p1["by_mu"][str(mu)]["two_cycle_duration"])
        tr = p2g["e3_training"][f"E3_{mu}"]
        ckpt = PUB_DIR / "phase2g" / "checkpoints" / f"vdp_mu{mu}_E3_best.pt"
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
            refs[(mu, "analytical", hor)] = solve_ivp(vdp.rhs, (0.0, dur), y0, method="Radau", jac=vdp.jacobian, rtol=1e-12, atol=1e-14, dense_output=True)
            m, xm, xs, cs = e3_models[mu]
            rf, jf = _make_system_fns("E3", mu, m, xm, xs, cs)
            refs[(mu, "E3", hor)] = solve_ivp(rf, (0.0, dur), y0, method="Radau", jac=jf, rtol=1e-11, atol=1e-13, dense_output=True)

    # Independent DOP853 cross-check for mu=100 analytical two_cycle reference
    vdp100 = VanDerPol(mu=100.0)
    ref100 = refs[(100, "analytical", "two_cycle")]
    dop100 = solve_ivp(vdp100.rhs, (0.0, dur_2cyc[100]), y0, method="DOP853", rtol=1e-12, atol=1e-14, dense_output=True)
    g_chk = build_frozen_base_grid(dur_2cyc[100], ref100, dop100, 100.0)
    g_chk = refine_midpoint_nested(refine_midpoint_nested(g_chk))
    mu100_ref_crosscheck = trapz_rel_l2(g_chk, dop100.sol(g_chk), ref100.sol(g_chk))
    print(f"[REF CHECK] mu=100 analytical two_cycle Radau(1e-12) vs DOP853(1e-12): rel_L2 = {mu100_ref_crosscheck:.3e}")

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
        sol = solve_ivp(rf, (0.0, dur), y0, **kw)
        ref = refs[(mu, sys_n, hor)]

        g = build_frozen_base_grid(dur, ref, sol, float(mu))
        qvals = [trapz_rel_l2(g, sol.sol(g), ref.sol(g))]
        deltas: list[float] = []
        lvl_names = ["1x"]
        # Refine up to 32x (5 midpoint doublings max) using STRICT midpoint nesting
        for lvl in ("2x", "4x", "8x", "16x", "32x"):
            g_next = refine_midpoint_nested(g)
            # Verify strict nesting invariant!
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
        if (i + 1) % 36 == 0:
            print(f"  [V2] {i+1}/144 ({conv_cnt}/{i+1} final-two converged)")

    # Recompute winners at 1e-2, 1e-3, 1e-4 vs original 300-pt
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

    out_dir = PUB_DIR / "phase3d_v2"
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
    sp.write_text(json.dumps(rep, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    (out_dir / "phase3d_v2_nested_summary.json.sha256").write_text(f"{sha256_file(sp)}  phase3d_v2_nested_summary.json\n", encoding="utf-8", newline="\n")
    print(f"\n[COMPLETE] Phase 3D-v2: {conv_cnt}/144 final-two converged in {rep['wall_sec']:.1f}s")
    for tk, ch in changes.items():
        print(f"  Winner changes [{tk}]: {ch}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
