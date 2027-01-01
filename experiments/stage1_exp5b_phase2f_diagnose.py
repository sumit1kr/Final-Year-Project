"""Experiment 5B Phase 2F: Frozen E2 Limit-Cycle, Period Drift & Numerical Convergence Audit.

STRICTLY READ-ONLY on all datasets, checkpoints, and Phase 2E evidence.
Zero retraining, zero optimizer updates, zero timing benchmarks.
Sealed confirmatory ICs ([2.25, -0.15], [-2.20, 0.15]) are NEVER accessed.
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
from scipy.optimize import brentq, minimize_scalar
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.systems import VanDerPol
from experiments.stage1_exp5b_phase2_train import (
    build_transition_grid,
    r2_score_np,
    safe_json_val,
    set_single_thread,
    sha256_file,
    trapz_rel_l2,
    write_strict_json,
)
from experiments.stage1_exp5b_phase2e_structured import (
    build_scalar_model,
    g_theta_np,
    structured_jacobian_ad,
    structured_rhs_np,
)

DEFAULT_P1_DIR = ROOT / "runs" / "exp5b_phase1_data" / "pilot_v3"
DEFAULT_P2E_DIR = ROOT / "runs" / "exp5b_phase2e_struct" / "20261231T073959Z_e1e2_6model"
MUS = (10, 50, 100)


def _exact_event_crossings(
    rhs_fn: Callable, jac_fn: Callable, y0: np.ndarray, t_end: float, rtol: float = 1e-9, atol: float = 1e-11
) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
    """Integrate with exact dense event localization for upward & downward x=0 crossings."""
    def ev_up(t, y): return y[0]
    ev_up.direction = 1
    ev_up.terminal = False

    def ev_dn(t, y): return y[0]
    ev_dn.direction = -1
    ev_dn.terminal = False

    sol = solve_ivp(rhs_fn, (0.0, t_end), y0, method="Radau", jac=jac_fn, rtol=rtol, atol=atol, dense_output=True, events=[ev_up, ev_dn])
    t_up = np.asarray(sol.t_events[0], dtype=np.float64)
    t_dn = np.asarray(sol.t_events[1], dtype=np.float64)
    y_up = np.asarray(sol.y_events[0], dtype=np.float64) if len(t_up) > 0 else np.empty((0, 2))
    return sol, t_up, t_dn, y_up


def _exact_peak_v(sol: Any, t_end: float) -> float:
    t40 = np.linspace(0.0, t_end, 40_000, dtype=np.float64)
    v40 = np.abs(sol(t40)[1])
    idx = int(np.argmax(v40))
    lo, hi = float(t40[max(0, idx - 20)]), float(t40[min(len(t40) - 1, idx + 20)])
    if hi > lo + 1e-12:
        res = minimize_scalar(lambda t: -abs(float(sol(t)[1])), bounds=(lo, hi), method="bounded")
        return float(-res.fun)
    return float(v40[idx])


def _zero_v_slice_rhs_jac(model: torch.nn.Module, xm: np.ndarray, xs: np.ndarray, c_scale: float):
    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        x, v = float(y[0]), float(y[1])
        g0 = float(g_theta_np(model, np.array([x, 0.0]), xm, xs, c_scale))
        return np.array([v, -x + v * g0], dtype=np.float64)

    def jac(t: float, y: np.ndarray) -> np.ndarray:
        x, v = float(y[0]), float(y[1])
        dt = next(model.parameters()).dtype
        xt = torch.tensor([x, 0.0], dtype=dt, requires_grad=True)
        xm_t = torch.tensor(xm, dtype=dt)
        xs_t = torch.tensor(xs, dtype=dt)
        g0_t = c_scale * model(((xt - xm_t) / xs_t))
        dg_dx = float(torch.autograd.grad(g0_t, xt)[0][0].item())
        g0 = float(g0_t.item())
        return np.array([[0.0, 1.0], [-1.0 + v * dg_dx, g0]], dtype=np.float64)

    return rhs, jac


def analyze_mu(mu: int, p1: dict, p1_dir: Path, p2e: dict, p2e_dir: Path, out_dir: Path) -> dict[str, Any]:
    vdp = VanDerPol(mu=float(mu))
    T_ref = float(p1["by_mu"][str(mu)]["period_est"])
    dur_2 = 2.0 * T_ref
    dur_6 = 6.2 * T_ref  # guarantees >= 6 full reference cycles

    z = np.load(p1_dir / f"vdp_mu{mu}_dataset.npz", allow_pickle=True)
    xm, xs = z["x_mean"], z["x_std"]
    tr = p2e["training"][f"E2_{mu}"]
    am, a_std, c_scale = tr["a_mean"], tr["a_std"], tr["c_scale"]

    model = build_scalar_model(seed=42, dtype=torch.float64)
    model.load_state_dict(torch.load(tr["best_ckpt"], map_location="cpu", weights_only=True))
    model.eval()

    def lrhs(t, y): return structured_rhs_np("E2", model, y, xm, xs, am, a_std, c_scale)
    def ljac(t, y): return structured_jacobian_ad("E2", model, y, xm, xs, am, a_std, c_scale)
    def g_fn(y): return g_theta_np(model, y, xm, xs, c_scale)

    # PART 2: Extended 6-cycle rollout with exact dense event localization
    y0_cyc = np.array([2.0, 0.0], dtype=np.float64)
    sa6, ta_up, ta_dn, ya_up = _exact_event_crossings(vdp.rhs, vdp.jacobian, y0_cyc, dur_6, rtol=1e-11, atol=1e-13)
    sl6, tl_up, tl_dn, yl_up = _exact_event_crossings(lrhs, ljac, y0_cyc, dur_6, rtol=1e-9, atol=1e-11)

    pers_a = np.diff(ta_up)
    pers_l = np.diff(tl_up)
    n_cmp = min(len(ta_up), len(tl_up))
    drifts_up = (tl_up[:n_cmp] - ta_up[:n_cmp]).tolist()
    per_a_med = float(np.median(pers_a))
    per_l_med = float(np.median(pers_l)) if len(pers_l) > 0 else None
    per_err_pct = (100.0 * (per_l_med - per_a_med) / per_a_med) if per_l_med is not None else None
    per_abs_err_pct = abs(per_err_pct) if per_err_pct is not None else None

    pk_a6 = _exact_peak_v(sa6.sol, dur_6)
    pk_l6 = _exact_peak_v(sl6.sol, dur_6)

    ext_rollout = {
        "horizon": dur_6,
        "ana_num_up_crossings": int(len(ta_up)),
        "lrn_num_up_crossings": int(len(tl_up)),
        "ana_up_crossings": ta_up.tolist(),
        "lrn_up_crossings": tl_up.tolist(),
        "ana_periods": pers_a.tolist(),
        "lrn_periods": pers_l.tolist(),
        "ana_period_median": per_a_med,
        "lrn_period_median": per_l_med,
        "lrn_period_std": float(np.std(pers_l)) if len(pers_l) > 1 else None,
        "signed_period_error_pct": per_err_pct,
        "abs_period_error_pct": per_abs_err_pct,
        "cumulative_phase_drift_up": drifts_up,
        "peak_v_ana_6cyc": pk_a6,
        "peak_v_lrn_6cyc": pk_l6,
        "peak_v_err_pct_6cyc": 100.0 * abs(pk_l6 - pk_a6) / max(pk_a6, 1e-12),
        "poincare_v_at_up_x0": [float(y[1]) for y in yl_up],
        "poincare_return_diffs": [float(abs(yl_up[i + 1, 1] - yl_up[i, 1])) for i in range(max(0, len(yl_up) - 1))],
    }

    # Save compact 6-cycle trajectory for plotting
    t6p = np.linspace(0.0, dur_6, 2000, dtype=np.float64)
    np.savez_compressed(out_dir / "trajs" / f"E2_mu{mu}_6cyc.npz", t=t6p, ya=sa6.sol(t6p), yl=sl6.sol(t6p))

    # PART 3: Limit-cycle attraction from multiple exploratory ICs (sealed ICs untouched!)
    ics = {"cyc_2_0": [2.0, 0.0], "inside_0p5_0": [0.5, 0.0], "outside_2p5_0": [2.5, 0.0], "neg_m2_0": [-2.0, 0.0]}
    attraction = {}
    for ic_name, ic in ics.items():
        s_ic, tup_ic, _, yup_ic = _exact_event_crossings(lrhs, ljac, np.array(ic, dtype=np.float64), 4.2 * T_ref, rtol=1e-8, atol=1e-10)
        p_ic = np.diff(tup_ic)
        attraction[ic_name] = {
            "y0": ic,
            "n_up_crossings": int(len(tup_ic)),
            "last_period": float(p_ic[-1]) if len(p_ic) > 0 else None,
            "period_diff_to_base": float(abs(p_ic[-1] - per_l_med)) if (len(p_ic) > 0 and per_l_med) else None,
            "last_poincare_v": float(yup_ic[-1, 1]) if len(yup_ic) > 0 else None,
            "poincare_v_diff_to_base": float(abs(yup_ic[-1, 1] - yl_up[-1, 1])) if (len(yup_ic) > 0 and len(yl_up) > 0) else None,
        }

    # PART 4: Timing vs Waveform error decomposition (2-cycle, transition-resolved)
    sa2 = solve_ivp(vdp.rhs, (0.0, dur_2), y0_cyc, method="Radau", jac=vdp.jacobian, rtol=1e-12, atol=1e-14, dense_output=True)
    sl2 = solve_ivp(lrhs, (0.0, dur_2), y0_cyc, method="Radau", jac=ljac, rtol=1e-9, atol=1e-11, dense_output=True)
    tg2 = build_transition_grid(dur_2, sa2.sol, sl2.sol, float(mu), level=4)
    ya2, yl2 = sa2.sol(tg2), sl2.sol(tg2)
    unaligned_l2 = trapz_rel_l2(tg2, yl2, ya2)
    x_l2 = float(math.sqrt(np.trapezoid((yl2[0] - ya2[0]) ** 2, tg2) / float(np.trapezoid(ya2[0] ** 2, tg2))))
    v_l2 = float(math.sqrt(np.trapezoid((yl2[1] - ya2[1]) ** 2, tg2) / float(np.trapezoid(ya2[1] ** 2, tg2))))

    # Period-normalized waveform comparison over 1 full cycle [0, T_ref] -> [0, per_l_med]
    scale = (per_l_med / per_a_med) if per_l_med else 1.0
    t_end_pn = min(dur_2, dur_6 / max(scale, 1e-6))
    tg_pn = build_transition_grid(t_end_pn, sa2.sol, lambda t: sl6.sol(t * scale), float(mu), level=4)
    ya_pn = sa2.sol(tg_pn)
    yl_pn = sl6.sol(tg_pn * scale)
    pn_l2 = trapz_rel_l2(tg_pn, yl_pn, ya_pn)
    pn_x_l2 = float(math.sqrt(np.trapezoid((yl_pn[0] - ya_pn[0]) ** 2, tg_pn) / float(np.trapezoid(ya_pn[0] ** 2, tg_pn))))
    pn_v_l2 = float(math.sqrt(np.trapezoid((yl_pn[1] - ya_pn[1]) ** 2, tg_pn) / float(np.trapezoid(ya_pn[1] ** 2, tg_pn))))

    # Symmetric phase-portrait geometric distance (normalized x and v)
    def sym_hausdorff_mean(pa: np.ndarray, pl: np.ndarray) -> float:
        sx = max(float(np.std(pa[0])), 1e-6)
        sv = max(float(np.std(pa[1])), 1e-6)
        an = np.column_stack([pa[0] / sx, pa[1] / sv])
        ln = np.column_stack([pl[0] / sx, pl[1] / sv])
        # Mean nearest-neighbor distance both ways
        d1 = [float(np.min(np.sqrt(np.sum((ln - p) ** 2, axis=1)))) for p in an]
        d2 = [float(np.min(np.sqrt(np.sum((an - p) ** 2, axis=1)))) for p in ln]
        return float(0.5 * (np.mean(d1) + np.mean(d2)))

    t_geo = np.linspace(0.0, dur_2, 1500)
    geo_dist = sym_hausdorff_mean(sa2.sol(t_geo), sl6.sol(np.linspace(0.0, 2.0 * (per_l_med or T_ref), 1500)))
    decomp = {
        "unaligned_2cyc_rel_l2": unaligned_l2,
        "unaligned_x_rel_l2": x_l2,
        "unaligned_v_rel_l2": v_l2,
        "period_scale_ratio": scale,
        "period_normalized_rel_l2": pn_l2,
        "period_normalized_x_rel_l2": pn_x_l2,
        "period_normalized_v_rel_l2": pn_v_l2,
        "symmetric_phase_portrait_dist": geo_dist,
    }
    tpn = np.linspace(0.0, T_ref, 800)
    np.savez_compressed(out_dir / "trajs" / f"E2_mu{mu}_pnorm.npz", t=tpn, ya=sa2.sol(tpn), yl=sl6.sol(tpn * scale))

    # PART 5: Damping coefficient g_theta(x, v) zero locations & v-dependence & energy integral
    x_scan = np.linspace(-2.5, 2.5, 251)
    g_v0 = np.array([float(g_fn(np.array([x, 0.0]))) for x in x_scan])
    zero_xs = []
    for i in range(len(x_scan) - 1):
        if g_v0[i] * g_v0[i + 1] < 0.0:
            zero_xs.append(float(brentq(lambda x: float(g_fn(np.array([x, 0.0]))), x_scan[i], x_scan[i + 1])))
    # Velocity dependence at x = 0, x = 1, x = 1.5
    v_test = np.linspace(-float(mu) * 0.5, float(mu) * 0.5, 21)
    g_vs_v_x1 = [float(g_fn(np.array([1.0, vv]))) for vv in v_test]
    g_vs_v_x0 = [float(g_fn(np.array([0.0, vv]))) for vv in v_test]

    # Energy injection/dissipation over 1 complete cycle
    def energy_integrals(sol_obj: Any, t_end_c: float, is_ana: bool) -> dict[str, float]:
        tc = np.linspace(0.0, t_end_c, 8000)
        yc = sol_obj(tc)
        g_vals = (float(mu) * (1.0 - yc[0] ** 2)) if is_ana else g_fn(yc.T)
        dEdt = g_vals * (yc[1] ** 2)
        inj = float(np.trapezoid(np.maximum(dEdt, 0.0), tc))
        dis = float(np.trapezoid(np.minimum(dEdt, 0.0), tc))
        return {"injection": inj, "dissipation": dis, "net": inj + dis}

    e_ana = energy_integrals(sa6.sol, per_a_med, True)
    e_lrn = energy_integrals(sl6.sol, per_l_med or per_a_med, False)
    damp_energy = {
        "zero_locations_at_v0": zero_xs,
        "zero_err_from_pm1": [float(min(abs(z - (-1.0)), abs(z - 1.0))) for z in zero_xs],
        "g_v_std_at_x0": float(np.std(g_vs_v_x0)),
        "g_v_std_at_x1": float(np.std(g_vs_v_x1)),
        "g_v_range_at_x1": float(np.max(g_vs_v_x1) - np.min(g_vs_v_x1)),
        "energy_ana_1cyc": e_ana,
        "energy_lrn_1cyc": e_lrn,
        "energy_injection_rel_err_pct": 100.0 * abs(e_lrn["injection"] - e_ana["injection"]) / max(e_ana["injection"], 1e-12),
    }

    # PART 6: Numerical convergence ladder (Radau_ad vs BDF_ad vs Radau_ad tighter)
    s_ref = solve_ivp(lrhs, (0.0, dur_2), y0_cyc, method="Radau", jac=ljac, rtol=1e-11, atol=1e-13, dense_output=True)
    conv = {}
    for meth in ("Radau", "BDF"):
        for rt, at in ((1e-5, 1e-7), (1e-7, 1e-9), (1e-9, 1e-11)):
            sc = solve_ivp(lrhs, (0.0, dur_2), y0_cyc, method=meth, jac=ljac, rtol=rt, atol=at, dense_output=True)
            tg_c = build_transition_grid(dur_2, s_ref.sol, sc.sol, float(mu), level=2)
            conv[f"{meth}_{rt:.0e}"] = trapz_rel_l2(tg_c, sc.sol(tg_c), s_ref.sol(tg_c)) if sc.success else None

    # PART 7: Zero-velocity slice diagnostic: dv/dt = -x + v * g_theta(x, 0)
    z_rhs, z_jac = _zero_v_slice_rhs_jac(model, xm, xs, c_scale)
    sz6, tz_up, _, _ = _exact_event_crossings(z_rhs, z_jac, y0_cyc, dur_6, rtol=1e-9, atol=1e-11)
    pers_z = np.diff(tz_up)
    per_z_med = float(np.median(pers_z)) if len(pers_z) > 0 else None
    per_z_err_pct = (100.0 * (per_z_med - per_a_med) / per_a_med) if per_z_med else None
    pk_z = _exact_peak_v(sz6.sol, dur_6)
    slice_diag = {
        "n_up_crossings_6cyc": int(len(tz_up)),
        "period_median": per_z_med,
        "signed_period_error_pct": per_z_err_pct,
        "abs_period_error_pct": abs(per_z_err_pct) if per_z_err_pct is not None else None,
        "peak_v_err_pct": 100.0 * abs(pk_z - pk_a6) / max(pk_a6, 1e-12),
    }

    return {
        "mu": mu,
        "extended_6cyc": ext_rollout,
        "attraction_ic_study": attraction,
        "timing_waveform_decomp": decomp,
        "damping_and_energy": damp_energy,
        "numerical_convergence_vs_radau_1e11": conv,
        "zero_v_slice_diagnostic": slice_diag,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--p1-dir", type=Path, default=DEFAULT_P1_DIR)
    parser.add_argument("--p2e-dir", type=Path, default=DEFAULT_P2E_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.dry_run:
        print(json.dumps({"dry_run": True, "mus": list(MUS), "models": ["E2_10", "E2_50", "E2_100"]}, indent=2))
        return 0

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.output_dir or (ROOT / "runs" / "exp5b_phase2f_diag" / f"{ts}_e2_limitcycle")
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"BLOCKED: non-empty output dir: {out_dir}")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "trajs").mkdir(parents=True, exist_ok=True)

    set_single_thread()
    p1 = json.loads((args.p1_dir / "phase1_dataset_summary.json").read_text(encoding="utf-8"))
    p2e = json.loads((args.p2e_dir / "phase2e_summary.json").read_text(encoding="utf-8"))

    by_mu: dict[str, Any] = {}
    for mu in MUS:
        print(f"\n=== [E2 mu={mu}] Phase 2F 6-Cycle / Poincare / Decomposition / Slice ===")
        r = analyze_mu(mu, p1, args.p1_dir, p2e, args.p2e_dir, out_dir)
        by_mu[str(mu)] = r
        e = r["extended_6cyc"]
        d = r["timing_waveform_decomp"]
        de = r["damping_and_energy"]
        sz = r["zero_v_slice_diagnostic"]
        print(f"  6-cyc period: lrn={e['lrn_period_median']:.4f} vs ana={e['ana_period_median']:.4f} ({e['signed_period_error_pct']:+.3f}%) | zc={e['lrn_num_up_crossings']}/{e['ana_num_up_crossings']} | pk_err={e['peak_v_err_pct_6cyc']:.2f}%")
        print(f"  decomp: unaligned={d['unaligned_2cyc_rel_l2']:.4f} | pnorm={d['period_normalized_rel_l2']:.4f} (x={d['period_normalized_x_rel_l2']:.4f}, v={d['period_normalized_v_rel_l2']:.4f}) | geo={d['symmetric_phase_portrait_dist']:.4f}")
        print(f"  damping zeros@v=0: {[round(z,4) for z in de['zero_locations_at_v0']]} | g_v_range@x=1: {de['g_v_range_at_x1']:.3f} | E_inj_err={de['energy_injection_rel_err_pct']:.2f}%")
        print(f"  zero-v slice: per_err={sz['signed_period_error_pct']:+.3f}% pk_err={sz['peak_v_err_pct']:.2f}% (zc={sz['n_up_crossings_6cyc']})")

    summary = {"schema_version": "exp5b_phase2f_results_v1", "created_utc": ts, "by_mu": by_mu}
    sp = out_dir / "phase2f_summary.json"
    write_strict_json(sp, summary)
    (out_dir / "checksums.sha256").write_text(f"{sha256_file(sp)}  phase2f_summary.json\n", encoding="utf-8", newline="\n")
    print(f"\n[COMPLETE] Phase 2F results saved to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
