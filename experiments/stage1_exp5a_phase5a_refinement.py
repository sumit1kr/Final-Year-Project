"""Experiment 5A Phase 5 Part A Refinement: 1x / 2x / 4x / (8x) Transition-Resolved Validation.

Strictly UNTIMED diagnostic study saved SEPARATELY from the original Phase 5A outputs:
  experiments/logs/exp5a/phase5a_refinement_4x/

- Evaluates all 48 (mu, tol_tier, solver) configs at 1x, 2x, 4x nested composite grids.
- Uses 8x ONLY for any config that has not yet passed <1% across two consecutive doublings.
- Diagnoses the BDF mu=100 phase-aligned discrepancy (previous 32.09% vs current 18.58%):
  separates global mean shift, individual jump/peak shift, and local waveform difference.
- Reconstructs all 8 (mu, tier) accuracy rankings with numerical uncertainty bounds.
- ZERO calibration sweeps, ZERO timed benchmarks, ZERO timing probes.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.systems import VanDerPol
from experiments.stage1_exp5a_phase5a_accuracy import (
    CONV_REL_TOL,
    MAX_EVAL_CAP,
    MU_VALUES,
    P1_SUMMARY,
    REF_RADAU_ATOL,
    REF_RADAU_RTOL,
    SOLVERS,
    TOL_TIERS,
    rising_zero_crossings,
    trapz_comp_rel_l2,
    trapz_rel_l2,
)
from experiments.stage1_exp5a_runner import DiagnosticRHSWrapper, EvaluationCapExceeded

ORIG_JSON = ROOT / "experiments" / "logs" / "exp5a" / "phase5a_accuracy_validation" / "phase5a_accuracy_results.json"
OUT_DIR = ROOT / "experiments" / "logs" / "exp5a" / "phase5a_refinement_4x"
FIG_DIR = ROOT / "docs" / "figures" / "exp5a_phase5a_refinement_4x"
P2B_JSON = ROOT / "experiments" / "logs" / "exp5a" / "phase2b" / "phase2b_audit_and_diagnostics.json"


def build_nested_transition_grid(
    t0: float,
    t1: float,
    active_intervals: np.ndarray,
    ultra_intervals: np.ndarray,
    mult: int,
) -> np.ndarray:
    """Strictly nested transition-resolved grid parameterized by a fixed 1x mask."""
    n_base = len(active_intervals)
    sub_base = mult
    sub_act = 4 * mult
    sub_ult = 12 * mult
    dt = (t1 - t0) / n_base
    segs = []
    for i in range(n_base):
        a = t0 + i * dt
        b = t0 + (i + 1) * dt
        k = sub_ult if ultra_intervals[i] else (sub_act if active_intervals[i] else sub_base)
        segs.append(np.linspace(a, b, k + 1, dtype=np.float64)[:-1])
    segs.append(np.array([t1], dtype=np.float64))
    return np.concatenate(segs)


def compute_transition_masks(
    t0: float, t1: float, ref_sol: Any, cand_sol: Any, vdp: VanDerPol, n_base: int = 4_000
) -> tuple[np.ndarray, np.ndarray]:
    """Build fixed interval masks covering rapid transitions of BOTH ref and candidate."""
    tb = np.linspace(t0, t1, n_base + 1, dtype=np.float64)
    yr = ref_sol(tb)
    yc = cand_sol(tb)
    vr, vc = np.abs(yr[1]), np.abs(yc[1])
    ar, ac = np.abs(vdp.rhs(0.0, yr)[1]), np.abs(vdp.rhs(0.0, yc)[1])
    pvr = max(float(np.max(vr)), 1e-12)
    par = max(float(np.max(ar)), 1e-12)
    act_pt = (vr > 0.10 * pvr) | (vc > 0.10 * pvr) | (ar > 0.05 * par) | (ac > 0.05 * par)
    ult_pt = (vr > 0.50 * pvr) | (vc > 0.50 * pvr) | (ar > 0.25 * par) | (ac > 0.25 * par)

    pad = max(2, int(round(0.002 * n_base)))
    act_pad = np.convolve(act_pt.astype(np.int32), np.ones(2 * pad + 1, dtype=np.int32), mode="same") > 0
    ult_pad = np.convolve(ult_pt.astype(np.int32), np.ones(5, dtype=np.int32), mode="same") > 0

    active_iv = act_pad[:-1] | act_pad[1:]
    ultra_iv = ult_pad[:-1] | ult_pad[1:]
    return active_iv, ultra_iv


def phase_align_diagnostics(t0: float, dur: float, ref_sol: Any, cand_sol: Any) -> dict[str, Any]:
    """Compare global mean shift, individual peak shifts, and optimal lag alignment for BDF mu=100."""
    tu = np.linspace(t0, t0 + dur, 100_001, dtype=np.float64)
    xr = ref_sol(tu)[0]
    xc = cand_sol(tu)[0]
    vr = ref_sol(tu)[1]
    vc = cand_sol(tu)[1]
    zc_r = rising_zero_crossings(tu, xr)
    zc_c = rising_zero_crossings(tu, xc)
    n_zc = min(len(zc_r), len(zc_c))
    zc_diffs = [float(zc_c[i] - zc_r[i]) for i in range(n_zc)]
    mean_zc = float(np.mean(zc_diffs)) if zc_diffs else 0.0

    # Find interior rapid velocity peaks strictly inside (0.1, dur-0.1) by sign/local extrema
    peaks_r = []
    peaks_c = []
    for half in range(3):  # First 3 interior transitions (avoiding boundary wrap at t=dur)
        lo = int(half * len(tu) / 4)
        hi = int((half + 1) * len(tu) / 4)
        ir = lo + int(np.argmax(np.abs(vr[lo:hi])))
        ic = lo + int(np.argmax(np.abs(vc[lo:hi])))
        peaks_r.append((float(tu[ir]), float(vr[ir])))
        peaks_c.append((float(tu[ic]), float(vc[ic])))
    peak_dt = [float(c[0] - r[0]) for r, c in zip(peaks_r, peaks_c)]
    peak_dv_pct = [float(100.0 * (abs(c[1]) - abs(r[1])) / max(abs(r[1]), 1e-12)) for r, c in zip(peaks_r, peaks_c)]

    # Scan uniform global shift around the peak shifts to find optimal L2-minimizing lag
    t_base = np.linspace(t0 + 0.05, t0 + dur - 0.05, 40_000, dtype=np.float64)
    y_ref_b = ref_sol(t_base)
    def _lag_err(shift: float) -> float:
        return trapz_rel_l2(t_base, cand_sol(t_base + shift), y_ref_b)

    mean_zc_err = _lag_err(mean_zc)
    last_zc_err = _lag_err(zc_diffs[-1]) if zc_diffs else mean_zc_err
    lag_grid = np.linspace(-0.02, 0.02, 81)
    best_idx = int(np.argmin([_lag_err(float(s)) for s in lag_grid]))
    best_shift = float(lag_grid[best_idx])
    best_err = _lag_err(best_shift)

    # Fine-scan around best_shift
    fine_grid = np.linspace(best_shift - 0.001, best_shift + 0.001, 41)
    fine_errs = [_lag_err(float(s)) for s in fine_grid]
    f_best = int(np.argmin(fine_errs))
    opt_shift = float(fine_grid[f_best])
    opt_err = float(fine_errs[f_best])

    # Locally align each of the 3 interior transition windows (no extrapolation past [t0, t0+dur])
    local_errs = []
    for half in range(3):
        s_lo = t0 + max(0.05, half * dur / 4.0)
        s_hi = t0 + min(dur - 0.05, (half + 1) * dur / 4.0)
        th = np.linspace(s_lo, s_hi, 10_000, dtype=np.float64)
        local_errs.append(trapz_rel_l2(th, cand_sol(th + peak_dt[half]), ref_sol(th)))

    # Read Phase 2B previous 32.09% diagnostic if available
    p2b_note = None
    if P2B_JSON.exists():
        p2b = json.loads(P2B_JSON.read_text(encoding="utf-8"))
        p2b_note = p2b.get("bdf_mu100_error_diagnosis", {})

    return {
        "rising_zero_crossing_diffs_s": zc_diffs,
        "mean_zero_crossing_shift_s": mean_zc,
        "individual_peak_time_diffs_s": peak_dt,
        "individual_peak_vel_rel_diffs_pct": peak_dv_pct,
        "unaligned_40k_err": _lag_err(0.0),
        "mean_zc_aligned_40k_err": mean_zc_err,
        "last_zc_aligned_40k_err": last_zc_err,
        "optimal_global_shift_s": opt_shift,
        "optimal_global_shift_40k_err": opt_err,
        "per_jump_locally_aligned_errs": local_errs,
        "per_jump_locally_aligned_max_err": float(max(local_errs)),
        "per_jump_locally_aligned_mean_err": float(np.mean(local_errs)),
        "p2b_historical_ref": p2b_note if isinstance(p2b_note, dict) else None,
    }


def make_plots(fig_dir: Path, records: list[dict[str, Any]], bdf_diag: dict[str, Any]) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 180, "font.size": 8.2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    })
    created: list[str] = []

    def _save(name: str) -> None:
        plt.savefig(fig_dir / name, facecolor="white", bbox_inches="tight")
        plt.close()
        created.append(name)

    # 1. Nested TR refinement relative changes (1x->2x and 2x->4x) across all 48 configs
    fig, ax = plt.subplots(figsize=(10.4, 4.8))
    xs = np.arange(len(records))
    rc12 = [r["rc_1x_to_2x_pct"] for r in records]
    rc24 = [r["rc_2x_to_4x_pct"] for r in records]
    ax.scatter(xs, rc12, s=26, color="#265ba5", label="1× → 2× (%)", alpha=0.85)
    ax.scatter(xs, rc24, s=26, color="#00786d", label="2× → 4× (%)", alpha=0.85)
    ax.axhline(1.0, color="#b54322", ls="--", lw=1.2, label="1% acceptance threshold")
    ax.set_yscale("log")
    ax.set_xlabel("Configuration index (48 configs ordered by μ, tier, solver)")
    ax.set_ylabel("Relative change (%) (log scale)")
    ax.set_title("Strictly Nested Transition-Resolved Refinement: 1×→2× & 2×→4× (All 48 Configs)", fontweight="bold")
    ax.legend(frameon=True)
    _save("01_nested_tr_refinement_changes.png")

    # 2. BDF mu=100 error decomposition (sampling vs global phase vs local alignment)
    labels = ["Hist 300-pt\n(sparse)", "Hist 20k\n(uniform)", "128k trapz\n(uniform)", "TR 8×\n(unaligned)",
              "Mean ZC\naligned (40k)", "Optimal global\nshift (40k)", "Local peak\naligned (mean)"]
    bdf_rec = next(r for r in records if r["mu"] == 100 and r["tol_tier"] == "primary" and r["solver_key"] == "BDF_ana")
    vals = [
        67.20, 33.57, 31.23,
        100.0 * bdf_rec["final_err_est"],
        100.0 * bdf_diag["mean_zc_aligned_40k_err"],
        100.0 * bdf_diag["optimal_global_shift_40k_err"],
        100.0 * bdf_diag["per_jump_locally_aligned_mean_err"],
    ]
    colors = ["#94a3b8", "#64748b", "#265ba5", "#00786d", "#d97706", "#b54322", "#7c3aed"]
    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    bars = ax.bar(np.arange(len(labels)), vals, color=colors, alpha=0.9)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.1, f"{v:.2f}%", ha="center", fontsize=8.0, fontweight="bold")
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.set_ylabel("Relative L2 error estimate (%)")
    ax.set_title("BDF_ana μ=100 Primary: Sampling vs Global Phase Shift vs Local Jump Alignment", fontweight="bold")
    _save("02_bdf_mu100_error_decomposition.png")

    return created


def main(argv: list[str] | None = None) -> int:
    import argparse
    from datetime import datetime, timezone
    ap = argparse.ArgumentParser(description="Experiment 5A Phase 5A nested 1x/2x/4x/8x refinement.")
    ap.add_argument("--p1-summary", type=Path, default=P1_SUMMARY, help="Input Phase 1 summary JSON.")
    ap.add_argument("--orig-json", type=Path, default=ORIG_JSON, help="Input Phase 5A accuracy results JSON.")
    ap.add_argument("--output-dir", type=Path, default=None, help="Isolated output directory (defaults to timestamped runs/ dir).")
    ap.add_argument("--dry-run", action="store_true", help="Report planned scope without writing files or running solves.")
    ap.add_argument("--execute", action="store_true", help="Authorize execution (also requires CONFIRM_EXP5A_PHASE5=1).")
    args = ap.parse_args(argv)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "configs": len(MU_VALUES) * len(TOL_TIERS) * len(SOLVERS), "mults": [1, 2, 4, 8]}, indent=2))
        return 0
    if not args.execute or os.environ.get("CONFIRM_EXP5A_PHASE5") != "1":
        print("BLOCKED: pass --execute with CONFIRM_EXP5A_PHASE5=1 to authorize Phase 5A refinement.")
        return 2
    run_ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = (args.output_dir or (ROOT / "runs" / "exp5a_phase5a_refinement" / run_ts)).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"BLOCKED: output directory is non-empty: {out_dir}")
        return 2
    p1 = json.loads(args.p1_summary.read_text(encoding="utf-8"))
    orig = json.loads(args.orig_json.read_text(encoding="utf-8"))
    orig_by = {r["config_id"]: r for r in orig["records"]}

    out_dir.mkdir(parents=True, exist_ok=True)
    OUT_DIR = out_dir
    records: list[dict[str, Any]] = []
    bdf_mu100_diag: dict[str, Any] = {}

    for mu in MU_VALUES:
        cyc = p1["by_mu"][str(mu)]["cycle_discovery"]
        dur = float(cyc["cycle_t_end"]) - float(cyc["cycle_t_start"])
        y0 = np.asarray(cyc["y0_cycle"], dtype=np.float64)
        vdp = VanDerPol(mu=float(mu))
        sr = solve_ivp(vdp.rhs, (0.0, dur), y0, method="Radau", jac=vdp.jacobian,
                       dense_output=True, rtol=REF_RADAU_RTOL, atol=REF_RADAU_ATOL)
        assert sr.success
        ref_sol = sr.sol

        for tier, (rtol, atol) in TOL_TIERS.items():
            for skey, method, use_ana in SOLVERS:
                wrap = DiagnosticRHSWrapper(vdp.rhs, max_evals=MAX_EVAL_CAP)
                kw: dict[str, Any] = {"method": method, "dense_output": True, "rtol": rtol, "atol": atol}
                if use_ana:
                    kw["jac"] = vdp.jacobian
                try:
                    sol = solve_ivp(wrap, (0.0, dur), y0, **kw)
                    assert sol.success
                except EvaluationCapExceeded:
                    records.append({"config_id": f"p5a_mu{mu}_{tier}_{skey}", "mu": mu, "tol_tier": tier, "solver_key": skey, "status": "FAILED", "converged": False})
                    continue

                act_iv, ult_iv = compute_transition_masks(0.0, dur, ref_sol, sol.sol, vdp, n_base=4_000)
                tg1 = build_nested_transition_grid(0.0, dur, act_iv, ult_iv, mult=1)
                tg2 = build_nested_transition_grid(0.0, dur, act_iv, ult_iv, mult=2)
                tg4 = build_nested_transition_grid(0.0, dur, act_iv, ult_iv, mult=4)
                e1 = trapz_rel_l2(tg1, sol.sol(tg1), ref_sol(tg1))
                e2 = trapz_rel_l2(tg2, sol.sol(tg2), ref_sol(tg2))
                e4 = trapz_rel_l2(tg4, sol.sol(tg4), ref_sol(tg4))
                rc12 = 100.0 * abs(e2 - e1) / max(e2, 1e-12)
                rc24 = 100.0 * abs(e4 - e2) / max(e4, 1e-12)
                conv = bool(rc12 < (CONV_REL_TOL * 100.0) and rc24 < (CONV_REL_TOL * 100.0))

                e8 = None
                rc48 = None
                pts8 = None
                if not conv:
                    tg8 = build_nested_transition_grid(0.0, dur, act_iv, ult_iv, mult=8)
                    e8 = trapz_rel_l2(tg8, sol.sol(tg8), ref_sol(tg8))
                    rc48 = 100.0 * abs(e8 - e4) / max(e8, 1e-12)
                    pts8 = int(len(tg8))
                    conv = bool(rc24 < (CONV_REL_TOL * 100.0) and rc48 < (CONV_REL_TOL * 100.0))

                # Compare 4x nested error vs original Phase 5A unnested 2x & 128k uniform trapz
                cid = f"p5a_mu{mu}_{tier}_{skey}"
                o_rec = orig_by[cid]
                final_err = e8 if e8 is not None else e4
                final_rc = rc48 if rc48 is not None else rc24
                unif_128 = float(o_rec["nested_trapz_rel_l2"]["128000"])
                diff_vs_128_pct = 100.0 * abs(final_err - unif_128) / max(final_err, 1e-12)

                if mu == 100 and tier == "primary" and skey == "BDF_ana":
                    bdf_mu100_diag = phase_align_diagnostics(0.0, dur, ref_sol, sol.sol)

                records.append({
                    "config_id": cid,
                    "mu": mu,
                    "tol_tier": tier,
                    "solver_key": skey,
                    "status": "SUCCESS",
                    "pts_1x": int(len(tg1)),
                    "pts_2x": int(len(tg2)),
                    "pts_4x": int(len(tg4)),
                    "pts_8x": pts8,
                    "active_intervals": int(np.sum(act_iv)),
                    "ultra_intervals": int(np.sum(ult_iv)),
                    "tr_1x": e1,
                    "tr_2x": e2,
                    "tr_4x": e4,
                    "tr_8x": e8,
                    "rc_1x_to_2x_pct": rc12,
                    "rc_2x_to_4x_pct": rc24,
                    "rc_4x_to_8x_pct": rc48,
                    "final_err_est": final_err,
                    "final_rc_pct": final_rc,
                    "uniform_128k_trapz": unif_128,
                    "diff_vs_128k_pct": diff_vs_128_pct,
                    "converged_2_doublings": conv,
                })

    # Reconstruct all 8 (mu, tier) accuracy rankings with gap vs uncertainty check
    rankings = []
    for mu in MU_VALUES:
        for tier in ("primary", "secondary"):
            sub = sorted([r for r in records if r["mu"] == mu and r["tol_tier"] == tier], key=lambda x: x["final_err_est"])
            adj_gaps = []
            for a, b in zip(sub[:-1], sub[1:]):
                gap_pct = 100.0 * abs(b["final_err_est"] - a["final_err_est"]) / max(a["final_err_est"], 1e-12)
                comb_unc_pct = a["final_rc_pct"] + b["final_rc_pct"]
                adj_gaps.append({
                    "pair": f"{a['solver_key']} < {b['solver_key']}",
                    "err_a": a["final_err_est"],
                    "err_b": b["final_err_est"],
                    "gap_pct": gap_pct,
                    "combined_refinement_unc_pct": comb_unc_pct,
                    "gap_exceeds_uncertainty": bool(gap_pct > comb_unc_pct),
                })
            rankings.append({
                "mu": mu,
                "tol_tier": tier,
                "order": [r["solver_key"] for r in sub],
                "adjacent_gaps": adj_gaps,
            })

    summary = {
        "schema_version": "exp5a_phase5a_refinement_4x_v1",
        "config_count": len(records),
        "converged_2_doublings_count": sum(1 for r in records if r["converged_2_doublings"]),
        "used_8x_count": sum(1 for r in records if r.get("pts_8x") is not None),
        "max_rc_1x_to_2x_pct": float(max(r["rc_1x_to_2x_pct"] for r in records)),
        "max_rc_2x_to_4x_pct": float(max(r["rc_2x_to_4x_pct"] for r in records)),
        "bdf_mu100_phase_diagnostics": bdf_mu100_diag,
        "rankings_8_groups": rankings,
        "records": records,
    }
    json_path = OUT_DIR / "phase5a_refinement_4x_results.json"
    j_bytes = (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode("utf-8")
    json_path.write_bytes(j_bytes)
    (OUT_DIR / "checksums.sha256").write_text(f"{hashlib.sha256(j_bytes).hexdigest()}  phase5a_refinement_4x_results.json\n", encoding="utf-8", newline="\n")

    cols = ["config_id", "mu", "tol_tier", "solver_key", "pts_1x", "pts_2x", "pts_4x", "pts_8x",
            "tr_1x", "tr_2x", "tr_4x", "tr_8x", "rc_1x_to_2x_pct", "rc_2x_to_4x_pct", "rc_4x_to_8x_pct",
            "final_err_est", "uniform_128k_trapz", "diff_vs_128k_pct", "converged_2_doublings"]
    with (OUT_DIR / "phase5a_refinement_4x_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in records:
            w.writerow({k: r.get(k) for k in cols})

    figs = make_plots(out_dir / "plots", records, bdf_mu100_diag)
    print(f"[DONE] 48 configs | converged(2 doublings)={summary['converged_2_doublings_count']}/48 | used_8x={summary['used_8x_count']} | max_rc12={summary['max_rc_1x_to_2x_pct']:.4f}% | max_rc24={summary['max_rc_2x_to_4x_pct']:.4f}% | figs={len(figs)}")
    print("\n=== BDF mu=100 PHASE DECOMPOSITION ===")
    for k, v in bdf_mu100_diag.items():
        if k != "p2b_historical_ref":
            print(f"  {k}: {v}")
    print("\n=== RANKINGS & UNCERTAINTY (mu=100 primary RK45 vs DOP853) ===")
    rk100 = next(x for x in rankings if x["mu"] == 100 and x["tol_tier"] == "primary")
    print("  order:", rk100["order"])
    for g in rk100["adjacent_gaps"]:
        print(f"  {g['pair']:24s} gap={g['gap_pct']:7.2f}% unc={g['combined_refinement_unc_pct']:.4f}% exceeds={g['gap_exceeds_uncertainty']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
