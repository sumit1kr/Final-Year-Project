"""Experiment 5A Phase 5 Part A: Untimed Numerical Error Convergence & Transition-Resolved Validation.

Strictly UNTIMED diagnostic study on analytical Van der Pol (5A-II shifted two-cycle intervals).
- 4 mu (10, 25, 50, 100) x 6 solvers x 2 tolerance tiers = 48 diagnostic configurations.
- Nested uniform interval sequence: 2k, 4k, 8k, 16k, 32k, 64k, 128k (N+1 endpoint-inclusive points).
- Historical uniform grids preserved separately: 300, 2000, 10000, 20000 points.
- Transition-resolved composite grid refined around rapid transitions of BOTH ref and candidate.
- ZERO matched-accuracy calibration, ZERO timed benchmarks, ZERO neural network training.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import scipy
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.systems import VanDerPol
from experiments.stage1_exp5a_runner import DiagnosticRHSWrapper, EvaluationCapExceeded

P1_SUMMARY = ROOT / "experiments" / "logs" / "exp5a" / "phase1" / "phase1_summary.json"
OUT_BASE = ROOT / "experiments" / "logs" / "exp5a" / "phase5a_accuracy_validation"
FIG_DIR = ROOT / "docs" / "figures" / "exp5a_phase5a_accuracy_validation"

MU_VALUES = (10, 25, 50, 100)
TOL_TIERS = {"primary": (1e-5, 1e-7), "secondary": (1e-7, 1e-9)}
SOLVERS = (
    ("RK45", "RK45", False),
    ("DOP853", "DOP853", False),
    ("Radau_ana", "Radau", True),
    ("Radau_fd", "Radau", False),
    ("BDF_ana", "BDF", True),
    ("BDF_fd", "BDF", False),
)
NESTED_INTERVALS = (2_000, 4_000, 8_000, 16_000, 32_000, 64_000, 128_000)
HIST_POINTS = (300, 2_000, 10_000, 20_000)
MAX_EVAL_CAP = 500_000
REF_RADAU_RTOL, REF_RADAU_ATOL = 1e-13, 1e-15
REF_DOP_RTOL, REF_DOP_ATOL = 1e-12, 1e-14
CONV_REL_TOL = 0.01  # < 1% across two consecutive doublings
REF_AGREE_TOL = 1e-9


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    nb = float(np.linalg.norm(b))
    return float(np.linalg.norm(a - b) / nb) if nb > 0 else float(np.linalg.norm(a - b))


def trapz_rel_l2(t: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    num = float(np.trapezoid(np.sum((a - b) ** 2, axis=0), t))
    den = float(np.trapezoid(np.sum(b ** 2, axis=0), t))
    return float(math.sqrt(max(num, 0.0) / max(den, 1e-30)))


def trapz_comp_rel_l2(t: np.ndarray, a: np.ndarray, b: np.ndarray, idx: int) -> float:
    num = float(np.trapezoid((a[idx] - b[idx]) ** 2, t))
    den = float(np.trapezoid(b[idx] ** 2, t))
    return float(math.sqrt(max(num, 0.0) / max(den, 1e-30)))


def build_transition_grid(
    t0: float,
    t1: float,
    ref_sol: Any,
    cand_sol: Any,
    vdp: VanDerPol,
    base_intervals: int = 8_000,
    mult: int = 1,
) -> np.ndarray:
    """Build nonuniform composite grid refined around rapid transitions of BOTH ref and candidate."""
    dur = t1 - t0
    n_base = base_intervals * mult
    tb = np.linspace(t0, t1, n_base + 1, dtype=np.float64)
    yr = ref_sol(tb)
    yc = cand_sol(tb)
    vr = np.abs(yr[1])
    vc = np.abs(yc[1])
    ar = np.abs(vdp.rhs(0.0, yr)[1])
    ac = np.abs(vdp.rhs(0.0, yc)[1])
    # Rapid transition indicator: high |velocity| OR high |acceleration|
    peak_vr = max(float(np.max(vr)), 1e-12)
    peak_ar = max(float(np.max(ar)), 1e-12)
    active = (vr > 0.10 * peak_vr) | (vc > 0.10 * peak_vr) | (ar > 0.05 * peak_ar) | (ac > 0.05 * peak_ar)
    ultra = (vr > 0.50 * peak_vr) | (vc > 0.50 * peak_vr) | (ar > 0.25 * peak_ar) | (ac > 0.25 * peak_ar)

    # Pad active mask by ~0.2% of duration so jump onset/tails are resolved
    pad = max(2, int(round(0.002 * n_base)))
    kernel = np.ones(2 * pad + 1, dtype=np.int32)
    active_pad = np.convolve(active.astype(np.int32), kernel, mode="same") > 0
    ultra_pad = np.convolve(ultra.astype(np.int32), np.ones(5, dtype=np.int32), mode="same") > 0

    segs = [tb]
    sub_act = 8 * mult
    sub_ult = 24 * mult
    for i in range(n_base):
        if ultra_pad[i] or ultra_pad[i + 1]:
            segs.append(np.linspace(tb[i], tb[i + 1], sub_ult + 1, dtype=np.float64))
        elif active_pad[i] or active_pad[i + 1]:
            segs.append(np.linspace(tb[i], tb[i + 1], sub_act + 1, dtype=np.float64))
    return np.unique(np.concatenate(segs))


def rising_zero_crossings(t: np.ndarray, x: np.ndarray) -> list[float]:
    out = []
    for i in range(len(t) - 1):
        if x[i] <= 0.0 and x[i + 1] > 0.0:
            frac = -x[i] / (x[i + 1] - x[i])
            out.append(float(t[i] + frac * (t[i + 1] - t[i])))
    return out


def check_two_consecutive_doublings(errs: list[float]) -> tuple[bool, list[float | None]]:
    """Return (converged, rel_changes_pct) where converged requires <1% on last 2 consecutive doublings."""
    rcs: list[float | None] = []
    for a, b in zip(errs[:-1], errs[1:]):
        if b > 1e-12:
            rcs.append(100.0 * abs(b - a) / b)
        else:
            rcs.append(0.0 if abs(b - a) <= 1e-12 else None)
    ok = len(rcs) >= 2 and all(rc is not None and rc < (CONV_REL_TOL * 100.0) for rc in rcs[-2:])
    return bool(ok), rcs


def make_plots(fig_dir: Path, records: list[dict[str, Any]], ref_sols: dict[int, Any], cand_sols_100: dict[str, Any]) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 180, "font.size": 8.2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    })
    colors = {"RK45": "#d62728", "DOP853": "#ff7f0e", "Radau_ana": "#265ba5", "Radau_fd": "#6baed6", "BDF_ana": "#00786d", "BDF_fd": "#74c476"}
    created: list[str] = []

    def _save(name: str) -> None:
        plt.savefig(fig_dir / name, facecolor="white", bbox_inches="tight")
        plt.close()
        created.append(name)

    # 1. Grid size vs measured time-weighted relative L2 (mu=50, 100)
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6), sharex=True)
    for ax, (mu, tier) in zip(axes.flat, [(50, "primary"), (50, "secondary"), (100, "primary"), (100, "secondary")]):
        for sk in ("RK45", "DOP853", "Radau_ana", "BDF_ana"):
            r = next(x for x in records if x["mu"] == mu and x["tol_tier"] == tier and x["solver_key"] == sk)
            ax.plot(NESTED_INTERVALS, [r["nested_trapz_rel_l2"][str(n)] for n in NESTED_INTERVALS], "o-", color=colors[sk], lw=1.6, label=sk)
            ax.axhline(r["trans_1x_trapz_rel_l2"], color=colors[sk], ls=":", lw=1.0, alpha=0.7)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks(NESTED_INTERVALS, [f"{n//1000}k" for n in NESTED_INTERVALS])
        ax.set_title(f"5A-II μ={mu} · {tier}")
        ax.set_ylabel("Time-weighted rel L2")
        ax.legend(fontsize=6.8, frameon=True)
    fig.supxlabel("Nested uniform intervals N (N+1 endpoint-inclusive points); dotted = transition-resolved")
    fig.suptitle("Phase 5A: Nested Uniform Grid Convergence vs Transition-Resolved Error", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save("01_grid_size_vs_error.png")

    # 2. Relative changes (%) between consecutive doublings (mu=100)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5), sharey=True)
    pairs_lbl = [f"{a//1000}k→{b//1000}k" for a, b in zip(NESTED_INTERVALS[:-1], NESTED_INTERVALS[1:])]
    xs = np.arange(len(pairs_lbl))
    for ax, tier in zip(axes, ("primary", "secondary")):
        for sk in ("RK45", "DOP853", "Radau_ana", "BDF_ana"):
            r = next(x for x in records if x["mu"] == 100 and x["tol_tier"] == tier and x["solver_key"] == sk)
            ys = [v if v is not None else 0.0 for v in r["trapz_doubling_rel_changes_pct"]]
            ax.plot(xs, ys, "o-", color=colors[sk], lw=1.7, label=sk)
        ax.axhline(1.0, color="black", ls="--", lw=1.1, label="1% criterion")
        ax.set_xticks(xs, pairs_lbl, rotation=25)
        ax.set_yscale("log")
        ax.set_title(f"μ=100 · {tier}")
        ax.legend(fontsize=7.0, frameon=True)
    axes[0].set_ylabel("Relative change |e(2N)−e(N)| / e(2N) (%)")
    fig.suptitle("Consecutive Grid-Doubling Relative Changes (Time-Weighted Rel L2)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save("02_refinement_relative_changes.png")

    # 3. Historical 300-pt vs 128k uniform vs transition-resolved (mu=100 primary & secondary)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), sharey=True)
    sol_order = [s[0] for s in SOLVERS]
    sx = np.arange(len(sol_order))
    w = 0.25
    for ax, tier in zip(axes, ("primary", "secondary")):
        sub = {x["solver_key"]: x for x in records if x["mu"] == 100 and x["tol_tier"] == tier}
        ax.bar(sx - w, [sub[s]["hist_rel_l2"]["300"] for s in sol_order], w, color="#94a3b8", label="Hist 300-pt")
        ax.bar(sx, [sub[s]["nested_trapz_rel_l2"]["128000"] for s in sol_order], w, color="#265ba5", label="128k trapz")
        ax.bar(sx + w, [sub[s]["trans_2x_trapz_rel_l2"] for s in sol_order], w, color="#00786d", label="Trans-resolved 2×")
        ax.set_yscale("log")
        ax.set_xticks(sx, sol_order, rotation=25, ha="right")
        ax.set_title(f"5A-II μ=100 · {tier}")
        ax.legend(fontsize=7.2, frameon=True)
    axes[0].set_ylabel("Relative L2 error (log scale)")
    fig.suptitle("Historical 300-pt vs 128k Uniform vs Transition-Resolved Error (μ=100)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save("03_uniform_vs_transition_resolved.png")

    # 4. mu=100 rapid-transition zoom (velocity peak)
    r_100 = ref_sols[100]
    t0, t1 = float(r_100.t_min), float(r_100.t_max)
    tc = np.linspace(t0, t1, 50_000)
    yc_r = r_100(tc)
    peak_idx = int(np.argmax(np.abs(yc_r[1])))
    t_peak = float(tc[peak_idx])
    tz = np.linspace(max(t0, t_peak - 0.5), min(t1, t_peak + 0.5), 4000)
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    ax.plot(tz, r_100(tz)[1], color="black", lw=2.0, label="Radau ref (1e-13/1e-15)")
    for sk, ls in [("Radau_ana", "--"), ("BDF_ana", "-."), ("DOP853", ":")]:
        if sk in cand_sols_100:
            ax.plot(tz, cand_sols_100[sk](tz)[1], color=colors[sk], ls=ls, lw=1.7, label=f"{sk} (primary)")
    ax.set_xlabel("Time (shifted s)")
    ax.set_ylabel("Velocity y₁ = dx/dt")
    ax.set_title(f"5A-II μ=100 Rapid-Transition Zoom Around Peak Velocity (t ≈ {t_peak:.2f})", fontweight="bold")
    ax.legend(frameon=True)
    _save("04_mu100_rapid_transition_zoom.png")

    # 5. BDF vs Radau error concentration across cycle (mu=100 primary)
    t_ev = np.linspace(t0, t1, 20_000)
    yr_e = r_100(t_ev)
    fig, ax = plt.subplots(figsize=(10.2, 4.4))
    for sk in ("BDF_ana", "Radau_ana"):
        if sk in cand_sols_100:
            err_n = np.linalg.norm(cand_sols_100[sk](t_ev) - yr_e, axis=0)
            ax.plot((t_ev - t0) / (t1 - t0), np.maximum(err_n, 1e-14), color=colors[sk], lw=1.2, label=f"{sk} (primary)")
    ax.set_yscale("log")
    ax.set_xlabel("Normalized two-cycle time (0 → 1)")
    ax.set_ylabel("Pointwise ||y − y_ref||₂ (log scale)")
    ax.set_title("Error Concentration Along 5A-II μ=100 Two-Cycle Trajectory (Primary Tier)", fontweight="bold")
    ax.legend(frameon=True)
    _save("05_bdf_vs_radau_error_concentration.png")

    # 6. Component-wise accuracy (x vs velocity) at mu=100
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5), sharey=True)
    cw = 0.35
    for ax, tier in zip(axes, ("primary", "secondary")):
        sub = {x["solver_key"]: x for x in records if x["mu"] == 100 and x["tol_tier"] == tier}
        ax.bar(sx - cw / 2, [sub[s]["trans_2x_comp_x_rel_l2"] for s in sol_order], cw, color="#265ba5", label="Position x")
        ax.bar(sx + cw / 2, [sub[s]["trans_2x_comp_v_rel_l2"] for s in sol_order], cw, color="#b54322", label="Velocity v")
        ax.set_yscale("log")
        ax.set_xticks(sx, sol_order, rotation=25, ha="right")
        ax.set_title(f"μ=100 · {tier} (Transition-Resolved 2×)")
        ax.legend(fontsize=7.2, frameon=True)
    axes[0].set_ylabel("Component-wise relative L2 error")
    fig.suptitle("Component-Wise Accuracy (Position vs Velocity) at μ=100", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save("06_component_wise_accuracy.png")

    # 7. Convergence acceptance matrix (48 configs x 3 metrics)
    mat = np.zeros((len(records), 3), dtype=np.float64)
    lbls = []
    for i, r in enumerate(records):
        mat[i, 0] = 1.0 if r["unif_converged"] else 0.0
        mat[i, 1] = 1.0 if r["trapz_converged"] else 0.0
        mat[i, 2] = 1.0 if r["trans_converged"] else 0.0
        lbls.append(f"μ{r['mu']} {r['tol_tier'][:3]} {r['solver_key']}")
    fig, ax = plt.subplots(figsize=(6.8, 12.2))
    im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=0.0, vmax=1.0)
    ax.set_xticks([0, 1, 2], ["Uniform L2\n(2× < 1%)", "Trapz L2\n(2× < 1%)", "Trans-Resolved\n(2× vs 1× < 1%)"])
    ax.set_yticks(np.arange(len(lbls)), lbls, fontsize=6.4)
    for i in range(len(lbls)):
        for j in range(3):
            ax.text(j, i, "OK" if mat[i, j] > 0.5 else "NO", ha="center", va="center", fontsize=6.0, fontweight="bold")
    ax.set_title("Phase 5A Convergence Acceptance Matrix (48 Configs)", fontweight="bold")
    fig.tight_layout()
    _save("07_convergence_acceptance_matrix.png")

    return created


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Experiment 5A Phase 5A untimed accuracy validation.")
    ap.add_argument("--p1-summary", type=Path, default=P1_SUMMARY, help="Input Phase 1 summary JSON.")
    ap.add_argument("--output-dir", type=Path, default=None, help="Isolated output directory (defaults to timestamped runs/ dir).")
    ap.add_argument("--dry-run", action="store_true", help="Report planned scope without writing files or running solves.")
    ap.add_argument("--execute", action="store_true", help="Authorize execution (also requires CONFIRM_EXP5A_PHASE5=1).")
    args = ap.parse_args(argv)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "configs": len(MU_VALUES) * len(TOL_TIERS) * len(SOLVERS), "nested_intervals": list(NESTED_INTERVALS)}, indent=2))
        return 0
    if not args.execute or os.environ.get("CONFIRM_EXP5A_PHASE5") != "1":
        print("BLOCKED: pass --execute with CONFIRM_EXP5A_PHASE5=1 to authorize Phase 5A execution.")
        return 2
    run_ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_base = (args.output_dir or (ROOT / "runs" / "exp5a_phase5a" / run_ts)).resolve()
    if out_base.exists() and any(out_base.iterdir()):
        print(f"BLOCKED: output directory is non-empty: {out_base}")
        return 2
    p1 = json.loads(args.p1_summary.read_text(encoding="utf-8"))
    out_base.mkdir(parents=True, exist_ok=True)
    OUT_BASE = out_base

    # Freeze protocol BEFORE running any scientific integration
    proto = {
        "schema_version": "exp5a_phase5a_protocol_v1",
        "created_utc": run_ts,
        "study": "5A-II shifted two-cycle intervals",
        "mu_values": list(MU_VALUES),
        "tol_tiers": {k: list(v) for k, v in TOL_TIERS.items()},
        "solvers": [s[0] for s in SOLVERS],
        "config_count": len(MU_VALUES) * len(TOL_TIERS) * len(SOLVERS),
        "nested_intervals": list(NESTED_INTERVALS),
        "historical_points": list(HIST_POINTS),
        "ref_radau_tol": [REF_RADAU_RTOL, REF_RADAU_ATOL],
        "ref_dop853_tol": [REF_DOP_RTOL, REF_DOP_ATOL],
        "ref_agree_tol": REF_AGREE_TOL,
        "convergence_criterion": "Relative change < 1.0% across two consecutive exact doublings",
        "max_eval_cap": MAX_EVAL_CAP,
        "phase1_summary_sha256": sha256_file(P1_SUMMARY),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
    }
    proto_path = OUT_BASE / "frozen_phase5a_protocol.json"
    proto_bytes = (json.dumps(proto, indent=2, allow_nan=False) + "\n").encode("utf-8")
    proto_path.write_bytes(proto_bytes)
    proto_sha = hashlib.sha256(proto_bytes).hexdigest()
    (OUT_BASE / "frozen_phase5a_protocol.sha256").write_text(f"{proto_sha}  frozen_phase5a_protocol.json\n", encoding="utf-8", newline="\n")

    # STEP 4: Reference validation (Radau vs independent DOP853)
    ref_results: dict[str, Any] = {}
    ref_sols: dict[int, Any] = {}
    for mu in MU_VALUES:
        cyc = p1["by_mu"][str(mu)]["cycle_discovery"]
        t_start, t_end = float(cyc["cycle_t_start"]), float(cyc["cycle_t_end"])
        dur = t_end - t_start
        y0 = np.asarray(cyc["y0_cycle"], dtype=np.float64)
        vdp = VanDerPol(mu=float(mu))

        sr = solve_ivp(vdp.rhs, (0.0, dur), y0, method="Radau", jac=vdp.jacobian,
                       dense_output=True, rtol=REF_RADAU_RTOL, atol=REF_RADAU_ATOL)
        sd = solve_ivp(vdp.rhs, (0.0, dur), y0, method="DOP853",
                       dense_output=True, rtol=REF_DOP_RTOL, atol=REF_DOP_ATOL)
        assert sr.success and sd.success
        ref_sols[mu] = sr.sol

        tu = np.linspace(0.0, dur, 128_001, dtype=np.float64)
        tt = build_transition_grid(0.0, dur, sr.sol, sd.sol, vdp, base_intervals=4_000, mult=1)
        u_err = trapz_rel_l2(tu, sd.sol(tu), sr.sol(tu))
        t_err = trapz_rel_l2(tt, sd.sol(tt), sr.sol(tt))
        passed = bool(u_err < REF_AGREE_TOL and t_err < REF_AGREE_TOL)
        ref_results[str(mu)] = {
            "mu": mu,
            "duration": dur,
            "y0": y0.tolist(),
            "radau_nfev": int(sr.nfev),
            "dop853_nfev": int(sd.nfev),
            "uniform_128k_trapz_rel_l2": u_err,
            "trans_trapz_rel_l2": t_err,
            "trans_grid_points": int(len(tt)),
            "status": "VALIDATED" if passed else "PROVISIONAL",
        }
        print(f"[REF μ={mu:3d}] uniform_128k={u_err:.2e} trans={t_err:.2e} ({len(tt)} pts) -> {ref_results[str(mu)]['status']}")

    # STEP 5 & 6: 48 diagnostic configurations (untimed, dense_output reused across all grids)
    records: list[dict[str, Any]] = []
    cand_sols_100_primary: dict[str, Any] = {}
    for mu in MU_VALUES:
        rr = ref_results[str(mu)]
        dur = float(rr["duration"])
        y0 = np.asarray(rr["y0"], dtype=np.float64)
        vdp = VanDerPol(mu=float(mu))
        ref_sol = ref_sols[mu]

        # Precompute reference evaluations on uniform & historical grids once
        hist_grids = {m: np.linspace(0.0, dur, m, dtype=np.float64) for m in HIST_POINTS}
        hist_refs = {m: ref_sol(g) for m, g in hist_grids.items()}
        nest_grids = {n: np.linspace(0.0, dur, n + 1, dtype=np.float64) for n in NESTED_INTERVALS}
        nest_refs = {n: ref_sol(g) for n, g in nest_grids.items()}

        t_ref_128 = nest_grids[128_000]
        y_ref_128 = nest_refs[128_000]
        ref_cross = rising_zero_crossings(t_ref_128, y_ref_128[0])
        ref_peak_v = float(np.max(np.abs(y_ref_128[1])))

        for tier, (rtol, atol) in TOL_TIERS.items():
            for skey, method, use_ana in SOLVERS:
                wrap = DiagnosticRHSWrapper(vdp.rhs, max_evals=MAX_EVAL_CAP)
                kw: dict[str, Any] = {"method": method, "dense_output": True, "rtol": rtol, "atol": atol}
                if use_ana:
                    kw["jac"] = vdp.jacobian
                try:
                    sol = solve_ivp(wrap, (0.0, dur), y0, **kw)
                    ok = bool(sol.success)
                except EvaluationCapExceeded:
                    sol = None
                    ok = False

                if not ok or sol is None:
                    records.append({
                        "config_id": f"p5a_mu{mu}_{tier}_{skey}",
                        "mu": mu, "tol_tier": tier, "solver_key": skey, "status": "FAILED",
                        "unif_converged": False, "trapz_converged": False, "trans_converged": False,
                    })
                    continue

                if mu == 100 and tier == "primary":
                    cand_sols_100_primary[skey] = sol.sol

                # Historical uniform grids
                hist_rel = {str(m): rel_l2(sol.sol(hist_grids[m]), hist_refs[m]) for m in HIST_POINTS}

                # Nested exact-doubling uniform grids (reuse SAME dense interpolant)
                n_unif: dict[str, float] = {}
                n_trapz: dict[str, float] = {}
                unif_list, trapz_list = [], []
                for n in NESTED_INTERVALS:
                    yc = sol.sol(nest_grids[n])
                    ue = rel_l2(yc, nest_refs[n])
                    te = trapz_rel_l2(nest_grids[n], yc, nest_refs[n])
                    n_unif[str(n)] = ue
                    n_trapz[str(n)] = te
                    unif_list.append(ue)
                    trapz_list.append(te)

                u_conv, u_rcs = check_two_consecutive_doublings(unif_list)
                t_conv, t_rcs = check_two_consecutive_doublings(trapz_list)

                # Transition-resolved 1x & 2x composite grids (refine around BOTH ref & cand)
                tg1 = build_transition_grid(0.0, dur, ref_sol, sol.sol, vdp, base_intervals=4_000, mult=1)
                tg2 = build_transition_grid(0.0, dur, ref_sol, sol.sol, vdp, base_intervals=4_000, mult=2)
                yr1, yc1 = ref_sol(tg1), sol.sol(tg1)
                yr2, yc2 = ref_sol(tg2), sol.sol(tg2)
                tr1_err = trapz_rel_l2(tg1, yc1, yr1)
                tr2_err = trapz_rel_l2(tg2, yc2, yr2)
                tr_rc = (100.0 * abs(tr2_err - tr1_err) / tr2_err) if tr2_err > 1e-12 else 0.0
                tr_conv = bool(tr_rc < (CONV_REL_TOL * 100.0))

                comp_x = trapz_comp_rel_l2(tg2, yc2, yr2, 0)
                comp_v = trapz_comp_rel_l2(tg2, yc2, yr2, 1)
                max_abs = float(np.max(np.abs(yc2 - yr2)))
                cand_peak_v = float(np.max(np.abs(yc2[1])))
                peak_v_err_pct = 100.0 * abs(cand_peak_v - ref_peak_v) / max(ref_peak_v, 1e-12)

                # Zero-crossing timing & diagnostic phase-aligned error
                cand_cross = rising_zero_crossings(t_ref_128, sol.sol(t_ref_128)[0])
                n_cc = min(len(ref_cross), len(cand_cross))
                zc_shift = float(np.mean([cand_cross[i] - ref_cross[i] for i in range(n_cc)])) if n_cc else 0.0
                zc_max_abs = float(np.max([abs(cand_cross[i] - ref_cross[i]) for i in range(n_cc)])) if n_cc else 0.0

                t_lo = max(0.0, -zc_shift)
                t_hi = min(dur, dur - zc_shift)
                if t_hi > t_lo + 1e-6:
                    ta = np.linspace(t_lo, t_hi, 20_000, dtype=np.float64)
                    pa_err = trapz_rel_l2(ta, sol.sol(ta + zc_shift), ref_sol(ta))
                else:
                    pa_err = tr2_err

                records.append({
                    "config_id": f"p5a_mu{mu}_{tier}_{skey}",
                    "mu": mu, "tol_tier": tier, "solver_key": skey, "status": "SUCCESS",
                    "reported_nfev": int(sol.nfev),
                    "actual_state_vectors_evaluated": int(wrap.state_vectors_evaluated),
                    "njev": int(getattr(sol, "njev", 0) or 0),
                    "nlu": int(getattr(sol, "nlu", 0) or 0),
                    "hist_rel_l2": hist_rel,
                    "nested_unif_rel_l2": n_unif,
                    "nested_trapz_rel_l2": n_trapz,
                    "unif_doubling_rel_changes_pct": u_rcs,
                    "trapz_doubling_rel_changes_pct": t_rcs,
                    "unif_converged": u_conv,
                    "trapz_converged": t_conv,
                    "trans_1x_points": int(len(tg1)),
                    "trans_2x_points": int(len(tg2)),
                    "trans_1x_trapz_rel_l2": tr1_err,
                    "trans_2x_trapz_rel_l2": tr2_err,
                    "trans_rel_change_pct": tr_rc,
                    "trans_converged": tr_conv,
                    "trans_2x_comp_x_rel_l2": comp_x,
                    "trans_2x_comp_v_rel_l2": comp_v,
                    "max_abs_err": max_abs,
                    "peak_v_rel_err_pct": peak_v_err_pct,
                    "zero_cross_mean_shift": zc_shift,
                    "zero_cross_max_abs_diff": zc_max_abs,
                    "phase_aligned_20k_rel_l2": pa_err,
                })

    # Save strict JSON & concise CSV
    json_path = OUT_BASE / "phase5a_accuracy_results.json"
    payload = {
        "schema_version": "exp5a_phase5a_accuracy_v1",
        "protocol_sha256": proto_sha,
        "config_count": len(records),
        "reference_validation": ref_results,
        "records": records,
    }
    json_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    csv_cols = [
        "config_id", "mu", "tol_tier", "solver_key", "status", "reported_nfev",
        "hist_300", "hist_20k", "unif_128k", "trapz_128k", "trans_1x", "trans_2x",
        "trans_rc_pct", "comp_x", "comp_v", "peak_v_err_pct", "zc_max_abs",
        "phase_aligned_20k", "unif_converged", "trapz_converged", "trans_converged",
    ]
    csv_path = OUT_BASE / "phase5a_accuracy_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for r in records:
            if r["status"] != "SUCCESS":
                continue
            w.writerow({
                "config_id": r["config_id"], "mu": r["mu"], "tol_tier": r["tol_tier"],
                "solver_key": r["solver_key"], "status": r["status"], "reported_nfev": r["reported_nfev"],
                "hist_300": r["hist_rel_l2"]["300"], "hist_20k": r["hist_rel_l2"]["20000"],
                "unif_128k": r["nested_unif_rel_l2"]["128000"], "trapz_128k": r["nested_trapz_rel_l2"]["128000"],
                "trans_1x": r["trans_1x_trapz_rel_l2"], "trans_2x": r["trans_2x_trapz_rel_l2"],
                "trans_rc_pct": r["trans_rel_change_pct"], "comp_x": r["trans_2x_comp_x_rel_l2"],
                "comp_v": r["trans_2x_comp_v_rel_l2"], "peak_v_err_pct": r["peak_v_rel_err_pct"],
                "zc_max_abs": r["zero_cross_max_abs_diff"], "phase_aligned_20k": r["phase_aligned_20k_rel_l2"],
                "unif_converged": r["unif_converged"], "trapz_converged": r["trapz_converged"],
                "trans_converged": r["trans_converged"],
            })

    figs = make_plots(out_base / "plots", records, ref_sols, cand_sols_100_primary)
    u_ok = sum(1 for r in records if r["unif_converged"])
    t_ok = sum(1 for r in records if r["trapz_converged"])
    tr_ok = sum(1 for r in records if r["trans_converged"])
    print(f"\n[DONE] 48 configs analyzed | unif_conv={u_ok}/48 | trapz_conv={t_ok}/48 | trans_conv={tr_ok}/48 | figs={len(figs)}")
    print(f"Saved: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
