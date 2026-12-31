"""Experiment 5A Phase 5 Part B: Untimed Matched-Accuracy Calibration.

- Freezes & checksums frozen_phase5b_protocol.json BEFORE any integration.
- Initial 12-point rtol ladder: 4 mu x 6 solvers x 12 = 288 initial candidates.
- Deterministic bounded bisection (<= 4 attempts per unmatched (mu, solver, target) slot).
- Matches strictly on converged unaligned transition-resolved relative L2 (2 consecutive doublings < 1%).
- Records BOTH dense_output=True NFE AND t_eval=300 (dense_output=False) NFE for DOP853 parity.
- ZERO timed benchmarks, ZERO runtime-based selection, ZERO refitting of frozen Phase 4 estimators.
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
from experiments.stage1_exp5a_phase5a_accuracy import (
    CONV_REL_TOL,
    MAX_EVAL_CAP,
    MU_VALUES,
    P1_SUMMARY,
    REF_RADAU_ATOL,
    REF_RADAU_RTOL,
    SOLVERS,
    trapz_comp_rel_l2,
    trapz_rel_l2,
)
from experiments.stage1_exp5a_phase5a_refinement import (
    build_nested_transition_grid,
    compute_transition_masks,
)
from experiments.stage1_exp5a_runner import DiagnosticRHSWrapper, EvaluationCapExceeded

OUT_DIR = ROOT / "experiments" / "logs" / "exp5a" / "phase5b_calibration"
FIG_DIR = ROOT / "docs" / "figures" / "exp5a_phase5b_calibration"
FROZEN_EST_SHA = ROOT / "experiments" / "logs" / "exp5a" / "phase4_frozen_estimators" / "frozen_phase4_estimators.sha256"

TARGETS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
RTOL_LADDER = (1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 3e-7, 1e-7, 3e-8, 1e-8, 3e-9)
MAX_BISECT_ATTEMPTS = 4
ATOL_FACTOR = 1e-2
PRIM_BAND = 0.10  # ±10%
SEC_BAND = 0.25   # ±25%


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jac_mode_of(method: str, use_ana: bool) -> str:
    return "analytical" if use_ana else ("finite_diff" if method in ("Radau", "BDF") else "none")


def evaluate_candidate(
    mu: int,
    dur: float,
    y0: np.ndarray,
    vdp: VanDerPol,
    ref_sol: Any,
    t_ev_300: np.ndarray,
    skey: str,
    method: str,
    use_ana: bool,
    rtol: float,
    phase: str,
    cand_id: str,
) -> dict[str, Any]:
    atol = rtol * ATOL_FACTOR
    jmode = jac_mode_of(method, use_ana)
    base = {
        "cand_id": cand_id,
        "phase": phase,
        "mu": mu,
        "solver_key": skey,
        "method": method,
        "jac_mode": jmode,
        "rtol": float(rtol),
        "atol": float(atol),
    }

    # 1. Dense-output diagnostic pass for converged accuracy + evaluation cap
    wrap = DiagnosticRHSWrapper(vdp.rhs, max_evals=MAX_EVAL_CAP)
    kw: dict[str, Any] = {"method": method, "dense_output": True, "rtol": rtol, "atol": atol}
    if use_ana:
        kw["jac"] = vdp.jacobian
    try:
        sol = solve_ivp(wrap, (0.0, dur), y0, **kw)
        if not sol.success:
            return {**base, "status": "SOLVER_FAILED", "converged_2_doublings": False, "tr_err": None}
    except EvaluationCapExceeded:
        return {**base, "status": "EVAL_CAP_EXCEEDED", "converged_2_doublings": False, "tr_err": None}

    act_iv, ult_iv = compute_transition_masks(0.0, dur, ref_sol, sol.sol, vdp, n_base=4_000)
    tg1 = build_nested_transition_grid(0.0, dur, act_iv, ult_iv, mult=1)
    tg2 = build_nested_transition_grid(0.0, dur, act_iv, ult_iv, mult=2)
    tg4 = build_nested_transition_grid(0.0, dur, act_iv, ult_iv, mult=4)
    yc1, yr1 = sol.sol(tg1), ref_sol(tg1)
    yc2, yr2 = sol.sol(tg2), ref_sol(tg2)
    yc4, yr4 = sol.sol(tg4), ref_sol(tg4)
    e1 = trapz_rel_l2(tg1, yc1, yr1)
    e2 = trapz_rel_l2(tg2, yc2, yr2)
    e4 = trapz_rel_l2(tg4, yc4, yr4)
    rc12 = 100.0 * abs(e2 - e1) / max(e2, 1e-12)
    rc24 = 100.0 * abs(e4 - e2) / max(e4, 1e-12)
    conv = bool(rc12 < CONV_REL_TOL * 100.0 and rc24 < CONV_REL_TOL * 100.0)
    final_err = e4
    final_rc = rc24
    used_mult = 4
    yc_f, yr_f, tg_f = yc4, yr4, tg4
    if not conv:
        tg8 = build_nested_transition_grid(0.0, dur, act_iv, ult_iv, mult=8)
        yc8, yr8 = sol.sol(tg8), ref_sol(tg8)
        e8 = trapz_rel_l2(tg8, yc8, yr8)
        rc48 = 100.0 * abs(e8 - e4) / max(e8, 1e-12)
        conv = bool(rc24 < CONV_REL_TOL * 100.0 and rc48 < CONV_REL_TOL * 100.0)
        final_err = e8
        final_rc = rc48
        used_mult = 8
        yc_f, yr_f, tg_f = yc8, yr8, tg8

    comp_x = trapz_comp_rel_l2(tg_f, yc_f, yr_f, 0)
    comp_v = trapz_comp_rel_l2(tg_f, yc_f, yr_f, 1)

    # 2. Matching t_eval=300 (dense_output=False) untimed pass for DOP853 NFE parity
    wrap_t = DiagnosticRHSWrapper(vdp.rhs, max_evals=MAX_EVAL_CAP)
    kw_t: dict[str, Any] = {"method": method, "t_eval": t_ev_300, "dense_output": False, "rtol": rtol, "atol": atol}
    if use_ana:
        kw_t["jac"] = vdp.jacobian
    try:
        sol_t = solve_ivp(wrap_t, (0.0, dur), y0, **kw_t)
        teval_ok = bool(sol_t.success)
    except EvaluationCapExceeded:
        sol_t = None
        teval_ok = False

    dense_nfe = int(sol.nfev)
    dense_act = int(wrap.state_vectors_evaluated)
    teval_nfe = int(sol_t.nfev) if (teval_ok and sol_t is not None) else None
    teval_act = int(wrap_t.state_vectors_evaluated) if (teval_ok and sol_t is not None) else None
    teval_hid = (teval_act - teval_nfe) if (teval_act is not None and teval_nfe is not None) else None

    return {
        **base,
        "status": "SUCCESS",
        "tr_err": float(final_err),
        "tr_used_mult": used_mult,
        "tr_rc_final_pct": float(final_rc),
        "rc_1x_to_2x_pct": float(rc12),
        "rc_2x_to_4x_pct": float(rc24),
        "converged_2_doublings": conv,
        "comp_x_rel_l2": float(comp_x),
        "comp_v_rel_l2": float(comp_v),
        "dense_reported_nfev": dense_nfe,
        "dense_actual_state_vecs": dense_act,
        "dense_hidden_fd_evals": int(dense_act - dense_nfe),
        "teval300_ok": teval_ok,
        "teval300_reported_nfev": teval_nfe,
        "teval300_actual_state_vecs": teval_act,
        "teval300_hidden_fd_evals": teval_hid,
        "dense_minus_teval_nfev": (dense_nfe - teval_nfe) if teval_nfe is not None else None,
        "njev": int(getattr(sol_t if teval_ok and sol_t is not None else sol, "njev", 0) or 0),
        "nlu": int(getattr(sol_t if teval_ok and sol_t is not None else sol, "nlu", 0) or 0),
        "accepted_steps": int(len(sol.t) - 1),
        "output_intervals": int(len(t_ev_300) - 1),
    }


def make_plots(fig_dir: Path, all_cands: list[dict[str, Any]], matches_10: list[dict[str, Any]], matches_25: list[dict[str, Any]]) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 180, "font.size": 8.2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    })
    colors = {"RK45": "#d62728", "DOP853": "#ff7f0e", "Radau_ana": "#265ba5", "Radau_fd": "#6baed6", "BDF_ana": "#00786d", "BDF_fd": "#74c476"}
    sol_order = [s[0] for s in SOLVERS]
    ok_cands = [c for c in all_cands if c["status"] == "SUCCESS" and c["converged_2_doublings"]]
    created: list[str] = []

    def _save(name: str) -> None:
        plt.savefig(fig_dir / name, facecolor="white", bbox_inches="tight")
        plt.close()
        created.append(name)

    # 1. Tolerance vs achieved accuracy (4 mu panels)
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6), sharex=True, sharey=True)
    for ax, mu in zip(axes.flat, MU_VALUES):
        for sk in sol_order:
            sub = sorted([c for c in ok_cands if c["mu"] == mu and c["solver_key"] == sk], key=lambda x: x["rtol"])
            if sub:
                ax.plot([c["rtol"] for c in sub], [c["tr_err"] for c in sub], "o-", color=colors[sk], lw=1.4, ms=3.5, label=sk)
        for tgt in TARGETS:
            ax.axhline(tgt, color="#94a3b8", ls=":", lw=0.8)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(f"5A-II μ={mu}")
        ax.legend(fontsize=6.5, frameon=True)
    fig.supxlabel("rtol (atol = 1e-2 × rtol)"); fig.supylabel("Transition-resolved rel L2 error")
    fig.suptitle("Phase 5B Calibration: Tolerance vs Achieved Accuracy", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96)); _save("01_tol_vs_achieved_accuracy.png")

    # 2. NFE (t_eval=300 parity) vs achieved accuracy
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6), sharey=True)
    for ax, mu in zip(axes.flat, MU_VALUES):
        for sk in sol_order:
            sub = sorted([c for c in ok_cands if c["mu"] == mu and c["solver_key"] == sk and c["teval300_reported_nfev"] is not None], key=lambda x: x["tr_err"])
            if sub:
                ax.plot([c["tr_err"] for c in sub], [c["teval300_reported_nfev"] for c in sub], "o-", color=colors[sk], lw=1.4, ms=3.5, label=sk)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis(); ax.set_title(f"5A-II μ={mu}")
        ax.legend(fontsize=6.5, frameon=True)
    fig.supxlabel("Achieved transition-resolved rel L2 (tighter → right)"); fig.supylabel("Reported NFE (t_eval=300, dense_output=False)")
    fig.suptitle("Work–Precision Curves: NFE vs Achieved Accuracy", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96)); _save("02_nfe_vs_achieved_accuracy.png")

    # 3. Target coverage matrix (4 mu x 5 targets -> count out of 6)
    mat10 = np.zeros((len(MU_VALUES), len(TARGETS)), dtype=int)
    mat25 = np.zeros((len(MU_VALUES), len(TARGETS)), dtype=int)
    for m in matches_10:
        mat10[MU_VALUES.index(m["mu"]), TARGETS.index(m["target"])] = m["matched_count"]
    for m in matches_25:
        mat25[MU_VALUES.index(m["mu"]), TARGETS.index(m["target"])] = m["matched_count"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), sharey=True)
    for ax, mat, ttl in zip(axes, (mat10, mat25), ("Primary ±10% Matching", "Secondary ±25% Sensitivity")):
        ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=6, aspect="auto")
        ax.set_xticks(np.arange(len(TARGETS)), [f"{t:.0e}" for t in TARGETS])
        ax.set_yticks(np.arange(len(MU_VALUES)), [f"μ={m}" for m in MU_VALUES])
        for i in range(len(MU_VALUES)):
            for j in range(len(TARGETS)):
                ax.text(j, i, f"{mat[i,j]}/6", ha="center", va="center", fontweight="bold", fontsize=9)
        ax.set_title(ttl); ax.set_xlabel("Target transition-resolved rel L2")
    fig.suptitle("Matched-Accuracy Target Coverage (Out of 6 Solvers)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94)); _save("03_target_coverage_matrix.png")

    # 4. Achieved vs requested target (all ±10% matched slots)
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    ax.plot([8e-7, 1.3e-2], [8e-7, 1.3e-2], "--", color="#444", lw=1.0, label="Exact target")
    for m in matches_10:
        for sk, rec in m["selected"].items():
            ax.scatter(m["target"], rec["tr_err"], c=colors[sk], s=26, alpha=0.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Requested target error"); ax.set_ylabel("Achieved TR error")
    ax.set_title("Achieved vs Requested Accuracy (Primary ±10% Matches)", fontweight="bold")
    _save("04_achieved_vs_requested_accuracy.png")

    # 5. Refinement convergence distribution (final rc%)
    rcs = [c["tr_rc_final_pct"] for c in ok_cands]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.hist(rcs, bins=25, color="#00786d", alpha=0.85, edgecolor="white")
    ax.axvline(1.0, color="#b54322", ls="--", lw=1.2, label="1% acceptance threshold")
    ax.set_xlabel("Final doubling relative change (%)"); ax.set_ylabel("Converged candidate count")
    ax.set_title("Phase 5B Grid-Refinement Stability Indicator (Converged Candidates)", fontweight="bold")
    ax.legend(frameon=True); _save("05_refinement_convergence.png")

    # 6. Solver NFE at matched accuracy (±10% complete groups, up to 6 panels)
    comp10 = [m for m in matches_10 if m["matched_count"] == 6]
    if comp10:
        show = comp10[:6]
        fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.8))
        for ax, m in zip(axes.flat, show):
            ys = [m["selected"][sk]["teval300_reported_nfev"] for sk in sol_order]
            ax.bar(np.arange(6), ys, color=[colors[sk] for sk in sol_order])
            ax.set_xticks(np.arange(6), sol_order, rotation=28, ha="right", fontsize=6.8)
            ax.set_title(f"μ={m['mu']} · T={m['target']:.0e}")
            ax.set_ylabel("NFE (t_eval=300)")
        for ax in axes.flat[len(show):]:
            ax.axis("off")
        fig.suptitle("Reported NFE at Matched Accuracy (Complete ±10% Groups)", fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.95))
    else:
        fig, ax = plt.subplots(figsize=(6, 4)); ax.text(0.5, 0.5, "No complete 6-solver ±10% groups", ha="center"); ax.axis("off")
    _save("06_solver_nfe_at_matched_accuracy.png")

    # 7. Hidden FD evaluations at matched accuracy (complete ±10% groups)
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    if comp10:
        xs = np.arange(len(comp10))
        w = 0.36
        ax.bar(xs - w / 2, [m["selected"]["Radau_fd"]["teval300_hidden_fd_evals"] or 0 for m in comp10], w, color="#6baed6", label="Radau_fd")
        ax.bar(xs + w / 2, [m["selected"]["BDF_fd"]["teval300_hidden_fd_evals"] or 0 for m in comp10], w, color="#74c476", label="BDF_fd")
        ax.set_xticks(xs, [f"μ{m['mu']}\n{m['target']:.0e}" for m in comp10], rotation=35, fontsize=6.6)
        ax.set_ylabel("Hidden FD evaluations (t_eval=300)")
        ax.set_title("Hidden Finite-Difference Evaluations at Matched Accuracy (±10%)", fontweight="bold")
        ax.legend(frameon=True)
    else:
        ax.text(0.5, 0.5, "No complete 6-solver ±10% groups", ha="center"); ax.axis("off")
    _save("07_hidden_fd_at_matched_accuracy.png")

    # 8. Failed / non-converged / status summary
    st_counts: dict[str, int] = {}
    for c in all_cands:
        key = c["status"] if c["status"] != "SUCCESS" else ("SUCCESS_CONV" if c["converged_2_doublings"] else "SUCCESS_NOT_CONV")
        st_counts[key] = st_counts.get(key, 0) + 1
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ks = list(st_counts.keys())
    vs = [st_counts[k] for k in ks]
    bars = ax.bar(np.arange(len(ks)), vs, color=["#00786d" if "CONV" in k and "NOT" not in k else "#b54322" for k in ks])
    for b, v in zip(bars, vs):
        ax.text(b.get_x() + b.get_width() / 2, v + 3, str(v), ha="center", fontweight="bold")
    ax.set_xticks(np.arange(len(ks)), ks)
    ax.set_ylabel("Candidate count")
    ax.set_title("Phase 5B Calibration Candidate Status Summary (Ladder + Bisection)", fontweight="bold")
    _save("08_failed_and_unmatched_summary.png")

    return created


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Experiment 5A Phase 5B untimed calibration.")
    ap.add_argument("--p1-summary", type=Path, default=P1_SUMMARY, help="Input Phase 1 summary JSON.")
    ap.add_argument("--output-dir", type=Path, default=None, help="Isolated output directory (defaults to timestamped runs/ dir).")
    ap.add_argument("--dry-run", action="store_true", help="Report planned scope without writing files or running solves.")
    ap.add_argument("--execute", action="store_true", help="Authorize execution (also requires CONFIRM_EXP5A_PHASE5=1).")
    args = ap.parse_args(argv)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "initial_ladder": len(MU_VALUES) * len(SOLVERS) * len(RTOL_LADDER), "max_bisect": MAX_BISECT_ATTEMPTS}, indent=2))
        return 0
    if not args.execute or os.environ.get("CONFIRM_EXP5A_PHASE5") != "1":
        print("BLOCKED: pass --execute with CONFIRM_EXP5A_PHASE5=1 to authorize Phase 5B calibration.")
        return 2
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = (args.output_dir or (ROOT / "runs" / "exp5a_phase5b_calib" / ts)).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"BLOCKED: output directory is non-empty: {out_dir}")
        return 2
    p1 = json.loads(args.p1_summary.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    OUT_DIR = out_dir

    # Freeze protocol BEFORE running any integration
    proto = {
        "schema_version": "exp5a_phase5b_calib_protocol_v1",
        "created_utc": ts,
        "study": "5A-II shifted two-cycle intervals",
        "mu_values": list(MU_VALUES),
        "solvers": [s[0] for s in SOLVERS],
        "targets": list(TARGETS),
        "rtol_ladder": list(RTOL_LADDER),
        "atol_rule": f"atol = {ATOL_FACTOR} * rtol",
        "initial_candidate_count": len(MU_VALUES) * len(SOLVERS) * len(RTOL_LADDER),
        "max_bisect_attempts": MAX_BISECT_ATTEMPTS,
        "primary_band": f"±{int(PRIM_BAND*100)}%",
        "secondary_band": f"±{int(SEC_BAND*100)}%",
        "max_eval_cap": MAX_EVAL_CAP,
        "matching_metric": "Converged unaligned transition-resolved time-weighted relative L2 (2 consecutive doublings < 1%)",
        "phase1_summary_sha256": sha256_file(P1_SUMMARY),
        "frozen_phase4_estimators_sha256": FROZEN_EST_SHA.read_text(encoding="utf-8").split()[0],
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
    }
    proto_path = OUT_DIR / "frozen_phase5b_protocol.json"
    p_bytes = (json.dumps(proto, indent=2, allow_nan=False) + "\n").encode("utf-8")
    proto_path.write_bytes(p_bytes)
    proto_sha = hashlib.sha256(p_bytes).hexdigest()
    (OUT_DIR / "frozen_phase5b_protocol.sha256").write_text(f"{proto_sha}  frozen_phase5b_protocol.json\n", encoding="utf-8", newline="\n")

    all_cands: list[dict[str, Any]] = []
    non_monotonic_flags: list[dict[str, Any]] = []

    for mu in MU_VALUES:
        cyc = p1["by_mu"][str(mu)]["cycle_discovery"]
        dur = float(cyc["cycle_t_end"]) - float(cyc["cycle_t_start"])
        y0 = np.asarray(cyc["y0_cycle"], dtype=np.float64)
        vdp = VanDerPol(mu=float(mu))
        t_ev_300 = np.linspace(0.0, dur, 300, dtype=np.float64)

        sr = solve_ivp(vdp.rhs, (0.0, dur), y0, method="Radau", jac=vdp.jacobian,
                       dense_output=True, rtol=REF_RADAU_RTOL, atol=REF_RADAU_ATOL)
        assert sr.success
        ref_sol = sr.sol

        for skey, method, use_ana in SOLVERS:
            slot_cands: list[dict[str, Any]] = []
            # 1. Initial 12-point ladder
            for idx, rtol in enumerate(RTOL_LADDER):
                cid = f"p5b_mu{mu}_{skey}_lad{idx:02d}"
                rec = evaluate_candidate(mu, dur, y0, vdp, ref_sol, t_ev_300, skey, method, use_ana, rtol, "ladder", cid)
                slot_cands.append(rec)
                all_cands.append(rec)

            # Check monotonicity on ladder (descending rtol)
            ok_lad = [c for c in slot_cands if c["status"] == "SUCCESS" and c["converged_2_doublings"]]
            for a, b in zip(ok_lad[:-1], ok_lad[1:]):
                if b["tr_err"] > a["tr_err"] * 1.05:
                    non_monotonic_flags.append({"mu": mu, "solver_key": skey, "rtol_hi": a["rtol"], "err_hi": a["tr_err"], "rtol_lo": b["rtol"], "err_lo": b["tr_err"]})

            # 2. Bounded deterministic bisection in log10(rtol) for unmatched targets
            for tgt in TARGETS:
                # Check if already matched within ±10%
                pool = [c for c in slot_cands if c["status"] == "SUCCESS" and c["converged_2_doublings"]]
                if any(abs(c["tr_err"] - tgt) / tgt <= PRIM_BAND for c in pool):
                    continue
                for attempt in range(MAX_BISECT_ATTEMPTS):
                    pool_s = sorted([c for c in slot_cands if c["status"] == "SUCCESS" and c["converged_2_doublings"]], key=lambda x: x["rtol"])
                    # Find tightest bracket crossing tgt
                    brackets = [(a, b) for a, b in zip(pool_s[:-1], pool_s[1:]) if (a["tr_err"] <= tgt <= b["tr_err"]) or (b["tr_err"] <= tgt <= a["tr_err"])]
                    if not brackets:
                        break
                    a, b = min(brackets, key=lambda pr: abs(math.log10(pr[1]["rtol"] / pr[0]["rtol"])))
                    rtol_mid = 10.0 ** (0.5 * (math.log10(a["rtol"]) + math.log10(b["rtol"])))
                    if any(abs(math.log10(c["rtol"] / rtol_mid)) < 1e-4 for c in slot_cands):
                        break
                    cid = f"p5b_mu{mu}_{skey}_T{tgt:.0e}_b{attempt+1}"
                    rec = evaluate_candidate(mu, dur, y0, vdp, ref_sol, t_ev_300, skey, method, use_ana, rtol_mid, "bisection", cid)
                    slot_cands.append(rec)
                    all_cands.append(rec)
                    if rec["status"] == "SUCCESS" and rec["converged_2_doublings"] and abs(rec["tr_err"] - tgt) / tgt <= PRIM_BAND:
                        break
        print(f"[CALIB μ={mu:3d}] done | total cands so far = {len(all_cands)}")

    # Final candidate selection (strictly by |log10(err / target)|, zero runtime leakage!)
    def _build_matches(band: float) -> list[dict[str, Any]]:
        out = []
        for mu in MU_VALUES:
            for tgt in TARGETS:
                selected: dict[str, Any] = {}
                unmatched: dict[str, str] = {}
                for skey, _, _ in SOLVERS:
                    pool = [c for c in all_cands if c["mu"] == mu and c["solver_key"] == skey and c["status"] == "SUCCESS" and c["converged_2_doublings"]]
                    in_band = [c for c in pool if abs(c["tr_err"] - tgt) / tgt <= band]
                    if in_band:
                        best = min(in_band, key=lambda c: abs(math.log10(c["tr_err"] / tgt)))
                        selected[skey] = {
                            "cand_id": best["cand_id"], "rtol": best["rtol"], "atol": best["atol"],
                            "tr_err": best["tr_err"], "rel_dev_pct": 100.0 * (best["tr_err"] - tgt) / tgt,
                            "teval300_reported_nfev": best["teval300_reported_nfev"],
                            "dense_reported_nfev": best["dense_reported_nfev"],
                            "teval300_hidden_fd_evals": best["teval300_hidden_fd_evals"],
                            "njev": best["njev"], "nlu": best["nlu"],
                        }
                    else:
                        if not pool:
                            unmatched[skey] = "NO_CONVERGED_CANDIDATES"
                        elif min(c["tr_err"] for c in pool) > tgt:
                            unmatched[skey] = "BELOW_MIN_ACHIEVED_ERROR"
                        elif max(c["tr_err"] for c in pool) < tgt:
                            unmatched[skey] = "ABOVE_MAX_ACHIEVED_ERROR"
                        else:
                            unmatched[skey] = "UNMATCHED_IN_BISECTION_BUDGET"
                errs = [v["tr_err"] for v in selected.values()]
                out.append({
                    "mu": mu, "target": tgt, "band_pct": int(band * 100),
                    "matched_count": len(selected), "complete_6": len(selected) == 6,
                    "err_ratio_max_min": (max(errs) / min(errs)) if (len(errs) >= 2 and min(errs) > 0) else None,
                    "selected": selected, "unmatched": unmatched,
                })
        return out

    matches_10 = _build_matches(PRIM_BAND)
    matches_25 = _build_matches(SEC_BAND)

    # Method B eligible pool counts (err <= target)
    budget_pool_counts = []
    for mu in MU_VALUES:
        for tgt in TARGETS:
            cnts = {
                sk: sum(1 for c in all_cands if c["mu"] == mu and c["solver_key"] == sk and c["status"] == "SUCCESS" and c["converged_2_doublings"] and c["tr_err"] <= tgt)
                for sk, _, _ in SOLVERS
            }
            budget_pool_counts.append({"mu": mu, "target": tgt, "eligible_by_solver": cnts, "all_6_have_candidate": all(v > 0 for v in cnts.values())})

    summary = {
        "schema_version": "exp5a_phase5b_calibration_v1",
        "protocol_sha256": proto_sha,
        "initial_ladder_count": sum(1 for c in all_cands if c["phase"] == "ladder"),
        "bisection_count": sum(1 for c in all_cands if c["phase"] == "bisection"),
        "total_candidate_count": len(all_cands),
        "non_monotonic_events": non_monotonic_flags,
        "complete_6_primary_10pct": sum(1 for m in matches_10 if m["complete_6"]),
        "complete_6_secondary_25pct": sum(1 for m in matches_25 if m["complete_6"]),
        "complete_6_budget_eligible": sum(1 for b in budget_pool_counts if b["all_6_have_candidate"]),
        "matches_primary_10pct": matches_10,
        "matches_secondary_25pct": matches_25,
        "method_b_budget_pool_counts": budget_pool_counts,
        "candidates": all_cands,
    }
    json_path = OUT_DIR / "phase5b_calibration_results.json"
    j_bytes = (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode("utf-8")
    json_path.write_bytes(j_bytes)
    (OUT_DIR / "checksums.sha256").write_text(f"{hashlib.sha256(j_bytes).hexdigest()}  phase5b_calibration_results.json\n", encoding="utf-8", newline="\n")

    cols = ["cand_id", "phase", "mu", "solver_key", "jac_mode", "rtol", "atol", "status", "tr_err",
            "converged_2_doublings", "tr_rc_final_pct", "comp_x_rel_l2", "comp_v_rel_l2",
            "dense_reported_nfev", "teval300_reported_nfev", "dense_minus_teval_nfev",
            "teval300_hidden_fd_evals", "njev", "nlu", "accepted_steps"]
    with (OUT_DIR / "phase5b_calibration_candidates.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for c in all_cands:
            w.writerow({k: c.get(k) for k in cols})

    figs = make_plots(out_dir / "plots", all_cands, matches_10, matches_25)
    print(f"\n[DONE] ladder={summary['initial_ladder_count']} bisect={summary['bisection_count']} total={summary['total_candidate_count']} figs={len(figs)}")
    print(f"Complete 6-solver groups: ±10%={summary['complete_6_primary_10pct']}/20 | ±25%={summary['complete_6_secondary_25pct']}/20 | budget(err<=T)={summary['complete_6_budget_eligible']}/20")
    print(f"Non-monotonic events: {len(non_monotonic_flags)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
