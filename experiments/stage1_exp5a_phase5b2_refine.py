"""Experiment 5A Phase 5 Part B2: Bounded Deterministic Post-Calibration Refinement.

PRESERVES original Phase 5B evidence (576 candidates) completely untouched.
All outputs are written separately under:
  experiments/logs/exp5a/phase5b2_refinement/
  docs/figures/exp5a_phase5b2_refinement/

Clearly labelled as post-calibration refinement motivated by the 0/20 original ±10% coverage.
- Up to 12 additional unique evaluations per unmatched IN-RANGE (mu, solver, target) slot.
- Considers ALL valid brackets when errors are non-monotonic; deterministic prioritization.
- Verifies dense_output=True vs t_eval=300 trajectory parity at identical 300 output states.
- Re-optimizes BDF mu=100 global shift on 1x/2x/4x/8x TR quadrature (marks PROVISIONAL if >=1%).
- Prepares separate Method A (±10%), Method A sens (±25%), and Method B (err<=T) manifests.
- Checks overlap with Phase 3 training configs for frozen Phase 4 Models A–E (no refitting).
- ZERO timed benchmarks, ZERO runtime screening, ZERO estimator refits.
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
from experiments.stage1_exp5a_phase5b_calibrate import (
    ATOL_FACTOR,
    PRIM_BAND,
    SEC_BAND,
    TARGETS,
    jac_mode_of,
)
from experiments.stage1_exp5a_runner import DiagnosticRHSWrapper, EvaluationCapExceeded

ORIG_B_JSON = ROOT / "experiments" / "logs" / "exp5a" / "phase5b_calibration" / "phase5b_calibration_results.json"
P3_JSON = ROOT / "experiments" / "logs" / "exp5a" / "phase3_full" / "exp5a_full_168_results.json"
FROZEN_EST_JSON = ROOT / "experiments" / "logs" / "exp5a" / "phase4_frozen_estimators" / "frozen_phase4_estimators.json"
FROZEN_EST_SHA = ROOT / "experiments" / "logs" / "exp5a" / "phase4_frozen_estimators" / "frozen_phase4_estimators.sha256"

OUT_DIR = ROOT / "experiments" / "logs" / "exp5a" / "phase5b2_refinement"
FIG_DIR = ROOT / "docs" / "figures" / "exp5a_phase5b2_refinement"

MAX_NEW_PER_SLOT = 12
GLOBAL_NEW_BUDGET = 400
RTOL_MIN_BOUND = 1e-9
RTOL_MAX_BOUND = 1e-3


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate_b2_candidate(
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
    cand_id: str,
    target_hint: float,
) -> dict[str, Any]:
    atol = rtol * ATOL_FACTOR
    jmode = jac_mode_of(method, use_ana)
    base = {
        "cand_id": cand_id, "phase": "b2_refinement", "target_hint": float(target_hint),
        "mu": mu, "solver_key": skey, "method": method, "jac_mode": jmode,
        "rtol": float(rtol), "atol": float(atol),
    }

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
    final_err, final_rc, used_mult = e4, rc24, 4
    yc_f, yr_f, tg_f = yc4, yr4, tg4
    if not conv:
        tg8 = build_nested_transition_grid(0.0, dur, act_iv, ult_iv, mult=8)
        yc8, yr8 = sol.sol(tg8), ref_sol(tg8)
        e8 = trapz_rel_l2(tg8, yc8, yr8)
        rc48 = 100.0 * abs(e8 - e4) / max(e8, 1e-12)
        conv = bool(rc24 < CONV_REL_TOL * 100.0 and rc48 < CONV_REL_TOL * 100.0)
        final_err, final_rc, used_mult = e8, rc48, 8
        yc_f, yr_f, tg_f = yc8, yr8, tg8

    # Matching t_eval=300 (dense_output=False) pass + trajectory parity check
    wrap_t = DiagnosticRHSWrapper(vdp.rhs, max_evals=MAX_EVAL_CAP)
    kw_t: dict[str, Any] = {"method": method, "t_eval": t_ev_300, "dense_output": False, "rtol": rtol, "atol": atol}
    if use_ana:
        kw_t["jac"] = vdp.jacobian
    sol_t = solve_ivp(wrap_t, (0.0, dur), y0, **kw_t)
    teval_ok = bool(sol_t.success)
    max_traj_diff = float(np.max(np.abs(sol_t.y - sol.sol(t_ev_300)))) if teval_ok else None
    same_output_states = bool(max_traj_diff is not None and max_traj_diff == 0.0)

    dense_nfe = int(sol.nfev)
    dense_act = int(wrap.state_vectors_evaluated)
    teval_nfe = int(sol_t.nfev) if teval_ok else None
    teval_act = int(wrap_t.state_vectors_evaluated) if teval_ok else None
    return {
        **base,
        "status": "SUCCESS",
        "tr_err": float(final_err),
        "tr_used_mult": used_mult,
        "tr_rc_final_pct": float(final_rc),
        "rc_1x_to_2x_pct": float(rc12),
        "rc_2x_to_4x_pct": float(rc24),
        "converged_2_doublings": conv,
        "comp_x_rel_l2": float(trapz_comp_rel_l2(tg_f, yc_f, yr_f, 0)),
        "comp_v_rel_l2": float(trapz_comp_rel_l2(tg_f, yc_f, yr_f, 1)),
        "dense_reported_nfev": dense_nfe,
        "dense_actual_state_vecs": dense_act,
        "dense_hidden_fd_evals": int(dense_act - dense_nfe),
        "teval300_ok": teval_ok,
        "teval300_reported_nfev": teval_nfe,
        "teval300_actual_state_vecs": teval_act,
        "teval300_hidden_fd_evals": (teval_act - teval_nfe) if (teval_act is not None and teval_nfe is not None) else None,
        "dense_minus_teval_nfev": (dense_nfe - teval_nfe) if teval_nfe is not None else None,
        "dense_vs_teval_max_abs_diff": max_traj_diff,
        "dense_vs_teval_exact_output_match": same_output_states,
        "njev": int(getattr(sol_t if teval_ok else sol, "njev", 0) or 0),
        "nlu": int(getattr(sol_t if teval_ok else sol, "nlu", 0) or 0),
        "accepted_steps": int(len(sol.t) - 1),
        "output_intervals": int(len(t_ev_300) - 1),
    }


def refine_bdf_mu100_alignment(p1: dict[str, Any]) -> dict[str, Any]:
    """Re-optimize global shift for BDF_ana mu=100 primary on 1x/2x/4x/8x TR quadrature."""
    cyc = p1["by_mu"]["100"]["cycle_discovery"]
    dur = float(cyc["cycle_t_end"]) - float(cyc["cycle_t_start"])
    y0 = np.asarray(cyc["y0_cycle"], dtype=np.float64)
    vdp = VanDerPol(mu=100.0)
    sr = solve_ivp(vdp.rhs, (0.0, dur), y0, method="Radau", jac=vdp.jacobian,
                   dense_output=True, rtol=REF_RADAU_RTOL, atol=REF_RADAU_ATOL)
    sb = solve_ivp(vdp.rhs, (0.0, dur), y0, method="BDF", jac=vdp.jacobian,
                   dense_output=True, rtol=1e-5, atol=1e-7)
    act_iv, ult_iv = compute_transition_masks(0.0, dur, sr.sol, sb.sol, vdp, n_base=4_000)

    def _eval_shift(shift: float, mult: int) -> float:
        tg = build_nested_transition_grid(0.0, dur, act_iv, ult_iv, mult=mult)
        m = (tg + shift >= 0.0) & (tg + shift <= dur)
        tgm = tg[m]
        return trapz_rel_l2(tgm, sb.sol(tgm + shift), sr.sol(tgm))

    # Re-optimize global shift against 4x TR quadrature (boundary-safe interior domain)
    coarse = np.linspace(-0.008, -0.002, 25)
    c_errs = [_eval_shift(float(s), 4) for s in coarse]
    s0 = float(coarse[int(np.argmin(c_errs))])
    fine = np.linspace(s0 - 0.0005, s0 + 0.0005, 21)
    f_errs = [_eval_shift(float(s), 4) for s in fine]
    opt_shift = float(fine[int(np.argmin(f_errs))])

    by_mult = {}
    for mult in (1, 2, 4, 8):
        by_mult[f"{mult}x"] = {
            "unaligned": _eval_shift(0.0, mult),
            "opt_global_shift": _eval_shift(opt_shift, mult),
        }
    e2, e4, e8 = by_mult["2x"]["opt_global_shift"], by_mult["4x"]["opt_global_shift"], by_mult["8x"]["opt_global_shift"]
    rc24 = 100.0 * abs(e4 - e2) / max(e4, 1e-12)
    rc48 = 100.0 * abs(e8 - e4) / max(e8, 1e-12)
    conv = bool(rc24 < 1.0 and rc48 < 1.0)
    return {
        "mu": 100,
        "two_cycle_duration": dur,
        "opt_global_shift_s": opt_shift,
        "opt_global_shift_pct_of_window": 100.0 * abs(opt_shift) / dur,
        "alignment_domain": "[0, dur] intersected with [−shift, dur−shift] (no extrapolation)",
        "by_mult": by_mult,
        "rc_2x_to_4x_pct": rc24,
        "rc_4x_to_8x_pct": rc48,
        "converged_2_doublings": conv,
        "status": "CONVERGED" if conv else "PROVISIONAL",
    }


def make_plots(fig_dir: Path, before_10: list[dict[str, Any]], after_10: list[dict[str, Any]], after_25: list[dict[str, Any]]) -> list[str]:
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

    def _mat(lst):
        m = np.zeros((len(MU_VALUES), len(TARGETS)), dtype=int)
        for x in lst:
            m[MU_VALUES.index(x["mu"]), TARGETS.index(x["target"])] = x["matched_count"]
        return m

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3), sharey=True)
    for ax, mat, ttl in zip(axes, (_mat(before_10), _mat(after_10), _mat(after_25)),
                            ("Before B2 (±10%)", "After B2 (±10%)", "After B2 (±25% sens.)")):
        ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=6, aspect="auto")
        ax.set_xticks(np.arange(len(TARGETS)), [f"{t:.0e}" for t in TARGETS])
        ax.set_yticks(np.arange(len(MU_VALUES)), [f"μ={m}" for m in MU_VALUES])
        for i in range(len(MU_VALUES)):
            for j in range(len(TARGETS)):
                ax.text(j, i, f"{mat[i,j]}/6", ha="center", va="center", fontweight="bold", fontsize=9)
        ax.set_title(ttl); ax.set_xlabel("Target TR rel L2")
    fig.suptitle("Phase 5 B2 Post-Calibration Refinement: Coverage Before vs After", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93)); _save("01_b2_coverage_before_after.png")

    # 2. Matched count bar summary (complete 6-solver groups out of 20)
    b10 = sum(1 for x in before_10 if x["complete_6"])
    a10 = sum(1 for x in after_10 if x["complete_6"])
    a25 = sum(1 for x in after_25 if x["complete_6"])
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    bars = ax.bar(["Before B2\n±10%", "After B2\n±10%", "After B2\n±25%"], [b10, a10, a25], color=["#94a3b8", "#00786d", "#265ba5"])
    for b, v in zip(bars, [b10, a10, a25]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v}/20", ha="center", fontweight="bold")
    ax.set_ylim(0, 21)
    ax.set_ylabel("Complete 6-solver groups (out of 20)")
    ax.set_title("Complete 6-Solver Coverage Before vs After B2 Refinement", fontweight="bold")
    _save("02_b2_complete_groups_summary.png")
    return created


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Experiment 5A Phase 5B2 bounded post-calibration refinement.")
    ap.add_argument("--p1-summary", type=Path, default=P1_SUMMARY, help="Input Phase 1 summary JSON.")
    ap.add_argument("--orig-b-json", type=Path, default=ORIG_B_JSON, help="Input Phase 5B calibration results JSON.")
    ap.add_argument("--output-dir", type=Path, default=None, help="Isolated output directory (defaults to timestamped runs/ dir).")
    ap.add_argument("--dry-run", action="store_true", help="Report planned scope without writing files or running solves.")
    ap.add_argument("--execute", action="store_true", help="Authorize execution (also requires CONFIRM_EXP5A_PHASE5=1).")
    args = ap.parse_args(argv)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "max_new_per_slot": MAX_NEW_PER_SLOT, "global_budget": GLOBAL_NEW_BUDGET}, indent=2))
        return 0
    if not args.execute or os.environ.get("CONFIRM_EXP5A_PHASE5") != "1":
        print("BLOCKED: pass --execute with CONFIRM_EXP5A_PHASE5=1 to authorize Phase 5B2 refinement.")
        return 2
    orig_b = json.loads(args.orig_b_json.read_text(encoding="utf-8"))
    p1 = json.loads(args.p1_summary.read_text(encoding="utf-8"))
    p3 = json.loads(P3_JSON.read_text(encoding="utf-8"))

    # Verify frozen Phase 4 estimator hash (never refit!)
    exp_fsha = FROZEN_EST_SHA.read_text(encoding="utf-8").split()[0]
    act_fsha = sha256_file(FROZEN_EST_JSON)
    assert act_fsha == exp_fsha, f"Frozen estimator SHA mismatch: {act_fsha} != {exp_fsha}"

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = (args.output_dir or (ROOT / "runs" / "exp5a_phase5b2" / ts)).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"BLOCKED: output directory is non-empty: {out_dir}")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    OUT_DIR = out_dir
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    proto = {
        "schema_version": "exp5a_phase5b2_protocol_v1",
        "created_utc": ts,
        "label": "Post-calibration bounded deterministic refinement motivated by 0/20 original ±10% coverage",
        "orig_phase5b_json_sha256": sha256_file(ORIG_B_JSON),
        "frozen_phase4_estimators_sha256": act_fsha,
        "mu_values": list(MU_VALUES),
        "solvers": [s[0] for s in SOLVERS],
        "targets": list(TARGETS),
        "primary_band": "±10%",
        "secondary_band": "±25%",
        "max_new_per_unmatched_in_range_slot": MAX_NEW_PER_SLOT,
        "global_new_eval_budget": GLOBAL_NEW_BUDGET,
        "rtol_bounds": [RTOL_MIN_BOUND, RTOL_MAX_BOUND],
        "atol_rule": f"atol = {ATOL_FACTOR} * rtol",
        "no_runtime_selection": True,
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
    }
    p_bytes = (json.dumps(proto, indent=2, allow_nan=False) + "\n").encode("utf-8")
    (OUT_DIR / "frozen_phase5b2_protocol.json").write_bytes(p_bytes)
    proto_sha = hashlib.sha256(p_bytes).hexdigest()
    (OUT_DIR / "frozen_phase5b2_protocol.sha256").write_text(f"{proto_sha}  frozen_phase5b2_protocol.json\n", encoding="utf-8", newline="\n")

    # Preserve original candidates untouched; accumulate B2 additions separately
    orig_cands = list(orig_b["candidates"])
    b2_cands: list[dict[str, Any]] = []
    before_10 = orig_b["matches_primary_10pct"]

    # Cache references per mu
    refs: dict[int, tuple[float, np.ndarray, VanDerPol, Any, np.ndarray]] = {}
    for mu in MU_VALUES:
        cyc = p1["by_mu"][str(mu)]["cycle_discovery"]
        dur = float(cyc["cycle_t_end"]) - float(cyc["cycle_t_start"])
        y0 = np.asarray(cyc["y0_cycle"], dtype=np.float64)
        vdp = VanDerPol(mu=float(mu))
        sr = solve_ivp(vdp.rhs, (0.0, dur), y0, method="Radau", jac=vdp.jacobian,
                       dense_output=True, rtol=REF_RADAU_RTOL, atol=REF_RADAU_ATOL)
        assert sr.success
        refs[mu] = (dur, y0, vdp, sr.sol, np.linspace(0.0, dur, 300, dtype=np.float64))

    # Deterministic B2 refinement ONLY on unmatched IN-RANGE (mu, solver, target) slots
    solver_map = {sk: (m, ua) for sk, m, ua in SOLVERS}
    pool_all = list(orig_cands)
    new_evals = 0
    for mu in MU_VALUES:
        dur, y0, vdp, ref_sol, t_ev_300 = refs[mu]
        for tgt in TARGETS:
            for skey, method, use_ana in SOLVERS:
                if new_evals >= GLOBAL_NEW_BUDGET:
                    break
                cur = [c for c in pool_all if c["mu"] == mu and c["solver_key"] == skey and c["status"] == "SUCCESS" and c["converged_2_doublings"]]
                if any(abs(c["tr_err"] - tgt) / tgt <= PRIM_BAND for c in cur):
                    continue
                if not cur:
                    continue
                errs = [c["tr_err"] for c in cur]
                if not (min(errs) <= tgt <= max(errs)):
                    continue  # Truly out-of-range in original tolerance bounds; do not silently expand!

                tried_log = [math.log10(c["rtol"]) for c in pool_all if c["mu"] == mu and c["solver_key"] == skey]
                slot_new = 0
                while slot_new < MAX_NEW_PER_SLOT and new_evals < GLOBAL_NEW_BUDGET:
                    cur_s = sorted([c for c in pool_all if c["mu"] == mu and c["solver_key"] == skey and c["status"] == "SUCCESS" and c["converged_2_doublings"]], key=lambda x: x["rtol"])
                    brackets = [(a, b) for a, b in zip(cur_s[:-1], cur_s[1:]) if (a["tr_err"] <= tgt <= b["tr_err"]) or (b["tr_err"] <= tgt <= a["tr_err"])]
                    if not brackets:
                        break
                    # Prioritize bracket whose closer endpoint has smallest |log10(err/tgt)|, breaking ties by width
                    def _score(pr):
                        a, b = pr
                        d_min = min(abs(math.log10(a["tr_err"] / tgt)), abs(math.log10(b["tr_err"] / tgt)))
                        w = abs(math.log10(b["rtol"] / a["rtol"]))
                        return (round(d_min, 6), -w)
                    # Try brackets in deterministic priority order for an untried midpoint
                    chosen_rtol = None
                    for a, b in sorted(brackets, key=_score):
                        mid_log = 0.5 * (math.log10(a["rtol"]) + math.log10(b["rtol"]))
                        if all(abs(mid_log - t) > 1e-6 for t in tried_log):
                            chosen_rtol = 10.0 ** mid_log
                            tried_log.append(mid_log)
                            break
                    if chosen_rtol is None:
                        break
                    slot_new += 1
                    new_evals += 1
                    cid = f"p5b2_mu{mu}_{skey}_T{tgt:.0e}_r{slot_new:02d}"
                    rec = evaluate_b2_candidate(mu, dur, y0, vdp, ref_sol, t_ev_300, skey, method, use_ana, chosen_rtol, cid, tgt)
                    b2_cands.append(rec)
                    pool_all.append(rec)
                    if rec["status"] == "SUCCESS" and rec["converged_2_doublings"] and abs(rec["tr_err"] - tgt) / tgt <= PRIM_BAND:
                        break
        print(f"[B2 μ={mu:3d}] cumulative new evals = {new_evals}")

    # BDF mu=100 global alignment convergence check on 1x/2x/4x/8x TR quadrature
    bdf_align = refine_bdf_mu100_alignment(p1)

    # Final coverage tables & manifests
    def _match(band: float) -> list[dict[str, Any]]:
        out = []
        for mu in MU_VALUES:
            for tgt in TARGETS:
                sel: dict[str, Any] = {}
                unm: dict[str, str] = {}
                for skey, _, _ in SOLVERS:
                    pool = [c for c in pool_all if c["mu"] == mu and c["solver_key"] == skey and c["status"] == "SUCCESS" and c["converged_2_doublings"]]
                    in_b = [c for c in pool if abs(c["tr_err"] - tgt) / tgt <= band]
                    if in_b:
                        best = min(in_b, key=lambda c: abs(math.log10(c["tr_err"] / tgt)))
                        sel[skey] = {
                            "cand_id": best["cand_id"], "phase": best["phase"],
                            "rtol": best["rtol"], "atol": best["atol"],
                            "tr_err": best["tr_err"], "rel_dev_pct": 100.0 * (best["tr_err"] - tgt) / tgt,
                            "teval300_reported_nfev": best["teval300_reported_nfev"],
                            "dense_reported_nfev": best["dense_reported_nfev"],
                            "njev": best["njev"], "nlu": best["nlu"],
                        }
                    else:
                        if not pool:
                            unm[skey] = "NO_CONVERGED_CANDIDATES"
                        elif min(c["tr_err"] for c in pool) > tgt:
                            unm[skey] = "BELOW_MIN_ACHIEVED_ERROR"
                        elif max(c["tr_err"] for c in pool) < tgt:
                            unm[skey] = "ABOVE_MAX_ACHIEVED_ERROR"
                        else:
                            unm[skey] = "UNMATCHED_IN_B2_BUDGET"
                errs = [v["tr_err"] for v in sel.values()]
                out.append({
                    "mu": mu, "target": tgt, "band_pct": int(band * 100),
                    "matched_count": len(sel), "complete_6": len(sel) == 6,
                    "err_ratio_max_min": (max(errs) / min(errs)) if (len(errs) >= 2 and min(errs) > 0) else None,
                    "selected": sel, "unmatched": unm,
                })
        return out

    after_10 = _match(PRIM_BAND)
    after_25 = _match(SEC_BAND)

    # Phase 3 training config overlap check (for zero-refit frozen estimator evaluation)
    p3_keys = {
        (int(r["mu"]), r["solver_key"], round(math.log10(float(r["rtol"])), 6), round(math.log10(float(r["atol"])), 6))
        for r in p3["records"] if r["study"] == "5A-II"
    }
    def _is_p3_overlap(mu: int, sk: str, rtol: float, atol: float) -> bool:
        return (mu, sk, round(math.log10(rtol), 6), round(math.log10(atol), 6)) in p3_keys

    # Build deduplicated Method A (±10%), Method A sens (±25%), Method B (err <= T) manifests
    def _dedup_manifest(groups: list[dict[str, Any]], label: str) -> dict[str, Any]:
        configs: dict[str, dict[str, Any]] = {}
        comp_groups = [g for g in groups if g["complete_6"]]
        for g in comp_groups:
            for sk, sel in g["selected"].items():
                cid = sel["cand_id"]
                if cid not in configs:
                    configs[cid] = {
                        **sel, "mu": g["mu"], "solver_key": sk,
                        "overlaps_phase3_training": _is_p3_overlap(g["mu"], sk, sel["rtol"], sel["atol"]),
                    }
        return {
            "label": label,
            "complete_6_groups": len(comp_groups),
            "unique_configs": len(configs),
            "p3_overlap_count": sum(1 for v in configs.values() if v["overlaps_phase3_training"]),
            "genuinely_new_count": sum(1 for v in configs.values() if not v["overlaps_phase3_training"]),
            "groups": comp_groups,
            "configs": list(configs.values()),
        }

    mA_10 = _dedup_manifest(after_10, "Method A primary ±10%")
    mA_25 = _dedup_manifest(after_25, "Method A sensitivity ±25%")

    mb_groups = []
    mb_unique: dict[str, dict[str, Any]] = {}
    for mu in MU_VALUES:
        for tgt in TARGETS:
            elig_by_s = {}
            for sk, _, _ in SOLVERS:
                elig = [c for c in pool_all if c["mu"] == mu and c["solver_key"] == sk and c["status"] == "SUCCESS" and c["converged_2_doublings"] and c["tr_err"] <= tgt]
                elig_by_s[sk] = [c["cand_id"] for c in elig]
                for c in elig:
                    if c["cand_id"] not in mb_unique:
                        mb_unique[c["cand_id"]] = {
                            "cand_id": c["cand_id"], "mu": mu, "solver_key": sk,
                            "rtol": c["rtol"], "atol": c["atol"], "tr_err": c["tr_err"],
                            "teval300_reported_nfev": c["teval300_reported_nfev"],
                            "overlaps_phase3_training": _is_p3_overlap(mu, sk, c["rtol"], c["atol"]),
                        }
            mb_groups.append({"mu": mu, "target": tgt, "all_6_eligible": all(len(v) > 0 for v in elig_by_s.values()), "counts_by_solver": {k: len(v) for k, v in elig_by_s.items()}})

    manifest_bundle = {
        "schema_version": "exp5a_phase5b2_manifests_v1",
        "method_a_primary_10pct": mA_10,
        "method_a_sensitivity_25pct": mA_25,
        "method_b_budget_pool": {
            "complete_6_budget_groups": sum(1 for g in mb_groups if g["all_6_eligible"]),
            "unique_eligible_candidates": len(mb_unique),
            "proposed_prelim_warmups_10": len(mb_unique) * 10,
            "proposed_prelim_measured_7": len(mb_unique) * 7,
            "p3_overlap_count": sum(1 for v in mb_unique.values() if v["overlaps_phase3_training"]),
            "genuinely_new_count": sum(1 for v in mb_unique.values() if not v["overlaps_phase3_training"]),
            "groups": mb_groups,
        },
    }
    mb_bytes = (json.dumps(manifest_bundle, indent=2, allow_nan=False) + "\n").encode("utf-8")
    (OUT_DIR / "candidate_manifests.json").write_bytes(mb_bytes)
    (OUT_DIR / "candidate_manifests.sha256").write_text(f"{hashlib.sha256(mb_bytes).hexdigest()}  candidate_manifests.json\n", encoding="utf-8", newline="\n")

    # Summary JSON
    parity_diffs = [c["dense_vs_teval_max_abs_diff"] for c in b2_cands if c.get("dense_vs_teval_max_abs_diff") is not None]
    summary = {
        "schema_version": "exp5a_phase5b2_refinement_v1",
        "protocol_sha256": proto_sha,
        "orig_candidates_preserved": len(orig_cands),
        "b2_new_candidates": len(b2_cands),
        "total_pool_candidates": len(pool_all),
        "before_complete_6_10pct": sum(1 for m in before_10 if m["complete_6"]),
        "after_complete_6_10pct": sum(1 for m in after_10 if m["complete_6"]),
        "after_complete_6_25pct": sum(1 for m in after_25 if m["complete_6"]),
        "after_complete_6_budget": sum(1 for g in mb_groups if g["all_6_eligible"]),
        "dense_vs_teval_max_abs_diff_overall": float(max(parity_diffs)) if parity_diffs else None,
        "bdf_mu100_global_alignment_refinement": bdf_align,
        "after_matches_10pct": after_10,
        "after_matches_25pct": after_25,
        "b2_candidates": b2_cands,
    }
    s_bytes = (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode("utf-8")
    (OUT_DIR / "phase5b2_refinement_results.json").write_bytes(s_bytes)
    (OUT_DIR / "checksums.sha256").write_text(f"{hashlib.sha256(s_bytes).hexdigest()}  phase5b2_refinement_results.json\n", encoding="utf-8", newline="\n")

    figs = make_plots(out_dir / "plots", before_10, after_10, after_25)
    print(f"\n[DONE] B2 new={len(b2_cands)} | total pool={len(pool_all)} | figs={len(figs)}")
    print(f"Complete 6-solver groups: BEFORE ±10%={summary['before_complete_6_10pct']}/20 -> AFTER ±10%={summary['after_complete_6_10pct']}/20 | ±25%={summary['after_complete_6_25pct']}/20 | budget={summary['after_complete_6_budget']}/20")
    print(f"Method A ±10%: {mA_10['unique_configs']} unique configs ({mA_10['p3_overlap_count']} P3 overlap, {mA_10['genuinely_new_count']} new)")
    print(f"Method A ±25%: {mA_25['unique_configs']} unique configs ({mA_25['p3_overlap_count']} P3 overlap, {mA_25['genuinely_new_count']} new)")
    print(f"Method B pool: {manifest_bundle['method_b_budget_pool']['unique_eligible_candidates']} unique eligible ({manifest_bundle['method_b_budget_pool']['proposed_prelim_measured_7']} prelim measured solves)")
    print(f"BDF mu=100 opt global shift TR: 1x={100*bdf_align['by_mult']['1x']['opt_global_shift']:.2f}% 2x={100*bdf_align['by_mult']['2x']['opt_global_shift']:.2f}% 4x={100*bdf_align['by_mult']['4x']['opt_global_shift']:.2f}% 8x={100*bdf_align['by_mult']['8x']['opt_global_shift']:.2f}% | rc24={bdf_align['rc_2x_to_4x_pct']:.2f}% rc48={bdf_align['rc_4x_to_8x_pct']:.2f}% -> {bdf_align['status']}")
    print(f"Max dense_output vs t_eval=300 trajectory diff across B2 candidates: {summary['dense_vs_teval_max_abs_diff_overall']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
