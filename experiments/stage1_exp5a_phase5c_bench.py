"""Experiment 5A Phase 5 Part C: Final Method A Matched-Accuracy Benchmark.

Executes BOTH Primary (±10%, 6 complete 6-solver groups) and Secondary (±25%, 12 complete
6-solver groups) Method A cohorts as a DEDUPLICATED union of unique executable configs.

Strict order:
  1. Pre-execution verification (hashes, 780 pool, dense_output vs t_eval=300 parity for ALL selected).
  2. Freeze & checksum execution manifest BEFORE any timing.
  3. Compute & freeze predictions from all 10 frozen Phase 4 estimators using t_eval=300 counters BEFORE timing.
  4. Small untimed instrumentation overhead verification.
  5. Single-thread CPU/BLAS timed benchmark: 20 warmups + 15 randomized interleaved rounds,
     t_eval=300, dense_output=False, bare vdp.rhs, perf_counter_ns around solve_ivp only,
     external 60 s watchdog via persistent single-thread spawn worker (IPC/startup excluded).
  6. Separate primary/secondary analysis, controlled crossover (1e-4 & 1e-3), zero-refit frozen
     estimator evaluation (new vs P3 overlap separated), and 10 scientific figures.

NO Method B screening, NO estimator refits, NO modifications to historical evidence.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import random
import statistics
import sys
import time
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
from experiments.exp5a_phase4_ranking import TIE_ABS_TOL, evaluate_score_vector
from experiments.exp5a_phase4_solver_aware import compute_r2, solver_family
from experiments.stage1_exp5a_phase5a_accuracy import MAX_EVAL_CAP, P1_SUMMARY
from experiments.stage1_exp5a_runner import DiagnosticRHSWrapper, EvaluationCapExceeded

ORIG_B_JSON = ROOT / "experiments" / "logs" / "exp5a" / "phase5b_calibration" / "phase5b_calibration_results.json"
B2_DIR = ROOT / "experiments" / "logs" / "exp5a" / "phase5b2_refinement"
FROZEN_EST_JSON = ROOT / "experiments" / "logs" / "exp5a" / "phase4_frozen_estimators" / "frozen_phase4_estimators.json"
FROZEN_EST_SHA = ROOT / "experiments" / "logs" / "exp5a" / "phase4_frozen_estimators" / "frozen_phase4_estimators.sha256"

OUT_DIR = ROOT / "experiments" / "logs" / "exp5a" / "phase5c_method_a"
FIG_DIR = ROOT / "docs" / "figures" / "exp5a_phase5c_method_a"

WARMUPS = 20
MEASURED = 15
ORDER_SEED = 2026
WATCHDOG_S = 60.0
BOOT_SEED = 42
BOOT_B = 2000


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize_calibration_accepted_steps(cand: dict[str, Any]) -> tuple[int | None, int]:
    """Preserve null accepted_steps for historical records whose accepted_steps=299 was output intervals.

    Fresh calibration records include explicit 'output_intervals', allowing genuine internal
    accepted_steps to be propagated cleanly.
    """
    if "output_intervals" in cand and cand["output_intervals"] is not None:
        raw_acc = cand.get("accepted_steps")
        return (int(raw_acc) if raw_acc is not None else None), int(cand["output_intervals"])
    raw_acc = cand.get("accepted_steps")
    if raw_acc == 299:
        return None, 299
    return (int(raw_acc) if raw_acc is not None else None), 299


def q_lin(vals: list[float], p: float) -> float:
    s = sorted(vals)
    idx = p * (len(s) - 1)
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    return float(s[lo]) if lo == hi else float(s[lo] + (idx - lo) * (s[hi] - s[lo]))


def paired_boot_ci(diffs: list[float], seed: int = BOOT_SEED, b_reps: int = BOOT_B) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(diffs, dtype=np.float64)
    idx = rng.integers(0, len(arr), size=(b_reps, len(arr)))
    meds = np.median(arr[idx], axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def predict_frozen_estimator(est: dict[str, Any], rec: dict[str, Any]) -> float:
    """Apply one frozen Phase 4 estimator using t_eval=300 counters (zero refitting)."""
    log_space = bool(est["log_space"])
    fam = solver_family(rec["solver_key"])
    nfe = float(rec["teval300_reported_nfev"])
    njev = float(rec["njev"])
    nlu = float(rec["nlu"])
    if log_space:
        nfe, njev, nlu = math.log1p(nfe), math.log1p(njev), math.log1p(nlu)

    feat_map = {
        "intercept": 1.0,
        "ind_DOP853": 1.0 if fam == "DOP853" else 0.0,
        "ind_Radau": 1.0 if fam == "Radau" else 0.0,
        "ind_BDF": 1.0 if fam == "BDF" else 0.0,
        "nfe": nfe,
        "njev": njev,
        "nlu": nlu,
        "nfe_RK45": nfe if fam == "RK45" else 0.0,
        "nfe_DOP853": nfe if fam == "DOP853" else 0.0,
        "nfe_Radau": nfe if fam == "Radau" else 0.0,
        "nfe_BDF": nfe if fam == "BDF" else 0.0,
    }
    yhat = sum(c * feat_map[nm] for nm, c in zip(est["feature_names_ordered"], est["coefficients_ordered"]))
    return float(math.exp(yhat)) if log_space else float(yhat)


def _solve_bare_worker(conn: Any, cfg: dict[str, Any]) -> None:
    """Isolated single-thread spawn worker running bare solve_ivp (no RHS wrapper)."""
    for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_k] = "1"
    vdp = VanDerPol(mu=float(cfg["mu"]))
    y0 = np.asarray(cfg["y0"], dtype=np.float64)
    t_ev = np.linspace(0.0, float(cfg["dur"]), 300, dtype=np.float64)
    kw: dict[str, Any] = {
        "method": cfg["method"], "t_eval": t_ev, "dense_output": False,
        "rtol": float(cfg["rtol"]), "atol": float(cfg["atol"]),
    }
    if cfg["use_ana"]:
        kw["jac"] = vdp.jacobian
    t0 = time.perf_counter_ns()
    sol = solve_ivp(vdp.rhs, (0.0, float(cfg["dur"])), y0, **kw)
    ms = (time.perf_counter_ns() - t0) / 1e6
    conn.send((bool(sol.success), float(ms), int(sol.nfev)))
    conn.close()


def _timed_persistent_worker(cmd_conn: Any, cfg_by_id: dict[str, dict[str, Any]]) -> None:
    """Persistent single-thread worker (excludes process startup from per-solve timing)."""
    for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_k] = "1"
    objs: dict[str, tuple[VanDerPol, np.ndarray, np.ndarray, dict[str, Any]]] = {}
    for cid, cfg in cfg_by_id.items():
        vdp = VanDerPol(mu=float(cfg["mu"]))
        y0 = np.asarray(cfg["y0"], dtype=np.float64)
        t_ev = np.linspace(0.0, float(cfg["dur"]), 300, dtype=np.float64)
        kw: dict[str, Any] = {
            "method": cfg["method"], "t_eval": t_ev, "dense_output": False,
            "rtol": float(cfg["rtol"]), "atol": float(cfg["atol"]),
        }
        if cfg["use_ana"]:
            kw["jac"] = vdp.jacobian
        objs[cid] = (vdp, y0, t_ev, kw)

    while True:
        msg = cmd_conn.recv()
        if msg is None:
            break
        cid = msg
        vdp, y0, _, kw = objs[cid]
        dur = float(cfg_by_id[cid]["dur"])
        t0 = time.perf_counter_ns()
        sol = solve_ivp(vdp.rhs, (0.0, dur), y0, **kw)
        ms = (time.perf_counter_ns() - t0) / 1e6
        cmd_conn.send((bool(sol.success), float(ms), int(sol.nfev)))


def is_tc_group(items: list[dict[str, Any]]) -> bool:
    ordered = sorted(items, key=lambda x: x["runtime_ms_median"])
    for a, b in zip(ordered, ordered[1:]):
        if b["teval300_reported_nfev"] < a["teval300_reported_nfev"]:
            return False
    return True


def analyze_cohort(groups: list[dict[str, Any]], by_cid: dict[str, dict[str, Any]], cohort_name: str) -> dict[str, Any]:
    grp_summaries = []
    tc_agree = 0
    uniq_min_ok = 0
    in_min_set = 0
    pw_tot = pw_inv = pw_tie = pw_agree = 0
    rng = random.Random(BOOT_SEED)

    for g in groups:
        mu, tgt = int(g["mu"]), float(g["target"])
        items = []
        for sk, sel in g["selected"].items():
            rec = by_cid[sel["cand_id"]]
            items.append({**rec, "tr_err": float(sel["tr_err"]), "rel_dev_pct": float(sel["rel_dev_pct"])})
        by_rt = sorted(items, key=lambda x: x["runtime_ms_median"])
        fastest = by_rt[0]
        min_nfe = min(x["teval300_reported_nfev"] for x in items)
        min_set = [x for x in items if x["teval300_reported_nfev"] == min_nfe]
        tc = is_tc_group(items)
        if tc:
            tc_agree += 1
        in_s = any(x["solver_key"] == fastest["solver_key"] for x in min_set)
        if in_s:
            in_min_set += 1
        if len(min_set) == 1 and in_s:
            uniq_min_ok += 1

        pens = [100.0 * (x["runtime_ms_median"] / fastest["runtime_ms_median"] - 1.0) for x in min_set]
        opt_p, pess_p = min(pens), max(pens)

        # Pairwise
        g_inv = g_ag = g_tie = 0
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                pw_tot += 1
                a, b = items[i], items[j]
                if a["teval300_reported_nfev"] == b["teval300_reported_nfev"]:
                    pw_tie += 1; g_tie += 1
                elif (a["teval300_reported_nfev"] < b["teval300_reported_nfev"] and a["runtime_ms_median"] > b["runtime_ms_median"]) or (
                    b["teval300_reported_nfev"] < a["teval300_reported_nfev"] and b["runtime_ms_median"] > a["runtime_ms_median"]
                ):
                    pw_inv += 1; g_inv += 1
                else:
                    pw_agree += 1; g_ag += 1

        # Paired min-NFE (first in set) vs fastest bootstrap 95% CI
        mn_item = sorted(min_set, key=lambda x: x["runtime_ms_median"])[0]
        pdiffs = [a - b for a, b in zip(mn_item["raw_runtimes_ms"], fastest["raw_runtimes_ms"])]
        ci_lo, ci_hi = paired_boot_ci(pdiffs)

        exp_rt = min(x["runtime_ms_median"] for x in items if x["solver_key"] in ("RK45", "DOP853"))
        imp_rt = min(x["runtime_ms_median"] for x in items if x["solver_key"] not in ("RK45", "DOP853"))
        exp_winner = "explicit" if exp_rt < imp_rt else "implicit"

        grp_summaries.append({
            "mu": mu, "target": tgt,
            "err_ratio_max_min": float(g["err_ratio_max_min"]),
            "fastest_solver": fastest["solver_key"],
            "fastest_ms": float(fastest["runtime_ms_median"]),
            "explicit_best_ms": float(exp_rt),
            "implicit_best_ms": float(imp_rt),
            "faster_class": exp_winner,
            "min_nfe_val": int(min_nfe),
            "min_nfe_set": sorted(x["solver_key"] for x in min_set),
            "fastest_in_min_nfe_set": in_s,
            "tie_compatible_full": tc,
            "pairwise_agree": g_ag, "pairwise_inv": g_inv, "pairwise_tie": g_tie,
            "opt_penalty_pct": float(opt_p),
            "pess_penalty_pct": float(pess_p),
            "min_nfe_minus_fastest_boot_ci95_ms": [ci_lo, ci_hi],
            "solvers": [
                {
                    "solver_key": x["solver_key"],
                    "cand_id": x["cand_id"],
                    "rtol": x["rtol"], "atol": x["atol"],
                    "tr_err": x["tr_err"], "rel_dev_pct": x["rel_dev_pct"],
                    "nfe": x["teval300_reported_nfev"],
                    "actual_vecs": x["teval300_actual_state_vecs"],
                    "hidden_fd": x["teval300_hidden_fd_evals"],
                    "njev": x["njev"], "nlu": x["nlu"], "accepted_steps": x["accepted_steps"],
                    "median_ms": x["runtime_ms_median"], "iqr_ms": x["runtime_ms_iqr"],
                    "iqr_pct": x["runtime_iqr_pct"], "ms_per_cycle": x["runtime_ms_median"] / 2.0,
                    "high_variability_flag": x["high_variability_flag"],
                }
                for x in sorted(items, key=lambda z: z["runtime_ms_median"])
            ],
        })

    return {
        "cohort": cohort_name,
        "group_count": len(groups),
        "tie_compatible_full": tc_agree,
        "unique_min_nfe_correct": uniq_min_ok,
        "fastest_in_min_nfe_set": in_min_set,
        "pairwise_total": pw_tot, "pairwise_agree": pw_agree, "pairwise_inv": pw_inv, "pairwise_tie": pw_tie,
        "max_opt_penalty_pct": float(max(x["opt_penalty_pct"] for x in grp_summaries)),
        "max_pess_penalty_pct": float(max(x["pess_penalty_pct"] for x in grp_summaries)),
        "groups": grp_summaries,
    }


def eval_frozen_on_cohort(
    cohort_name: str,
    groups: list[dict[str, Any]],
    by_cid: dict[str, dict[str, Any]],
    preds_by_cid: dict[str, dict[str, float]],
    estimators: list[dict[str, Any]],
) -> dict[str, Any]:
    # Unique configs in this cohort (no double-counting!)
    uniq_cids = sorted({sel["cand_id"] for g in groups for sel in g["selected"].values()})
    y_true = np.array([by_cid[cid]["runtime_ms_median"] for cid in uniq_cids], dtype=np.float64)

    new_mask = np.array([not by_cid[cid]["overlaps_phase3_training"] for cid in uniq_cids], dtype=bool)
    results = []
    for est in estimators:
        eid = est["estimator_id"]
        yp = np.array([preds_by_cid[cid][eid] for cid in uniq_cids], dtype=np.float64)
        abs_e = np.abs(yp - y_true)
        ape = 100.0 * abs_e / y_true

        # Group-level ranking evaluation (6 solvers per group)
        uniq_ok = in_set = ties = tc_ok = pw_inv = pw_tot = 0
        opt_ps, pess_ps, exp_ps = [], [], []
        for g in groups:
            items = [{"solver_key": sk, "actual_ms": by_cid[sel["cand_id"]]["runtime_ms_median"], "pred": preds_by_cid[sel["cand_id"]][eid]}
                     for sk, sel in g["selected"].items()]
            min_a = min(x["actual_ms"] for x in items)
            fkeys = {x["solver_key"] for x in items if abs(x["actual_ms"] - min_a) <= 1e-12}
            min_p = min(x["pred"] for x in items)
            pset = [x for x in items if abs(x["pred"] - min_p) <= TIE_ABS_TOL]
            if len(pset) > 1:
                ties += 1
            ins = any(x["solver_key"] in fkeys for x in pset)
            if ins:
                in_set += 1
            if len(pset) == 1 and ins:
                uniq_ok += 1
            ord_a = sorted(items, key=lambda x: x["actual_ms"])
            if all(b["pred"] + TIE_ABS_TOL >= a["pred"] for a, b in zip(ord_a, ord_a[1:])):
                tc_ok += 1
            ps = [100.0 * (x["actual_ms"] / min_a - 1.0) for x in pset]
            opt_ps.append(min(ps)); pess_ps.append(max(ps)); exp_ps.append(float(statistics.mean(ps)))
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    pw_tot += 1
                    a, b = items[i], items[j]
                    if abs(a["pred"] - b["pred"]) > TIE_ABS_TOL:
                        if (a["pred"] < b["pred"] and a["actual_ms"] > b["actual_ms"]) or (b["pred"] < a["pred"] and b["actual_ms"] > a["actual_ms"]):
                            pw_inv += 1

        new_r2 = compute_r2(y_true[new_mask], yp[new_mask]) if np.sum(new_mask) >= 2 else None
        new_mape = float(np.mean(ape[new_mask])) if np.any(new_mask) else None
        results.append({
            "estimator_id": eid, "label": est["label"], "n_unique_configs": len(uniq_cids),
            "r2_runtime_scale": compute_r2(y_true, yp),
            "mae_ms": float(np.mean(abs_e)), "rmse_ms": float(np.sqrt(np.mean((yp - y_true) ** 2))),
            "mape_pct": float(np.mean(ape)), "medape_pct": float(np.median(ape)), "max_ape_pct": float(np.max(ape)),
            "new_only_count": int(np.sum(new_mask)),
            "new_only_r2": new_r2, "new_only_mape_pct": new_mape,
            "unique_correct": uniq_ok, "fastest_in_set": in_set, "pred_ties": ties,
            "tie_compatible_full": tc_ok, "pairwise_inv": pw_inv, "pairwise_total": pw_tot,
            "opt_max_pen_pct": float(max(opt_ps)), "pess_max_pen_pct": float(max(pess_ps)),
            "exp_mean_pen_pct": float(statistics.mean(exp_ps)),
        })
    return {"cohort": cohort_name, "group_count": len(groups), "unique_configs": len(uniq_cids), "estimators": results}


def make_plots(fig_dir: Path, prim: dict[str, Any], sec: dict[str, Any], recs: list[dict[str, Any]], preds_by_cid: dict[str, dict[str, float]], eval_sec: dict[str, Any]) -> list[str]:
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
        plt.close(); created.append(name)

    # 1. Matched accuracy vs runtime (secondary 12 groups)
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    for r in recs:
        ax.scatter(r["tr_err"], r["runtime_ms_median"], c=colors[r["solver_key"]], s=30, alpha=0.85)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
    ax.set_xlabel("Achieved transition-resolved rel L2 (tighter → right)"); ax.set_ylabel("Median runtime (ms)")
    ax.set_title("Phase 5C Method A: Matched Accuracy vs CPU Runtime (All 72 Unique Configs)", fontweight="bold")
    _save("01_matched_accuracy_vs_runtime.png")

    # 2. NFE vs runtime (all 72 unique configs)
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    for r in recs:
        ax.scatter(r["teval300_reported_nfev"], r["runtime_ms_median"], c=colors[r["solver_key"]], s=34, alpha=0.88)
    for sk, c in colors.items():
        ax.scatter([], [], c=c, label=sk)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Reported NFE (t_eval=300, dense_output=False)"); ax.set_ylabel("Median runtime (ms)")
    ax.set_title("Phase 5C Method A: Reported NFE vs Measured CPU Runtime", fontweight="bold")
    ax.legend(frameon=True); _save("02_nfe_vs_runtime.png")

    # 3. Controlled explicit vs implicit crossover (Primary T=1e-4 & Secondary T=1e-3)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6), sharey=True)
    for ax, cohort, tgt, ttl in [(axes[0], prim, 1e-4, "Primary ±10% · T=1e-4 (μ=10,25,50)"), (axes[1], sec, 1e-3, "Secondary ±25% · T=1e-3 (μ=10,25,50,100)")]:
        sub = sorted([g for g in cohort["groups"] if abs(g["target"] - tgt) / tgt < 1e-6], key=lambda x: x["mu"])
        xs = [g["mu"] for g in sub]
        ax.plot(xs, [g["explicit_best_ms"] for g in sub], "o-", color="#d62728", lw=2.0, label="Best explicit (RK45/DOP853)")
        ax.plot(xs, [g["implicit_best_ms"] for g in sub], "s-", color="#00786d", lw=2.0, label="Best implicit (Radau/BDF)")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(xs, [str(x) for x in xs])
        ax.set_xlabel("μ"); ax.set_title(ttl); ax.legend(frameon=True)
    axes[0].set_ylabel("Best median runtime (ms)")
    fig.suptitle("Controlled Matched-Accuracy Stiffness Crossover (No Target Pooling)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94)); _save("03_controlled_stiffness_crossover.png")

    # 4. Min-NFE selection penalties (primary 6 groups)
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    xs = np.arange(len(prim["groups"]))
    w = 0.36
    ax.bar(xs - w / 2, [g["opt_penalty_pct"] for g in prim["groups"]], w, color="#265ba5", label="Optimistic")
    ax.bar(xs + w / 2, [g["pess_penalty_pct"] for g in prim["groups"]], w, color="#b54322", label="Pessimistic")
    ax.set_xticks(xs, [f"μ{g['mu']}\n{g['target']:.0e}" for g in prim["groups"]])
    ax.set_ylabel("Min-NFE runtime penalty (%)")
    ax.set_title("Min-NFE Selection Penalty at Strict ±10% Matched Accuracy (Primary 6 Groups)", fontweight="bold")
    ax.legend(frameon=True); _save("04_min_nfe_penalties.png")

    # 5. Analytical vs FD runtime comparison across matched groups
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    by_gm = {(r["mu"], r["solver_key"], r["rtol"]): r for r in recs}
    for g in sec["groups"]:
        for fam, col in (("Radau", "#265ba5"), ("BDF", "#00786d")):
            sm = {s["solver_key"]: s for s in g["solvers"]}
            ax.scatter(sm[f"{fam}_ana"]["median_ms"], sm[f"{fam}_fd"]["median_ms"], c=col, s=36, alpha=0.85)
    lo = min(r["runtime_ms_median"] for r in recs) * 0.8
    hi = max(r["runtime_ms_median"] for r in recs) * 1.2
    ax.plot([lo, hi], [lo, hi], "--", color="#555", lw=1.0)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Analytical Jacobian median runtime (ms)"); ax.set_ylabel("FD Jacobian median runtime (ms)")
    ax.set_title("Analytical vs FD Runtime at Matched Accuracy (Secondary 12 Groups)", fontweight="bold")
    _save("05_analytical_vs_fd_runtime.png")

    # 6. Frozen estimator predicted vs measured (Log D & Lin D)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8))
    for ax, eid, ttl in [(axes[0], "lin_D_nfe_x_fam", "Frozen Linear Model D"), (axes[1], "log_D_nfe_x_fam", "Frozen Log Model D")]:
        yt = [r["runtime_ms_median"] for r in recs]
        yp = [preds_by_cid[r["cand_id"]][eid] for r in recs]
        ax.plot([lo, hi], [lo, hi], "--", color="#555", lw=1.0)
        for r in recs:
            ax.scatter(r["runtime_ms_median"], preds_by_cid[r["cand_id"]][eid], c=colors[r["solver_key"]], s=28, alpha=0.85)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(ttl)
        ax.set_xlabel("Measured runtime (ms)"); ax.set_ylabel("Frozen predicted (ms)")
    fig.suptitle("Zero-Refit Frozen Phase 4 Model D: Predicted vs Measured Runtime", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94)); _save("06_frozen_pred_vs_measured.png")

    # 7. Estimator prediction MAPE (%) on secondary 12 groups (72 unique configs)
    est_s = eval_sec["estimators"]
    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    ex = np.arange(len(est_s))
    ax.bar(ex, [e["mape_pct"] for e in est_s], color=["#265ba5" if e["estimator_id"].startswith("lin") else "#00786d" for e in est_s])
    ax.set_xticks(ex, [e["estimator_id"].replace("_nfe_x_fam_plus_njev_nlu", "_E").replace("_nfe_x_fam", "_D").replace("_nfe_plus_fam", "_C").replace("_nfe_njev_nlu", "_B").replace("_nfe", "_A") for e in est_s], rotation=28, ha="right")
    ax.set_ylabel("MAPE (%) on 72 matched-accuracy configs")
    ax.set_title("Zero-Refit Frozen Estimator MAPE (%) — Phase 5C Method A", fontweight="bold")
    _save("07_frozen_estimator_mape.png")

    # 8. Solver ranking coverage (fastest-in-set out of 12 secondary groups)
    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    ax.bar(ex, [e["fastest_in_set"] for e in est_s], color="#00786d", alpha=0.85, label="Fastest-in-set")
    ax.bar(ex, [e["unique_correct"] for e in est_s], color="#265ba5", alpha=0.9, width=0.45, label="Unique correct")
    ax.axhline(12, color="#666", ls="--", lw=0.9)
    ax.set_xticks(ex, [e["estimator_id"].replace("_nfe_x_fam_plus_njev_nlu", "_E").replace("_nfe_x_fam", "_D").replace("_nfe_plus_fam", "_C").replace("_nfe_njev_nlu", "_B").replace("_nfe", "_A") for e in est_s], rotation=28, ha="right")
    ax.set_ylabel("Groups (out of 12)"); ax.set_ylim(0, 13.5)
    ax.set_title("Zero-Refit Frozen Estimator Ranking Coverage (Secondary 12 Groups)", fontweight="bold")
    ax.legend(frameon=True); _save("08_ranking_coverage.png")

    # 9. Raw timing IQR/median (%) distribution
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    iqrs = [r["runtime_iqr_pct"] for r in recs]
    ax.hist(iqrs, bins=22, color="#265ba5", alpha=0.85, edgecolor="white")
    ax.axvline(10.0, color="#b54322", ls="--", lw=1.2, label="10% variability threshold")
    ax.set_xlabel("IQR / median (%)"); ax.set_ylabel("Unique config count")
    ax.set_title("Measurement Variability Distribution (72 Unique Configs × 15 Rounds)", fontweight="bold")
    ax.legend(frameon=True); _save("09_timing_iqr_distribution.png")

    # 10. Accuracy matching quality (relative target deviations)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    devs10 = [s["rel_dev_pct"] for g in prim["groups"] for s in g["solvers"]]
    devs25 = [s["rel_dev_pct"] for g in sec["groups"] for s in g["solvers"]]
    axes[0].hist(devs10, bins=14, color="#00786d", edgecolor="white"); axes[0].axvline(-10, color="r", ls="--"); axes[0].axvline(10, color="r", ls="--")
    axes[0].set_title("Primary ±10% Target Deviations (%)"); axes[0].set_xlabel("Relative deviation (%)")
    axes[1].hist(devs25, bins=18, color="#265ba5", edgecolor="white"); axes[1].axvline(-25, color="r", ls="--"); axes[1].axvline(25, color="r", ls="--")
    axes[1].set_title("Secondary ±25% Target Deviations (%)"); axes[1].set_xlabel("Relative deviation (%)")
    fig.suptitle("Achieved vs Requested Accuracy Matching Quality", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94)); _save("10_accuracy_matching_quality.png")

    return created


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Experiment 5A Phase 5C Method A matched-accuracy benchmark.")
    ap.add_argument("--p1-summary", type=Path, default=P1_SUMMARY, help="Input Phase 1 summary JSON.")
    ap.add_argument("--orig-b-json", type=Path, default=ORIG_B_JSON, help="Input Phase 5B calibration results JSON.")
    ap.add_argument("--b2-dir", type=Path, default=B2_DIR, help="Input Phase 5B2 refinement directory.")
    ap.add_argument("--output-dir", type=Path, default=None, help="Isolated output directory (defaults to timestamped runs/ dir).")
    ap.add_argument("--dry-run", action="store_true", help="Report planned scope without writing files or running solves.")
    ap.add_argument("--execute", action="store_true", help="Authorize execution (also requires CONFIRM_EXP5A_PHASE5=1).")
    args = ap.parse_args(argv)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "warmups_per_config": WARMUPS, "measured_per_config": MEASURED, "watchdog_s": WATCHDOG_S}, indent=2))
        return 0
    if not args.execute or os.environ.get("CONFIRM_EXP5A_PHASE5") != "1":
        print("BLOCKED: pass --execute with CONFIRM_EXP5A_PHASE5=1 to authorize Phase 5C benchmark.")
        return 2
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = (args.output_dir or (ROOT / "runs" / "exp5a_phase5c" / ts)).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"BLOCKED: output directory is non-empty: {out_dir}")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    OUT_DIR = out_dir

    # PART 1: Pre-execution verification
    orig_b = json.loads(args.orig_b_json.read_text(encoding="utf-8"))
    b2 = json.loads((args.b2_dir / "phase5b2_refinement_results.json").read_text(encoding="utf-8"))
    manifests = json.loads((args.b2_dir / "candidate_manifests.json").read_text(encoding="utf-8"))
    p1 = json.loads(args.p1_summary.read_text(encoding="utf-8"))
    frozen_est = json.loads(FROZEN_EST_JSON.read_text(encoding="utf-8"))

    exp_fsha = FROZEN_EST_SHA.read_text(encoding="utf-8").split()[0]
    assert sha256_file(FROZEN_EST_JSON) == exp_fsha
    assert b2["total_pool_candidates"] == 780
    mA_10 = manifests["method_a_primary_10pct"]
    mA_25 = manifests["method_a_sensitivity_25pct"]
    assert mA_10["complete_6_groups"] == 6 and mA_10["unique_configs"] == 36
    assert mA_25["complete_6_groups"] == 12 and mA_25["unique_configs"] == 72

    pool_by_id = {c["cand_id"]: c for c in orig_b["candidates"] + b2["b2_candidates"]}

    # PART 2: Construct deduplicated union execution manifest
    union_by_cid: dict[str, dict[str, Any]] = {}
    for cohort_tag, mobj in (("primary_10pct", mA_10), ("secondary_25pct", mA_25)):
        for cfg in mobj["configs"]:
            cid = cfg["cand_id"]
            if cid not in union_by_cid:
                c = pool_by_id[cid]
                cyc = p1["by_mu"][str(c["mu"])]["cycle_discovery"]
                dur = float(cyc["cycle_t_end"]) - float(cyc["cycle_t_start"])
                y0 = [float(v) for v in cyc["y0_cycle"]]
                union_by_cid[cid] = {
                    "cand_id": cid, "phase": c["phase"], "mu": int(c["mu"]),
                    "solver_key": c["solver_key"], "method": c["method"],
                    "jac_mode": c["jac_mode"], "use_ana": c["jac_mode"] == "analytical",
                    "rtol": float(c["rtol"]), "atol": float(c["atol"]),
                    "y0": y0, "dur": dur,
                    "tr_err": float(c["tr_err"]),
                    "converged_2_doublings": bool(c["converged_2_doublings"]),
                    "dense_reported_nfev": int(c["dense_reported_nfev"]),
                    "teval300_reported_nfev": int(c["teval300_reported_nfev"]),
                    "teval300_actual_state_vecs": int(c["teval300_actual_state_vecs"]),
                    "teval300_hidden_fd_evals": int(c["teval300_hidden_fd_evals"]),
                    "njev": int(c["njev"]), "nlu": int(c["nlu"]),
                    "accepted_steps": normalize_calibration_accepted_steps(c)[0],
                    "output_intervals": normalize_calibration_accepted_steps(c)[1],
                    "overlaps_phase3_training": bool(cfg["overlaps_phase3_training"]),
                    "cohorts": [],
                }
            union_by_cid[cid]["cohorts"].append(cohort_tag)

    exec_cfgs = sorted(union_by_cid.values(), key=lambda x: (x["mu"], x["solver_key"], x["rtol"]))
    n_uniq = len(exec_cfgs)

    # Verify dense_output=True vs t_eval=300 trajectory parity for ALL unique selected candidates!
    max_parity_diff = 0.0
    for cfg in exec_cfgs:
        assert cfg["converged_2_doublings"] is True
        vdp = VanDerPol(mu=float(cfg["mu"]))
        y0 = np.asarray(cfg["y0"], dtype=np.float64)
        t_ev = np.linspace(0.0, float(cfg["dur"]), 300, dtype=np.float64)
        kw: dict[str, Any] = {"method": cfg["method"], "rtol": cfg["rtol"], "atol": cfg["atol"]}
        if cfg["use_ana"]:
            kw["jac"] = vdp.jacobian
        s_d = solve_ivp(vdp.rhs, (0.0, cfg["dur"]), y0, dense_output=True, **kw)
        s_t = solve_ivp(vdp.rhs, (0.0, cfg["dur"]), y0, t_eval=t_ev, dense_output=False, **kw)
        assert s_d.success and s_t.success
        diff = float(np.max(np.abs(s_t.y - s_d.sol(t_ev))))
        max_parity_diff = max(max_parity_diff, diff)
        assert diff < 1e-10, f"Parity failed on {cfg['cand_id']}: {diff}"
        assert int(s_t.nfev) == cfg["teval300_reported_nfev"]

    exec_manifest = {
        "schema_version": "exp5a_phase5c_exec_manifest_v1",
        "created_utc": ts,
        "unique_configs": n_uniq,
        "warmups_per_config": WARMUPS,
        "measured_per_config": MEASURED,
        "total_planned_warmups": n_uniq * WARMUPS,
        "total_planned_measured": n_uniq * MEASURED,
        "total_planned_solves": n_uniq * (WARMUPS + MEASURED),
        "max_dense_vs_teval_parity_diff": max_parity_diff,
        "timed_rhs_note": "Timed execution uses bare vdp.rhs (no internal Python eval cap); 500k cap enforced in separate untimed diagnostic pass; external 60s watchdog active.",
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "configs": exec_cfgs,
    }
    em_bytes = (json.dumps(exec_manifest, indent=2, allow_nan=False) + "\n").encode("utf-8")
    (OUT_DIR / "frozen_phase5c_exec_manifest.json").write_bytes(em_bytes)
    em_sha = hashlib.sha256(em_bytes).hexdigest()
    (OUT_DIR / "frozen_phase5c_exec_manifest.sha256").write_text(f"{em_sha}  frozen_phase5c_exec_manifest.json\n", encoding="utf-8", newline="\n")
    print(f"[PREFLIGHT OK] {n_uniq} unique configs (union of 36 primary + 72 secondary) | max parity diff = {max_parity_diff:.2e}")

    # PART 3: Compute & freeze Phase 4 estimator predictions BEFORE viewing any timing!
    preds_by_cid: dict[str, dict[str, float]] = {}
    for cfg in exec_cfgs:
        preds_by_cid[cfg["cand_id"]] = {est["estimator_id"]: predict_frozen_estimator(est, cfg) for est in frozen_est["estimators"]}
    pred_manifest = {
        "schema_version": "exp5a_phase5c_frozen_predictions_v1",
        "exec_manifest_sha256": em_sha,
        "frozen_estimators_sha256": exp_fsha,
        "counter_source": "t_eval=300, dense_output=False (never dense_output=True NFE)",
        "predictions_by_cand_id": preds_by_cid,
    }
    pm_bytes = (json.dumps(pred_manifest, indent=2, allow_nan=False) + "\n").encode("utf-8")
    (OUT_DIR / "frozen_phase5c_predictions.json").write_bytes(pm_bytes)
    pm_sha = hashlib.sha256(pm_bytes).hexdigest()
    (OUT_DIR / "frozen_phase5c_predictions.sha256").write_text(f"{pm_sha}  frozen_phase5c_predictions.json\n", encoding="utf-8", newline="\n")
    print(f"[PREDICTIONS FROZEN] {len(preds_by_cid)} configs x 10 estimators | SHA={pm_sha[:16]}...")

    # PART 4: Small untimed instrumentation overhead probe + persistent spawn worker benchmark
    cfg_by_id = {c["cand_id"]: c for c in exec_cfgs}
    probe_cfg = exec_cfgs[0]
    parent_conn, child_conn = mp.get_context("spawn").Pipe()
    proc = mp.get_context("spawn").Process(target=_timed_persistent_worker, args=(child_conn, cfg_by_id))
    proc.start()

    # Overhead check (not part of measured dataset)
    t_ipc0 = time.perf_counter_ns()
    parent_conn.send(probe_cfg["cand_id"])
    assert parent_conn.poll(WATCHDOG_S)
    ok_p, inner_ms, _ = parent_conn.recv()
    outer_ms = (time.perf_counter_ns() - t_ipc0) / 1e6
    assert ok_p
    ipc_overhead_ms = outer_ms - inner_ms
    print(f"[OVERHEAD PROBE] outer_ipc={outer_ms:.3f}ms inner_solve={inner_ms:.3f}ms excl_overhead={ipc_overhead_ms:.3f}ms")

    # 20 warmups per unique config
    t_wall0 = time.perf_counter()
    warmup_log = []
    for cfg in exec_cfgs:
        tw0 = time.perf_counter()
        for _ in range(WARMUPS):
            parent_conn.send(cfg["cand_id"])
            assert parent_conn.poll(WATCHDOG_S), f"Warmup timeout on {cfg['cand_id']}"
            ok_w, _, _ = parent_conn.recv()
            assert ok_w
        warmup_log.append({"cand_id": cfg["cand_id"], "count": WARMUPS, "elapsed_ms": (time.perf_counter() - tw0) * 1000.0})

    # 15 randomized interleaved measurement rounds
    raw_times: dict[str, list[float]] = {c["cand_id"]: [] for c in exec_cfgs}
    exec_log = []
    rng = random.Random(ORDER_SEED)
    for rnd in range(MEASURED):
        order = [c["cand_id"] for c in exec_cfgs]
        rng.shuffle(order)
        for pos, cid in enumerate(order):
            parent_conn.send(cid)
            if not parent_conn.poll(WATCHDOG_S):
                proc.terminate()
                raise TimeoutError(f"Watchdog {WATCHDOG_S}s exceeded on {cid} round {rnd}")
            ok_r, ms_r, nfe_r = parent_conn.recv()
            assert ok_r and nfe_r == cfg_by_id[cid]["teval300_reported_nfev"]
            raw_times[cid].append(ms_r)
            exec_log.append({"round": rnd, "pos": pos, "cand_id": cid, "ok": ok_r, "wall_ms": ms_r, "nfe": nfe_r})

    parent_conn.send(None)
    proc.join(timeout=10)
    wall_total_s = time.perf_counter() - t_wall0

    # Assemble per-config records
    records = []
    for cfg in exec_cfgs:
        ts_list = raw_times[cfg["cand_id"]]
        med = float(statistics.median(ts_list))
        iqr = float(q_lin(ts_list, 0.75) - q_lin(ts_list, 0.25))
        records.append({
            **cfg,
            "raw_runtimes_ms": ts_list,
            "runtime_ms_median": med,
            "runtime_ms_iqr": iqr,
            "runtime_ms_min": float(min(ts_list)),
            "runtime_ms_max": float(max(ts_list)),
            "runtime_iqr_pct": float(100.0 * iqr / med),
            "high_variability_flag": bool((iqr / med) > 0.10),
        })
    by_cid = {r["cand_id"]: r for r in records}

    # PART 5–7: Separate primary/secondary analysis & zero-refit frozen estimator eval
    prim_analysis = analyze_cohort(mA_10["groups"], by_cid, "primary_10pct")
    sec_analysis = analyze_cohort(mA_25["groups"], by_cid, "secondary_25pct")
    eval_prim = eval_frozen_on_cohort("primary_10pct", mA_10["groups"], by_cid, preds_by_cid, frozen_est["estimators"])
    eval_sec = eval_frozen_on_cohort("secondary_25pct", mA_25["groups"], by_cid, preds_by_cid, frozen_est["estimators"])

    payload = {
        "schema_version": "exp5a_phase5c_results_v1",
        "exec_manifest_sha256": em_sha,
        "predictions_manifest_sha256": pm_sha,
        "wall_total_s": wall_total_s,
        "overhead_probe": {"outer_ipc_ms": outer_ms, "inner_solve_ms": inner_ms, "excluded_overhead_ms": ipc_overhead_ms},
        "unique_configs": n_uniq,
        "total_warmups": n_uniq * WARMUPS,
        "total_measured": len(exec_log),
        "high_iqr_count": sum(1 for r in records if r["high_variability_flag"]),
        "primary_10pct_analysis": prim_analysis,
        "secondary_25pct_analysis": sec_analysis,
        "frozen_eval_primary_10pct": eval_prim,
        "frozen_eval_secondary_25pct": eval_sec,
        "warmup_log": warmup_log,
        "execution_log": exec_log,
        "records": records,
    }
    res_bytes = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode("utf-8")
    (OUT_DIR / "phase5c_method_a_results.json").write_bytes(res_bytes)
    (OUT_DIR / "checksums.sha256").write_text(f"{hashlib.sha256(res_bytes).hexdigest()}  phase5c_method_a_results.json\n", encoding="utf-8", newline="\n")

    cols = ["cand_id", "mu", "solver_key", "jac_mode", "rtol", "atol", "tr_err",
            "teval300_reported_nfev", "teval300_actual_state_vecs", "teval300_hidden_fd_evals",
            "njev", "nlu", "accepted_steps", "output_intervals", "runtime_ms_median", "runtime_ms_iqr",
            "runtime_iqr_pct", "high_variability_flag", "overlaps_phase3_training"]
    with (OUT_DIR / "phase5c_method_a_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in records:
            w.writerow({k: r.get(k) for k in cols})

    figs = make_plots(out_dir / "plots", prim_analysis, sec_analysis, records, preds_by_cid, eval_sec)
    print(f"\n[DONE] {n_uniq} unique configs | {n_uniq*WARMUPS} warmups | {len(exec_log)} measured | wall={wall_total_s:.1f}s | high_iqr={payload['high_iqr_count']} | figs={len(figs)}")
    print(f"PRIMARY ±10% (6 grps): TC={prim_analysis['tie_compatible_full']}/6 | min-NFE in-set={prim_analysis['fastest_in_min_nfe_set']}/6 | inv={prim_analysis['pairwise_inv']}/{prim_analysis['pairwise_total']} | maxPen={prim_analysis['max_opt_penalty_pct']:.2f}%/{prim_analysis['max_pess_penalty_pct']:.2f}%")
    print(f"SECONDARY ±25% (12 grps): TC={sec_analysis['tie_compatible_full']}/12 | min-NFE in-set={sec_analysis['fastest_in_min_nfe_set']}/12 | inv={sec_analysis['pairwise_inv']}/{sec_analysis['pairwise_total']} | maxPen={sec_analysis['max_opt_penalty_pct']:.2f}%/{sec_analysis['max_pess_penalty_pct']:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
