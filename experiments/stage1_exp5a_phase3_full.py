"""Experiment 5A Phase 3: Full 168-Configuration Analytical Van der Pol Benchmark.

Uses frozen protocol (default: published experiments/logs/exp5a/phase2b/frozen_168_protocol.json).

Historical execution provenance note:
  The original Phase 3 run (20261230T080435Z_exp5a_full_168) enforced single-thread BLAS
  env vars and the 500,000 evaluation cap in the separate untimed diagnostic pass, while
  the timed _solve_once() loop did not wrap an external 60 s watchdog or cap exception.
  No historical measurements were altered. Future executions should pass explicit
  --p1-dir, --protocol, and --output-dir and set CONFIRM_EXP5A_BENCHMARK=1.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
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
from scipy.integrate._ivp import BDF, DOP853, RK45, Radau

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.systems import VanDerPol
from experiments.stage1_exp5a_runner import DiagnosticRHSWrapper, EvaluationCapExceeded

P1_DIR = ROOT_DIR / "experiments" / "logs" / "exp5a" / "phase1"
PROTO_PATH = ROOT_DIR / "experiments" / "logs" / "exp5a" / "phase2b" / "frozen_168_protocol.json"

MU_VALUES = (1, 2, 5, 10, 25, 50, 100)
SOLVER_MAP = {
    "RK45": ("RK45", RK45, False),
    "DOP853": ("DOP853", DOP853, False),
    "Radau_ana": ("Radau", Radau, True),
    "Radau_fd": ("Radau", Radau, False),
    "BDF_ana": ("BDF", BDF, True),
    "BDF_fd": ("BDF", BDF, False),
}
TOL_TIERS = {"primary": (1e-5, 1e-7), "secondary": (1e-7, 1e-9)}
WARMUPS = 20
MEASURED = 15
COMMON_N_PTS = 300
MAX_EVAL_CAP = 500_000
ORDER_SEED = 2026


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def q_lin(vals: list[float], p: float) -> float:
    s = sorted(vals)
    idx = p * (len(s) - 1)
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    return float(s[lo]) if lo == hi else float(s[lo] + (idx - lo) * (s[hi] - s[lo]))


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    nb = float(np.linalg.norm(b))
    return float(np.linalg.norm(a - b) / nb) if nb > 0 else float(np.linalg.norm(a - b))


def trapz_rel_l2(t: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    num = np.trapezoid(np.sum((a - b) ** 2, axis=0), t)
    den = np.trapezoid(np.sum(b ** 2, axis=0), t)
    return float(math.sqrt(max(num, 0.0) / max(den, 1e-30)))


def build_configs(p1_sum: dict[str, Any]) -> list[dict[str, Any]]:
    cfgs = []
    for study in ("5A-I", "5A-II"):
        for tier, (rtol, atol) in TOL_TIERS.items():
            for mu in MU_VALUES:
                cyc = p1_sum["by_mu"][str(mu)]["cycle_discovery"]
                if study == "5A-I":
                    t_span = [0.0, 30.0]
                    y0 = [2.0, 0.0]
                    n_cyc = float(p1_sum["by_mu"][str(mu)]["study_5ai"]["estimated_cycles_in_0_30"])
                else:
                    dur = float(cyc["cycle_t_end"]) - float(cyc["cycle_t_start"])
                    t_span = [0.0, dur]
                    y0 = [float(cyc["y0_cycle"][0]), float(cyc["y0_cycle"][1])]
                    n_cyc = 2.0
                for skey, (method, _, use_ana_jac) in SOLVER_MAP.items():
                    cfgs.append({
                        "config_id": f"e5a_{study.replace('-','').lower()}_{tier}_mu{mu}_{skey.lower()}",
                        "study": study,
                        "tol_tier": tier,
                        "mu": mu,
                        "solver_key": skey,
                        "method": method,
                        "jac_mode": "analytical" if use_ana_jac else ("finite_diff" if method in ("Radau", "BDF") else "none"),
                        "use_ana_jac": use_ana_jac,
                        "t_span": t_span,
                        "y0": y0,
                        "duration": t_span[1] - t_span[0],
                        "cycles": n_cyc,
                        "rtol": rtol,
                        "atol": atol,
                        "num_output_points": COMMON_N_PTS,
                    })
    return cfgs


def run_diagnostic_pass(cfg: dict[str, Any], ref_y: np.ndarray, ref_dense_sol=None) -> dict[str, Any]:
    vdp = VanDerPol(mu=float(cfg["mu"]))
    wrap = DiagnosticRHSWrapper(vdp.rhs, max_evals=MAX_EVAL_CAP)
    t_span = (float(cfg["t_span"][0]), float(cfg["t_span"][1]))
    y0 = np.asarray(cfg["y0"], dtype=np.float64)
    t_eval = np.linspace(t_span[0], t_span[1], COMMON_N_PTS, dtype=np.float64)
    kw: dict[str, Any] = {"method": cfg["method"], "t_eval": t_eval, "rtol": cfg["rtol"], "atol": cfg["atol"]}
    if cfg["use_ana_jac"]:
        kw["jac"] = vdp.jacobian
    try:
        sol = solve_ivp(wrap, t_span, y0, **kw)
    except EvaluationCapExceeded as exc:
        return {
            "status": "STEP_LIMIT_EXCEEDED", "message": str(exc),
            "reported_nfev": None, "actual_rhs_callbacks": wrap.rhs_callbacks,
            "actual_state_vectors_evaluated": wrap.state_vectors_evaluated,
            "hidden_fd_evals": None, "njev": None, "nlu": None, "accepted_steps": None,
            "num_rel_l2": None, "comp_rel_l2": None, "max_abs_diff": None,
            "dense_grid_diag": None,
        }

    # True internal accepted steps via direct solver.step()
    cls = SOLVER_MAP[cfg["solver_key"]][1]
    skw: dict[str, Any] = {"rtol": cfg["rtol"], "atol": cfg["atol"]}
    if cfg["use_ana_jac"]:
        skw["jac"] = vdp.jacobian
    swrap = DiagnosticRHSWrapper(vdp.rhs, max_evals=MAX_EVAL_CAP)
    solver = cls(swrap, t_span[0], y0, t_span[1], **skw)
    steps = 0
    step_ok = True
    try:
        while solver.status == "running":
            if solver.step() is not None:
                step_ok = False
                break
            steps += 1
    except EvaluationCapExceeded:
        step_ok = False

    err_ok = sol.success and sol.y.shape == ref_y.shape and np.all(np.isfinite(sol.y))
    rel = rel_l2(sol.y, ref_y) if err_ok else None
    comp = [rel_l2(sol.y[0], ref_y[0]), rel_l2(sol.y[1], ref_y[1])] if err_ok else None
    max_abs = float(np.max(np.abs(sol.y - ref_y))) if err_ok else None

    dense_diag = None
    if err_ok and ref_dense_sol is not None and cfg["study"] == "5A-II" and cfg["mu"] in (50, 100):
        dkw = {"method": cfg["method"], "dense_output": True, "rtol": cfg["rtol"], "atol": cfg["atol"]}
        if cfg["use_ana_jac"]:
            dkw["jac"] = vdp.jacobian
        sd = solve_ivp(vdp.rhs, t_span, y0, **dkw)
        if sd.success:
            dense_diag = {}
            for n_pts in (2000, 10000, 20000):
                tg = np.linspace(t_span[0], t_span[1], n_pts, dtype=np.float64)
                ya, yr = sd.sol(tg), ref_dense_sol(tg)
                dense_diag[f"n{n_pts}"] = {
                    "rel_l2": rel_l2(ya, yr),
                    "trapz_rel_l2": trapz_rel_l2(tg, ya, yr),
                }

    return {
        "status": "SUCCESS" if sol.success else "SOLVER_FAILED",
        "message": str(sol.message),
        "reported_nfev": int(sol.nfev),
        "actual_rhs_callbacks": int(wrap.rhs_callbacks),
        "actual_state_vectors_evaluated": int(wrap.state_vectors_evaluated),
        "hidden_fd_evals": int(wrap.state_vectors_evaluated - sol.nfev),
        "njev": int(sol.njev),
        "nlu": int(sol.nlu),
        "accepted_steps": int(steps) if step_ok else None,
        "num_rel_l2": rel,
        "comp_rel_l2": comp,
        "max_abs_diff": max_abs,
        "dense_grid_diag": dense_diag,
    }


def analyze_subsets(records: list[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for study in ("5A-I", "5A-II"):
        for tier in ("primary", "secondary"):
            key = f"{study}_{tier}"
            sub = [r for r in records if r["study"] == study and r["tol_tier"] == tier]
            by_ms = {(r["mu"], r["solver_key"]): r for r in sub}
            solvers = list(SOLVER_MAP.keys())

            crossovers = []
            # Explicit min vs implicit min per mu
            exp_wins = []
            imp_wins = []
            for mu in MU_VALUES:
                e_rt = min((by_ms[(mu, s)]["runtime_ms_median"] for s in ("RK45", "DOP853") if by_ms[(mu, s)]["runtime_ms_median"] is not None), default=None)
                i_rt = min((by_ms[(mu, s)]["runtime_ms_median"] for s in ("Radau_ana", "Radau_fd", "BDF_ana", "BDF_fd") if by_ms[(mu, s)]["runtime_ms_median"] is not None), default=None)
                if e_rt is not None and i_rt is not None:
                    (exp_wins if e_rt < i_rt else imp_wins).append(mu)
            for a, b in zip(MU_VALUES[:-1], MU_VALUES[1:]):
                if (a in exp_wins and b in imp_wins) or (a in imp_wins and b in exp_wins):
                    crossovers.append([a, b])

            # Min-NFE vs fastest runtime per mu
            min_nfe_correct = 0
            penalties = []
            full_agree = 0
            for mu in MU_VALUES:
                ok = [by_ms[(mu, s)] for s in solvers if by_ms[(mu, s)]["runtime_ms_median"] is not None and by_ms[(mu, s)]["reported_nfev"] is not None]
                n_rank = [x["solver_key"] for x in sorted(ok, key=lambda x: x["reported_nfev"])]
                r_rank = [x["solver_key"] for x in sorted(ok, key=lambda x: x["runtime_ms_median"])]
                if n_rank == r_rank:
                    full_agree += 1
                if n_rank[0] == r_rank[0]:
                    min_nfe_correct += 1
                pen = 100.0 * (by_ms[(mu, n_rank[0])]["runtime_ms_median"] / by_ms[(mu, r_rank[0])]["runtime_ms_median"] - 1.0)
                penalties.append({"mu": mu, "min_nfe_solver": n_rank[0], "fastest_solver": r_rank[0], "penalty_pct": pen})

            # Hidden FD max
            max_hid_fd = max((r["hidden_fd_evals"] or 0) for r in sub)
            high_iqr = [r["config_id"] for r in sub if r["high_variability_flag"]]
            out[key] = {
                "config_count": len(sub),
                "success_count": sum(1 for r in sub if r["status"] == "SUCCESS"),
                "explicit_faster_mus": exp_wins,
                "implicit_faster_mus": imp_wins,
                "crossover_brackets": crossovers,
                "full_ranking_agree": full_agree,
                "min_nfe_fastest_correct": min_nfe_correct,
                "max_min_nfe_penalty_pct": max(p["penalty_pct"] for p in penalties),
                "mean_min_nfe_penalty_pct": float(statistics.mean(p["penalty_pct"] for p in penalties)),
                "penalties_by_mu": penalties,
                "max_hidden_fd_evals": max_hid_fd,
                "high_iqr_configs": high_iqr,
            }
    return out


def make_plots(out_dir: Path, records: list[dict[str, Any]], analysis: dict[str, Any]) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pdir = out_dir / "plots"
    pdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 180, "font.size": 8.6, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
    solvers = list(SOLVER_MAP.keys())
    colors = dict(zip(solvers, ("#d62728", "#ff7f0e", "#265ba5", "#6baed6", "#00786d", "#74c476")))
    by_stms = {(r["study"], r["tol_tier"], r["mu"], r["solver_key"]): r for r in records}
    gen = []

    def _save(name: str):
        plt.savefig(pdir / name, facecolor="white"); plt.close(); gen.append(name)

    combos = [("5A-I", "primary"), ("5A-I", "secondary"), ("5A-II", "primary"), ("5A-II", "secondary")]

    # 1. Stiffness vs NFE (4 panels)
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2), sharex=True, sharey=True)
    for ax, (st, tr) in zip(axes.flat, combos):
        for s in solvers:
            xs = [m for m in MU_VALUES if by_stms[(st, tr, m, s)]["reported_nfev"] is not None]
            ys = [by_stms[(st, tr, m, s)]["reported_nfev"] for m in xs]
            ax.plot(xs, ys, "o-", color=colors[s], lw=1.6, label=s)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(MU_VALUES, [str(m) for m in MU_VALUES])
        ax.set_title(f"{st} · {tr}"); ax.legend(fontsize=6.8, frameon=True)
    fig.supxlabel("Stiffness parameter μ (log scale)"); fig.supylabel("Reported sol.nfev (log scale)")
    fig.suptitle("Experiment 5A: Stiffness vs Reported NFE (All 168 Configs)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96)); _save("01_mu_vs_nfe_all4.png")

    # 2. Stiffness vs median runtime (4 panels)
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2), sharex=True, sharey=True)
    for ax, (st, tr) in zip(axes.flat, combos):
        for s in solvers:
            xs = [m for m in MU_VALUES if by_stms[(st, tr, m, s)]["runtime_ms_median"] is not None]
            ys = [by_stms[(st, tr, m, s)]["runtime_ms_median"] for m in xs]
            ax.plot(xs, ys, "o-", color=colors[s], lw=1.6, label=s)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(MU_VALUES, [str(m) for m in MU_VALUES])
        ax.set_title(f"{st} · {tr}"); ax.legend(fontsize=6.8, frameon=True)
    fig.supxlabel("Stiffness parameter μ (log scale)"); fig.supylabel("Median runtime (ms, log scale)")
    fig.suptitle("Experiment 5A: Stiffness vs Median CPU Runtime (All 168 Configs)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96)); _save("02_mu_vs_runtime_all4.png")

    # 3. 5A-II explicit vs implicit runtime crossover (primary & secondary)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5), sharey=True)
    for ax, tr in zip(axes, ("primary", "secondary")):
        for s in ("RK45", "DOP853", "Radau_ana", "BDF_ana"):
            ys = [by_stms[("5A-II", tr, m, s)]["runtime_ms_median"] for m in MU_VALUES]
            ax.plot(MU_VALUES, ys, "o-", color=colors[s], lw=2.0, label=s)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(MU_VALUES, [str(m) for m in MU_VALUES])
        ax.set_xlabel("μ"); ax.set_title(f"5A-II Crossover ({tr})"); ax.legend(frameon=True)
    axes[0].set_ylabel("Median runtime (ms, log scale)")
    fig.tight_layout(); _save("03_5aii_crossover.png")

    # 4. NFE vs runtime (4 panels)
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.8))
    for ax, (st, tr) in zip(axes.flat, combos):
        for s in solvers:
            pts = [by_stms[(st, tr, m, s)] for m in MU_VALUES if by_stms[(st, tr, m, s)]["runtime_ms_median"] is not None]
            ax.scatter([p["reported_nfev"] for p in pts], [p["runtime_ms_median"] for p in pts], color=colors[s], s=36, label=s)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(f"{st} · {tr}"); ax.legend(fontsize=6.6, frameon=True)
    fig.supxlabel("Reported NFE (log scale)"); fig.supylabel("Median runtime (ms, log scale)")
    fig.suptitle("NFE vs Runtime Across All Solvers & Stiffness Levels", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96)); _save("04_nfe_vs_runtime_all4.png")

    # 5. Hidden FD evaluations (5A-II primary & secondary)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3), sharey=True)
    for ax, tr in zip(axes, ("primary", "secondary")):
        for s in ("Radau_fd", "BDF_fd"):
            ys = [by_stms[("5A-II", tr, m, s)]["hidden_fd_evals"] for m in MU_VALUES]
            ax.plot(MU_VALUES, ys, "o-", color=colors[s], lw=1.8, label=s)
        ax.set_xscale("log"); ax.set_xticks(MU_VALUES, [str(m) for m in MU_VALUES])
        ax.set_xlabel("μ"); ax.set_title(f"5A-II Hidden FD Evals ({tr})"); ax.legend(frameon=True)
    axes[0].set_ylabel("actual_state_vecs − reported_nfev")
    fig.tight_layout(); _save("05_hidden_fd_evals.png")

    # 6. Analytical vs finite-difference runtime ratio (5A-II)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3), sharey=True)
    for ax, tr in zip(axes, ("primary", "secondary")):
        for base, col in (("Radau", "#265ba5"), ("BDF", "#00786d")):
            ys = [by_stms[("5A-II", tr, m, f"{base}_fd")]["runtime_ms_median"] / by_stms[("5A-II", tr, m, f"{base}_ana")]["runtime_ms_median"] for m in MU_VALUES]
            ax.plot(MU_VALUES, ys, "o-", color=col, lw=1.8, label=f"{base} FD/Ana")
        ax.axhline(1.0, ls="--", color="#b54322"); ax.set_xscale("log"); ax.set_xticks(MU_VALUES, [str(m) for m in MU_VALUES])
        ax.set_xlabel("μ"); ax.set_title(f"5A-II FD/Analytical Ratio ({tr})"); ax.legend(frameon=True)
    axes[0].set_ylabel("RT(FD) / RT(Ana)")
    fig.tight_layout(); _save("06_fd_vs_ana_ratio.png")

    # 7. njev & nlu vs mu (5A-II primary)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
    for s in ("Radau_ana", "Radau_fd", "BDF_ana", "BDF_fd"):
        axes[0].plot(MU_VALUES, [by_stms[("5A-II", "primary", m, s)]["njev"] for m in MU_VALUES], "o-", color=colors[s], label=s)
        axes[1].plot(MU_VALUES, [by_stms[("5A-II", "primary", m, s)]["nlu"] for m in MU_VALUES], "o-", color=colors[s], label=s)
    for ax, yl, tt in zip(axes, ("njev", "nlu"), ("Jacobian Evaluations (5A-II primary)", "LU Factorizations (5A-II primary)")):
        ax.set_xscale("log"); ax.set_xticks(MU_VALUES, [str(m) for m in MU_VALUES]); ax.set_xlabel("μ"); ax.set_ylabel(yl); ax.set_title(tt); ax.legend(fontsize=7.2, frameon=True)
    fig.tight_layout(); _save("07_njev_nlu_vs_mu.png")

    # 8. Error vs runtime (5A-II primary & secondary)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5), sharey=True)
    for ax, tr in zip(axes, ("primary", "secondary")):
        for s in solvers:
            pts = [by_stms[("5A-II", tr, m, s)] for m in MU_VALUES if by_stms[("5A-II", tr, m, s)]["num_rel_l2"] is not None]
            ax.scatter([p["runtime_ms_median"] for p in pts], [p["num_rel_l2"] for p in pts], color=colors[s], s=42, label=s)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Median runtime (ms)"); ax.set_title(f"5A-II Accuracy vs Runtime ({tr})"); ax.legend(fontsize=7.0, frameon=True)
    axes[0].set_ylabel("300-pt unaligned Rel-L2")
    fig.tight_layout(); _save("08_accuracy_vs_runtime_5aii.png")

    # 9. Min-NFE selection penalties (4 panels)
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6), sharey=True)
    for ax, (st, tr) in zip(axes.flat, combos):
        pens = analysis[f"{st}_{tr}"]["penalties_by_mu"]
        ax.bar([str(p["mu"]) for p in pens], [p["penalty_pct"] for p in pens], color="#b54322")
        ax.set_title(f"{st} · {tr}"); ax.set_xlabel("μ")
    fig.supylabel("Min-NFE Runtime Penalty (%)")
    fig.suptitle("Runtime Penalty of Picking the Lowest-Reported-NFE Solver", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96)); _save("09_min_nfe_penalties.png")

    # 10. Runtime per cycle (5A-II primary & secondary)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4), sharey=True)
    for ax, tr in zip(axes, ("primary", "secondary")):
        for s in solvers:
            ys = [by_stms[("5A-II", tr, m, s)]["ms_per_cycle"] for m in MU_VALUES]
            ax.plot(MU_VALUES, ys, "o-", color=colors[s], lw=1.6, label=s)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(MU_VALUES, [str(m) for m in MU_VALUES])
        ax.set_xlabel("μ"); ax.set_title(f"5A-II Runtime per Cycle ({tr})"); ax.legend(fontsize=7.0, frameon=True)
    axes[0].set_ylabel("Median ms / complete cycle")
    fig.tight_layout(); _save("10_runtime_per_cycle_5aii.png")

    return gen


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Experiment 5A Phase 3: Full 168-config runner.")
    ap.add_argument("--p1-dir", type=Path, default=P1_DIR)
    ap.add_argument("--protocol", type=Path, default=PROTO_PATH)
    ap.add_argument("--output-dir", type=Path, default=ROOT_DIR / "runs" / "exp5a_phase3")
    ap.add_argument("--dry-run", action="store_true", help="Validate inputs without running solves.")
    ap.add_argument("--execute-phase3", action="store_true", help="Requires CONFIRM_EXP5A_BENCHMARK=1.")
    args = ap.parse_args(argv)

    p1_dir = args.p1_dir.resolve()
    proto_path = args.protocol.resolve()
    proto_sha = sha256_file(proto_path)
    proto = json.loads(proto_path.read_text(encoding="utf-8"))
    assert int(proto["config_count"]) == 168
    p1_sum = json.loads((p1_dir / "phase1_summary.json").read_text(encoding="utf-8"))
    configs = build_configs(p1_sum)
    assert len(configs) == 168

    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "config_count": len(configs),
            "protocol_sha256": proto_sha,
            "warmups_planned": len(configs) * WARMUPS,
            "measured_planned": len(configs) * MEASURED,
        }, indent=2))
        return 0

    if not args.execute_phase3 or os.environ.get("CONFIRM_EXP5A_BENCHMARK") != "1":
        print("BLOCKED: pass --execute-phase3 with CONFIRM_EXP5A_BENCHMARK=1 to execute.")
        return 2

    t_wall0 = time.perf_counter()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_exp5a_full_168"
    out_dir = args.output_dir.resolve() / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "frozen_168_protocol.json").write_bytes(proto_path.read_bytes())

    # Precompute converged Radau references once (outside timed intervals)
    refs: dict[tuple[str, int], np.ndarray] = {}
    ref_dense: dict[tuple[str, int], Any] = {}
    for cfg in configs:
        key = (cfg["study"], cfg["mu"])
        if key not in refs:
            vdp = VanDerPol(mu=float(cfg["mu"]))
            t_ev = np.linspace(cfg["t_span"][0], cfg["t_span"][1], COMMON_N_PTS, dtype=np.float64)
            sd = solve_ivp(vdp.rhs, tuple(cfg["t_span"]), np.asarray(cfg["y0"], dtype=np.float64),
                           method="Radau", jac=vdp.jacobian, dense_output=True, rtol=1e-12, atol=1e-14)
            assert sd.success
            refs[key] = sd.sol(t_ev)
            ref_dense[key] = sd.sol

    print(f"[Phase 3] Running separate untimed diagnostic passes for {len(configs)} configs...")
    diag_by_id = {c["config_id"]: run_diagnostic_pass(c, refs[(c["study"], c["mu"])], ref_dense[(c["study"], c["mu"])]) for c in configs}

    eligible = [c for c in configs if diag_by_id[c["config_id"]]["status"] == "SUCCESS"]
    cfg_by_id = {c["config_id"]: c for c in configs}
    print(f"[Phase 3] Diagnostic complete: {len(eligible)}/{len(configs)} eligible. Running {WARMUPS} warmups + {MEASURED} interleaved rounds...")

    def _solve_once(cfg: dict[str, Any]) -> tuple[bool, float]:
        vdp = VanDerPol(mu=float(cfg["mu"]))
        t_ev = np.linspace(cfg["t_span"][0], cfg["t_span"][1], COMMON_N_PTS, dtype=np.float64)
        kw: dict[str, Any] = {"method": cfg["method"], "t_eval": t_ev, "rtol": cfg["rtol"], "atol": cfg["atol"]}
        if cfg["use_ana_jac"]:
            kw["jac"] = vdp.jacobian
        t0 = time.perf_counter_ns()
        sol = solve_ivp(vdp.rhs, tuple(cfg["t_span"]), np.asarray(cfg["y0"], dtype=np.float64), **kw)
        return bool(sol.success), (time.perf_counter_ns() - t0) / 1e6

    for cfg in eligible:
        for _ in range(WARMUPS):
            _solve_once(cfg)

    raw_times: dict[str, list[float]] = {c["config_id"]: [] for c in configs}
    exec_log = []
    rng = random.Random(ORDER_SEED)
    for rnd in range(MEASURED):
        order = [c["config_id"] for c in eligible]
        rng.shuffle(order)
        for pos, cid in enumerate(order):
            ok, ms = _solve_once(cfg_by_id[cid])
            if ok:
                raw_times[cid].append(ms)
            exec_log.append({"round": rnd, "pos": pos, "config_id": cid, "ok": ok, "wall_ms": ms})

    records = []
    for cfg in configs:
        cid = cfg["config_id"]
        d = diag_by_id[cid]
        ts = raw_times[cid]
        med = float(statistics.median(ts)) if ts else None
        iqr = float(q_lin(ts, 0.75) - q_lin(ts, 0.25)) if ts else None
        records.append({
            **cfg, **d,
            "raw_runtimes_ms": ts,
            "runtime_ms_median": med,
            "runtime_ms_iqr": iqr,
            "runtime_ms_min": float(min(ts)) if ts else None,
            "runtime_ms_max": float(max(ts)) if ts else None,
            "runtime_iqr_pct": float(100.0 * iqr / med) if (med and med > 0 and iqr is not None) else None,
            "high_variability_flag": bool(med and iqr is not None and (iqr / med) > 0.10),
            "ms_per_reported_nfe": float(med / d["reported_nfev"]) if (med and d["reported_nfev"]) else None,
            "ms_per_actual_vec": float(med / d["actual_state_vectors_evaluated"]) if (med and d["actual_state_vectors_evaluated"]) else None,
            "ms_per_time_unit": float(med / cfg["duration"]) if med else None,
            "ms_per_cycle": float(med / cfg["cycles"]) if (med and cfg["study"] == "5A-II") else None,
        })

    analysis = analyze_subsets(records)
    wall_s = time.perf_counter() - t_wall0

    # Independent in-run audit of counts, parity, and derived metrics
    assert len(records) == 168
    assert len(exec_log) == len(eligible) * MEASURED
    for r in records:
        if r["status"] == "SUCCESS":
            assert len(r["raw_runtimes_ms"]) == MEASURED
            assert r["hidden_fd_evals"] == r["actual_state_vectors_evaluated"] - r["reported_nfev"]

    payload = {
        "schema_version": "exp5a_phase3_full_168_v1",
        "run_id": run_id,
        "frozen_protocol_sha256": proto_sha,
        "wall_total_s": wall_s,
        "order_seed": ORDER_SEED,
        "warmups_per_config": WARMUPS,
        "measured_per_config": MEASURED,
        "config_count": len(records),
        "eligible_count": len(eligible),
        "total_warmups_executed": len(eligible) * WARMUPS,
        "total_measured_executed": len(exec_log),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "subset_analysis": analysis,
        "execution_log": exec_log,
        "records": records,
    }
    (out_dir / "exp5a_full_168_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    cols = ["config_id", "study", "tol_tier", "mu", "solver_key", "jac_mode", "status",
            "reported_nfev", "actual_rhs_callbacks", "actual_state_vectors_evaluated", "hidden_fd_evals",
            "njev", "nlu", "accepted_steps", "runtime_ms_median", "runtime_ms_iqr", "runtime_iqr_pct",
            "high_variability_flag", "ms_per_time_unit", "ms_per_cycle", "num_rel_l2", "max_abs_diff"]
    with (out_dir / "exp5a_full_168_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in records:
            w.writerow({k: r.get(k) for k in cols})

    (out_dir / "phase3_analysis_summary.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    figs = make_plots(out_dir, records, analysis)
    csums = [f"{sha256_file(p)}  {p.relative_to(out_dir).as_posix()}" for p in sorted(out_dir.rglob("*")) if p.is_file() and p.name != "checksums.sha256"]
    (out_dir / "checksums.sha256").write_text("\n".join(csums) + "\n", encoding="utf-8")

    print(f"\n[DONE] Full 168-config Exp 5A saved to {out_dir}")
    print(f"  Wall time: {wall_s:.2f}s | Warmups: {len(eligible)*WARMUPS} | Measured: {len(exec_log)} | Plots: {len(figs)}")
    print(json.dumps(analysis, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
