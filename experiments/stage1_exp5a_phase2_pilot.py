"""Experiment 5A Phase 2: Limited Exploratory Pilot Benchmark (36 configs ONLY).

mu = [1, 25, 100] x {5A-I fixed [0,30], 5A-II shifted [0,dur]} x 6 SciPy solvers.
5 warmups + 7 measured solves per config = 180 warmups + 252 measured = 432 executions.
Separate untimed diagnostic pass records exact RHS callbacks, state-vector evals,
hidden finite-difference calls, njev, nlu, and true internal accepted steps.
Does NOT run the 168-config matrix, neural networks, Exp 5B, or Exp 6.
"""
from __future__ import annotations

import argparse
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.integrate._ivp import BDF, DOP853, RK45, Radau

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.systems import VanDerPol
from experiments.stage1_exp5a_runner import DiagnosticRHSWrapper, EvaluationCapExceeded

P1_DIR = ROOT_DIR / "runs" / "exp5a_phase1" / "20261230T072634Z_exp5a_phase1"
PILOT_MUS = (1, 25, 100)
SOLVER_MAP = {
    "RK45": ("RK45", RK45, False),
    "DOP853": ("DOP853", DOP853, False),
    "Radau_ana": ("Radau", Radau, True),
    "Radau_fd": ("Radau", Radau, False),
    "BDF_ana": ("BDF", BDF, True),
    "BDF_fd": ("BDF", BDF, False),
}
RTOL, ATOL = 1e-5, 1e-7
WARMUPS, MEASURED = 5, 7
MAX_EVAL_CAP = 500_000
SOLVE_TIMEOUT_S = 60.0
COMMON_N_PTS = 300
ORDER_SEED = 2026


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def quantile_linear(vals: list[float], p: float) -> float:
    s = sorted(vals)
    idx = p * (len(s) - 1)
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    return float(s[lo]) if lo == hi else float(s[lo] + (idx - lo) * (s[hi] - s[lo]))


def build_pilot_configs(p1_sum: dict[str, Any]) -> list[dict[str, Any]]:
    cfgs = []
    for study in ("5A-I", "5A-II"):
        for mu in PILOT_MUS:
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
                    "config_id": f"p5a_{study.replace('-','').lower()}_mu{mu}_{skey.lower()}",
                    "study": study,
                    "mu": mu,
                    "solver_key": skey,
                    "method": method,
                    "jac_mode": "analytical" if use_ana_jac else ("finite_diff" if method in ("Radau", "BDF") else "none"),
                    "use_ana_jac": use_ana_jac,
                    "t_span": t_span,
                    "y0": y0,
                    "duration": t_span[1] - t_span[0],
                    "cycles": n_cyc,
                    "rtol": RTOL,
                    "atol": ATOL,
                    "num_output_points": COMMON_N_PTS,
                })
    return cfgs


def run_diagnostic_pass(cfg: dict[str, Any], ref_y: np.ndarray) -> dict[str, Any]:
    """Separate untimed diagnostic pass: exact RHS callbacks, state vectors, njev, nlu, steps, accuracy."""
    vdp = VanDerPol(mu=float(cfg["mu"]))
    wrap = DiagnosticRHSWrapper(vdp.rhs, max_evals=MAX_EVAL_CAP)
    t_span = (float(cfg["t_span"][0]), float(cfg["t_span"][1]))
    y0 = np.asarray(cfg["y0"], dtype=np.float64)
    t_eval = np.linspace(t_span[0], t_span[1], COMMON_N_PTS, dtype=np.float64)
    kwargs: dict[str, Any] = {"method": cfg["method"], "t_eval": t_eval, "rtol": RTOL, "atol": ATOL}
    if cfg["use_ana_jac"]:
        kwargs["jac"] = vdp.jacobian

    try:
        sol = solve_ivp(wrap, t_span, y0, **kwargs)
    except EvaluationCapExceeded as exc:
        return {
            "status": "STEP_LIMIT_EXCEEDED",
            "message": str(exc),
            "actual_rhs_callbacks": wrap.rhs_callbacks,
            "actual_state_vectors_evaluated": wrap.state_vectors_evaluated,
            "reported_nfev": None, "hidden_fd_evals": None, "njev": None, "nlu": None,
            "accepted_steps": None, "num_rel_l2": None, "comp_rel_l2": None, "max_abs_diff": None,
            "step_size_min": None, "step_size_median": None, "step_size_max": None,
        }

    # Separate direct solver.step() loop for true internal accepted steps & step sizes
    cls = SOLVER_MAP[cfg["solver_key"]][1]
    skw: dict[str, Any] = {"rtol": RTOL, "atol": ATOL}
    if cfg["use_ana_jac"]:
        skw["jac"] = vdp.jacobian
    step_wrap = DiagnosticRHSWrapper(vdp.rhs, max_evals=MAX_EVAL_CAP)
    solver = cls(step_wrap, t_span[0], y0, t_span[1], **skw)
    ts_int = [t_span[0]]
    step_ok = True
    try:
        while solver.status == "running":
            msg = solver.step()
            if msg is not None:
                step_ok = False
                break
            ts_int.append(float(solver.t))
    except EvaluationCapExceeded:
        step_ok = False
    dts = np.diff(ts_int) if len(ts_int) >= 2 else np.array([])

    diff = sol.y - ref_y
    nref = float(np.linalg.norm(ref_y))
    rel_l2 = float(np.linalg.norm(diff) / nref) if (sol.success and sol.y.shape == ref_y.shape and nref > 0) else None
    comp = [
        float(np.linalg.norm(diff[c]) / float(np.linalg.norm(ref_y[c])))
        for c in (0, 1)
    ] if rel_l2 is not None else None
    max_abs = float(np.max(np.abs(diff))) if rel_l2 is not None else None

    return {
        "status": "SUCCESS" if sol.success else "SOLVER_FAILED",
        "message": str(sol.message),
        "reported_nfev": int(sol.nfev),
        "actual_rhs_callbacks": int(wrap.rhs_callbacks),
        "actual_state_vectors_evaluated": int(wrap.state_vectors_evaluated),
        "hidden_fd_evals": int(wrap.state_vectors_evaluated - sol.nfev),
        "njev": int(sol.njev),
        "nlu": int(sol.nlu),
        "accepted_steps": int(len(ts_int) - 1) if step_ok else None,
        "step_size_min": float(np.min(dts)) if len(dts) else None,
        "step_size_median": float(np.median(dts)) if len(dts) else None,
        "step_size_max": float(np.max(dts)) if len(dts) else None,
        "num_rel_l2": rel_l2,
        "comp_rel_l2": comp,
        "max_abs_diff": max_abs,
    }


def make_10_plots(out_dir: Path, records: list[dict[str, Any]], p1_sum: dict[str, Any]) -> list[str]:
    pdir = out_dir / "plots"
    pdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 180, "font.size": 8.9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
    solvers = list(SOLVER_MAP.keys())
    colors = dict(zip(solvers, ("#d62728", "#ff7f0e", "#265ba5", "#6baed6", "#00786d", "#74c476")))
    by_smu = {(r["study"], r["mu"], r["solver_key"]): r for r in records}
    gen = []

    def _save(name: str):
        plt.savefig(pdir / name, facecolor="white"); plt.close(); gen.append(name)

    # 1. mu vs NFE (reported)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4), sharey=True)
    for ax, st in zip(axes, ("5A-I", "5A-II")):
        for s in solvers:
            xs = [m for m in PILOT_MUS if by_smu[(st, m, s)]["reported_nfev"] is not None]
            ys = [by_smu[(st, m, s)]["reported_nfev"] for m in xs]
            if xs: ax.plot(xs, ys, "o-", color=colors[s], lw=1.6, label=s)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(PILOT_MUS, [str(m) for m in PILOT_MUS])
        ax.set_title(f"{st}: Reported NFE vs μ"); ax.set_xlabel("μ"); ax.legend(fontsize=7.2, frameon=True)
    axes[0].set_ylabel("Reported sol.nfev (log scale)"); fig.tight_layout(); _save("01_mu_vs_nfe.png")

    # 2. mu vs median runtime
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4), sharey=True)
    for ax, st in zip(axes, ("5A-I", "5A-II")):
        for s in solvers:
            xs = [m for m in PILOT_MUS if by_smu[(st, m, s)]["runtime_ms_median"] is not None]
            ys = [by_smu[(st, m, s)]["runtime_ms_median"] for m in xs]
            if xs: ax.plot(xs, ys, "o-", color=colors[s], lw=1.6, label=s)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(PILOT_MUS, [str(m) for m in PILOT_MUS])
        ax.set_title(f"{st}: Median Runtime vs μ"); ax.set_xlabel("μ"); ax.legend(fontsize=7.2, frameon=True)
    axes[0].set_ylabel("Median runtime (ms, log scale)"); fig.tight_layout(); _save("02_mu_vs_runtime.png")

    # 3. Reported vs actual state-vector evals (5A-II)
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    sub = [r for r in records if r["study"] == "5A-II" and r["solver_key"] in ("Radau_fd", "BDF_fd") and r["reported_nfev"] is not None]
    x = np.arange(len(sub))
    ax.bar(x - 0.18, [r["reported_nfev"] for r in sub], 0.35, label="Reported sol.nfev", color="#265ba5")
    ax.bar(x + 0.18, [r["actual_state_vectors_evaluated"] for r in sub], 0.35, label="Actual state vectors evaluated", color="#b54322")
    ax.set_xticks(x, [f"{r['solver_key']}\nμ={r['mu']}" for r in sub])
    ax.set_ylabel("Evaluations"); ax.set_title("5A-II Finite-Difference Solvers: Reported vs Actual RHS Evaluations")
    ax.legend(frameon=True); fig.tight_layout(); _save("03_reported_vs_actual_rhs.png")

    # 4. Jacobian evals (njev) and LU factorizations (nlu) in 5A-II
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
    imp = [r for r in records if r["study"] == "5A-II" and r["solver_key"].startswith(("Radau", "BDF")) and r["njev"] is not None]
    x = np.arange(len(imp))
    axes[0].bar(x, [r["njev"] for r in imp], color=[colors[r["solver_key"]] for r in imp])
    axes[0].set_xticks(x, [f"{r['solver_key']}\nμ={r['mu']}" for r in imp], rotation=35, fontsize=6.8)
    axes[0].set_ylabel("njev"); axes[0].set_title("Jacobian Evaluations (5A-II)")
    axes[1].bar(x, [r["nlu"] for r in imp], color=[colors[r["solver_key"]] for r in imp])
    axes[1].set_xticks(x, [f"{r['solver_key']}\nμ={r['mu']}" for r in imp], rotation=35, fontsize=6.8)
    axes[1].set_ylabel("nlu"); axes[1].set_title("LU Factorizations (5A-II)")
    fig.tight_layout(); _save("04_njev_and_nlu.png")

    # 5. NFE vs runtime (both studies separated by subplot)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    for ax, st in zip(axes, ("5A-I", "5A-II")):
        for s in solvers:
            pts = [by_smu[(st, m, s)] for m in PILOT_MUS if by_smu[(st, m, s)]["runtime_ms_median"] is not None and by_smu[(st, m, s)]["reported_nfev"] is not None]
            if pts:
                ax.scatter([p["reported_nfev"] for p in pts], [p["runtime_ms_median"] for p in pts], color=colors[s], s=55, label=s)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Reported NFE"); ax.set_ylabel("Median runtime (ms)")
        ax.set_title(f"{st}: NFE vs Runtime"); ax.legend(fontsize=7.2, frameon=True)
    fig.tight_layout(); _save("05_nfe_vs_runtime.png")

    # 6. Numerical error vs runtime
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    for ax, st in zip(axes, ("5A-I", "5A-II")):
        for s in solvers:
            pts = [by_smu[(st, m, s)] for m in PILOT_MUS if by_smu[(st, m, s)]["runtime_ms_median"] is not None and by_smu[(st, m, s)]["num_rel_l2"] is not None]
            if pts:
                ax.scatter([p["runtime_ms_median"] for p in pts], [p["num_rel_l2"] for p in pts], color=colors[s], s=55, label=s)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Median runtime (ms)"); ax.set_ylabel("Numerical Rel-L2 vs Radau ref")
        ax.set_title(f"{st}: Error vs Runtime"); ax.legend(fontsize=7.2, frameon=True)
    fig.tight_layout(); _save("06_error_vs_runtime.png")

    # 7. Analytical vs finite-difference Jacobian runtime ratio (5A-II)
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    labels, ratios = [], []
    for base in ("Radau", "BDF"):
        for mu in PILOT_MUS:
            ra = by_smu[("5A-II", mu, f"{base}_ana")]["runtime_ms_median"]
            rf = by_smu[("5A-II", mu, f"{base}_fd")]["runtime_ms_median"]
            if ra and rf:
                labels.append(f"{base}\nμ={mu}"); ratios.append(rf / ra)
    ax.bar(labels, ratios, color="#265ba5"); ax.axhline(1.0, ls="--", color="#b54322")
    ax.set_ylabel("RT(finite-diff) / RT(analytical)"); ax.set_title("5A-II Jacobian Strategy Runtime Ratio (>1 = FD slower)")
    fig.tight_layout(); _save("07_analytical_vs_fd_jacobian.png")

    # 8. Fixed vs comparable-cycle runtime (mu=100)
    fig, ax = plt.subplots(figsize=(9.2, 4.3))
    x = np.arange(len(solvers))
    y1 = [by_smu[("5A-I", 100, s)]["runtime_ms_median"] or 0.0 for s in solvers]
    y2 = [by_smu[("5A-II", 100, s)]["runtime_ms_median"] or 0.0 for s in solvers]
    ax.bar(x - 0.18, y1, 0.35, label="5A-I fixed [0,30] (0.18 cycle)", color="#8aa0b4")
    ax.bar(x + 0.18, y2, 0.35, label="5A-II shifted (2 full cycles)", color="#b54322")
    ax.set_xticks(x, solvers); ax.set_yscale("log"); ax.set_ylabel("Median runtime (ms, log scale)")
    ax.set_title("μ = 100: Fixed Horizon vs Comparable 2-Cycle Runtime"); ax.legend(frameon=True)
    fig.tight_layout(); _save("08_fixed_vs_comparable_cycle.png")

    # 9. Raw timing distributions (5A-II mu=25)
    fig, ax = plt.subplots(figsize=(9.2, 4.3))
    vals = [by_smu[("5A-II", 25, s)]["raw_runtimes_ms"] for s in solvers if by_smu[("5A-II", 25, s)]["raw_runtimes_ms"]]
    lbls = [s for s in solvers if by_smu[("5A-II", 25, s)]["raw_runtimes_ms"]]
    ax.boxplot(vals, tick_labels=lbls, showfliers=True)
    ax.set_ylabel("Raw solve runtime (ms)"); ax.set_title("5A-II μ = 25 Raw Timing Distributions (n = 7)")
    fig.tight_layout(); _save("09_raw_timing_distributions.png")

    # 10. BDF mu=100 transition & error diagnostics
    vdp = VanDerPol(mu=100.0)
    cyc = p1_sum["by_mu"]["100"]["cycle_discovery"]
    dur = float(cyc["cycle_t_end"]) - float(cyc["cycle_t_start"])
    y0 = np.asarray(cyc["y0_cycle"], dtype=np.float64)
    t_ev = np.linspace(0.0, dur, 300, dtype=np.float64)
    sr = solve_ivp(vdp.rhs, (0.0, dur), y0, method="Radau", jac=vdp.jacobian, t_eval=t_ev, rtol=1e-12, atol=1e-14)
    sb = solve_ivp(vdp.rhs, (0.0, dur), y0, method="BDF", jac=vdp.jacobian, t_eval=t_ev, rtol=RTOL, atol=ATOL)
    fig, axes = plt.subplots(2, 1, figsize=(10.8, 5.4), sharex=True)
    axes[0].plot(t_ev, sr.y[0], color="black", lw=1.6, label="Radau ref (1e-12/1e-14)")
    axes[0].plot(t_ev, sb.y[0], color="#b54322", ls="--", lw=1.4, label="BDF (1e-5/1e-7)")
    axes[0].set_ylabel("Position y1"); axes[0].legend(frameon=True)
    axes[1].plot(t_ev, np.linalg.norm(sb.y - sr.y, axis=0) + 1e-12, color="#b54322", lw=1.5)
    axes[1].set_yscale("log"); axes[1].set_ylabel("||BDF − Radau||₂"); axes[1].set_xlabel("Shifted time t")
    fig.suptitle("5A-II μ = 100: BDF (1e-5/1e-7) Phase-Lag Error Against Radau Reference", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94)); _save("10_bdf_mu100_error_diag.png")
    return gen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--execute-pilot", action="store_true")
    args = ap.parse_args()

    p1_sum = json.loads((P1_DIR / "phase1_summary.json").read_text(encoding="utf-8"))
    configs = build_pilot_configs(p1_sum)
    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "config_count": len(configs),
            "warmups": len(configs) * WARMUPS,
            "measured": len(configs) * MEASURED,
            "total_pilot_executions": len(configs) * (WARMUPS + MEASURED),
            "mus": list(PILOT_MUS),
            "solvers": list(SOLVER_MAP.keys()),
            "rtol": RTOL, "atol": ATOL,
        }, indent=2))
        return 0

    if not args.execute_pilot:
        ap.print_help(); return 0

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_exp5a_phase2_pilot"
    out_dir = ROOT_DIR / "runs" / "exp5a_phase2_pilot" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all_0 = time.perf_counter()

    # Load exact Radau references (5A-I directly; 5A-II shifted via Radau 1e-12/1e-14)
    refs: dict[tuple[str, int], np.ndarray] = {}
    for cfg in configs:
        key = (cfg["study"], cfg["mu"])
        if key not in refs:
            vdp = VanDerPol(mu=float(cfg["mu"]))
            t_ev = np.linspace(cfg["t_span"][0], cfg["t_span"][1], COMMON_N_PTS, dtype=np.float64)
            sr = solve_ivp(vdp.rhs, tuple(cfg["t_span"]), np.asarray(cfg["y0"], dtype=np.float64),
                           method="Radau", jac=vdp.jacobian, t_eval=t_ev, rtol=1e-12, atol=1e-14)
            assert sr.success
            refs[key] = sr.y

    # Separate untimed diagnostic passes
    diag_by_id: dict[str, dict[str, Any]] = {}
    for cfg in configs:
        diag_by_id[cfg["config_id"]] = run_diagnostic_pass(cfg, refs[(cfg["study"], cfg["mu"])])

    # Timed pilot: warmups (5 each) + randomized interleaved rounds (7 each)
    raw_times: dict[str, list[float]] = {c["config_id"]: [] for c in configs}
    cfg_by_id = {c["config_id"]: c for c in configs}
    exec_log = []

    def _run_once(cfg: dict[str, Any]) -> tuple[bool, float]:
        vdp = VanDerPol(mu=float(cfg["mu"]))
        t_ev = np.linspace(cfg["t_span"][0], cfg["t_span"][1], COMMON_N_PTS, dtype=np.float64)
        kw: dict[str, Any] = {"method": cfg["method"], "t_eval": t_ev, "rtol": RTOL, "atol": ATOL}
        if cfg["use_ana_jac"]:
            kw["jac"] = vdp.jacobian
        t0 = time.perf_counter_ns()
        sol = solve_ivp(vdp.rhs, tuple(cfg["t_span"]), np.asarray(cfg["y0"], dtype=np.float64), **kw)
        dt_ms = (time.perf_counter_ns() - t0) / 1e6
        return bool(sol.success), dt_ms

    # Only time configs that did not exceed the evaluation cap in diagnostic pass
    eligible = [c for c in configs if diag_by_id[c["config_id"]]["status"] == "SUCCESS"]
    for cfg in eligible:
        for _ in range(WARMUPS):
            _run_once(cfg)

    rng = random.Random(ORDER_SEED)
    for rnd in range(MEASURED):
        order = [c["config_id"] for c in eligible]
        rng.shuffle(order)
        for pos, cid in enumerate(order):
            ok, ms = _run_once(cfg_by_id[cid])
            if ok:
                raw_times[cid].append(ms)
            exec_log.append({"round": rnd, "pos": pos, "config_id": cid, "ok": ok, "wall_ms": ms})

    records = []
    for cfg in configs:
        cid = cfg["config_id"]
        d = diag_by_id[cid]
        times = raw_times[cid]
        med = float(statistics.median(times)) if times else None
        iqr = float(quantile_linear(times, 0.75) - quantile_linear(times, 0.25)) if times else None
        records.append({
            **cfg, **d,
            "raw_runtimes_ms": times,
            "runtime_ms_median": med,
            "runtime_ms_iqr": iqr,
            "runtime_iqr_pct": float(100.0 * iqr / med) if (med and med > 0 and iqr is not None) else None,
            "high_variability_flag": bool(med and iqr is not None and (iqr / med) > 0.10),
            "ms_per_reported_nfe": float(med / d["reported_nfev"]) if (med and d["reported_nfev"]) else None,
            "ms_per_actual_vec": float(med / d["actual_state_vectors_evaluated"]) if (med and d["actual_state_vectors_evaluated"]) else None,
            "ms_per_time_unit": float(med / cfg["duration"]) if med else None,
            "ms_per_cycle": float(med / cfg["cycles"]) if (med and cfg["study"] == "5A-II") else None,
        })

    wall_total_s = time.perf_counter() - t_all_0
    payload = {
        "schema_version": "exp5a_phase2_pilot_v1",
        "run_id": run_id,
        "wall_total_s": wall_total_s,
        "order_seed": ORDER_SEED,
        "warmups_per_config": WARMUPS,
        "measured_per_config": MEASURED,
        "config_count": len(configs),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "source_phase1_dir": P1_DIR.relative_to(ROOT_DIR).as_posix(),
        "execution_log": exec_log,
        "records": records,
    }
    (out_dir / "exp5a_pilot_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    cols = ["config_id", "study", "mu", "solver_key", "jac_mode", "status", "reported_nfev",
            "actual_rhs_callbacks", "actual_state_vectors_evaluated", "hidden_fd_evals", "njev", "nlu",
            "accepted_steps", "runtime_ms_median", "runtime_iqr_pct", "ms_per_time_unit", "ms_per_cycle",
            "num_rel_l2", "max_abs_diff"]
    with (out_dir / "exp5a_pilot_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in records:
            w.writerow({k: r.get(k) for k in cols})

    figs = make_10_plots(out_dir, records, p1_sum)
    csums = [f"{sha256_file(p)}  {p.relative_to(out_dir).as_posix()}" for p in sorted(out_dir.rglob("*")) if p.is_file() and p.name != "checksums.sha256"]
    (out_dir / "checksums.sha256").write_text("\n".join(csums) + "\n", encoding="utf-8")
    print(f"[DONE] Pilot saved to {out_dir} in {wall_total_s:.2f}s | {len(figs)} plots")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
