"""Experiment 5A Phase 1: Untimed Reference Generation, Cycle Discovery,
Reference Convergence Verification, Analytical Stiffness Diagnostics & 8 Plots.

Strictly NO timed benchmarks, NO warmups, NO 168-config matrix, NO training.
Saves all outputs in an isolated timestamped directory under runs/exp5a_phase1/.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Enforce single-thread BLAS/OMP before importing numpy/scipy
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.integrate import solve_ivp

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.systems import VanDerPol

MU_VALUES: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0)
FIXED_Y0 = np.array([2.0, 0.0], dtype=np.float64)
FIXED_T_SPAN = (0.0, 30.0)
COMMON_N_PTS = 300
DENSE_DIAG_PTS = 2000

REF_RTOL = 1e-12
REF_ATOL = 1e-14
TIGHT_RTOL = 5e-14  # SciPy enforces rtol >= ~100*eps (~2.22e-14)
TIGHT_ATOL = 1e-14
REF_ACCEPT_REL_L2 = 1e-9

CYCLE_PERIOD_REL_TOL = 1e-4
CYCLE_STATE_REL_TOL = 1e-4
TARGET_COMPLETE_CYCLES = 2


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info() -> dict[str, Any]:
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT_DIR, text=True).strip()
        branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT_DIR, text=True).strip()
        return {"branch": branch, "head_commit": head}
    except Exception as exc:
        return {"error": str(exc)}


def err_metrics(y_test: np.ndarray, y_ref: np.ndarray) -> dict[str, Any]:
    diff = y_test - y_ref
    norm_ref = float(np.linalg.norm(y_ref))
    rel_l2 = float(np.linalg.norm(diff) / norm_ref) if norm_ref > 0 else float(np.linalg.norm(diff))
    comp_rel_l2 = []
    for c in range(y_ref.shape[0]):
        nr = float(np.linalg.norm(y_ref[c]))
        comp_rel_l2.append(float(np.linalg.norm(diff[c]) / nr) if nr > 0 else float(np.linalg.norm(diff[c])))
    return {
        "rel_l2": rel_l2,
        "component_rel_l2": comp_rel_l2,
        "max_abs_diff": float(np.max(np.abs(diff))),
        "mse": float(np.mean(diff ** 2)),
    }


def make_crossing_event(direction: float):
    def ev(t: float, y: np.ndarray) -> float:
        return float(y[0])
    ev.direction = direction
    ev.terminal = False
    return ev


def detect_crossings_exact(vdp: VanDerPol, t_span: tuple[float, float], y0: np.ndarray, rtol=REF_RTOL, atol=REF_ATOL):
    ev_rise = make_crossing_event(1.0)
    ev_fall = make_crossing_event(-1.0)
    sol = solve_ivp(
        vdp.rhs, t_span, y0, method="Radau", jac=vdp.jacobian,
        rtol=rtol, atol=atol, events=[ev_rise, ev_fall], dense_output=False,
    )
    if not sol.success:
        raise RuntimeError(f"Event solve failed for mu={vdp.mu}: {sol.message}")
    return sol


def discover_cycles(vdp: VanDerPol) -> dict[str, Any]:
    """Adaptive window expansion until >= 2 consecutive converged cycles are found."""
    window = max(35.0, 4.0 * vdp.mu)
    max_window = max(500.0, 25.0 * vdp.mu)
    attempts = 0
    while window <= max_window and attempts < 8:
        attempts += 1
        sol = detect_crossings_exact(vdp, (0.0, window), FIXED_Y0)
        t_rise = np.asarray(sol.t_events[0], dtype=np.float64)
        y_rise = np.asarray(sol.y_events[0], dtype=np.float64)
        t_fall = np.asarray(sol.t_events[1], dtype=np.float64)
        if len(t_rise) >= 5:
            periods = np.diff(t_rise)
            period_rel_changes = [
                float(abs(periods[i] - periods[i - 1]) / periods[i])
                for i in range(1, len(periods))
            ]
            return_state_rel_diffs = [
                float(abs(y_rise[i + 1, 1] - y_rise[i, 1]) / max(abs(y_rise[i, 1]), 1e-12))
                for i in range(len(t_rise) - 1)
            ]
            # Find first index k >= 1 where period change and return-state diff converge
            chosen_k = None
            for k in range(1, len(t_rise) - TARGET_COMPLETE_CYCLES):
                p_chg = abs(periods[k] - periods[k - 1]) / periods[k]
                p_chg_next = abs(periods[k + 1] - periods[k]) / periods[k + 1]
                s_diff = abs(y_rise[k + 1, 1] - y_rise[k, 1]) / max(abs(y_rise[k, 1]), 1e-12)
                s_diff_next = abs(y_rise[k + 2, 1] - y_rise[k + 1, 1]) / max(abs(y_rise[k + 1, 1]), 1e-12)
                if max(p_chg, p_chg_next) <= CYCLE_PERIOD_REL_TOL and max(s_diff, s_diff_next) <= CYCLE_STATE_REL_TOL:
                    chosen_k = k
                    break
            if chosen_k is not None:
                t_start = float(t_rise[chosen_k])
                t_end = float(t_rise[chosen_k + TARGET_COMPLETE_CYCLES])
                y0_cycle = y_rise[chosen_k].copy()
                # Also compute exact period estimate from selected 2 cycles
                sel_periods = [float(periods[chosen_k]), float(periods[chosen_k + 1])]
                mean_period = float(np.mean(sel_periods))
                return {
                    "status": "CONVERGED",
                    "attempts": attempts,
                    "search_window_end": float(window),
                    "rising_crossing_times": [float(x) for x in t_rise],
                    "rising_crossing_states": [[float(v) for v in row] for row in y_rise],
                    "falling_crossing_times": [float(x) for x in t_fall],
                    "periods": [float(p) for p in periods],
                    "period_rel_changes": period_rel_changes,
                    "return_state_rel_diffs_y2": return_state_rel_diffs,
                    "selected_start_idx": int(chosen_k),
                    "transient_duration": t_start,
                    "cycle_t_start": t_start,
                    "cycle_t_end": t_end,
                    "cycle_duration": float(t_end - t_start),
                    "y0_cycle": [float(y0_cycle[0]), float(y0_cycle[1])],
                    "mean_period": mean_period,
                    "selected_periods": sel_periods,
                    "selected_period_rel_change": float(abs(sel_periods[1] - sel_periods[0]) / sel_periods[1]),
                    "selected_return_state_rel_diff_y2": float(return_state_rel_diffs[chosen_k]),
                    "asymptotic_period_formula_ref": float((3.0 - 2.0 * math.log(2.0)) * vdp.mu),
                    "ref_search_nfev": int(sol.nfev),
                    "ref_search_njev": int(sol.njev),
                    "ref_search_nlu": int(sol.nlu),
                }
        window *= 1.6
    return {
        "status": "CYCLE_CONVERGENCE_FAILED",
        "attempts": attempts,
        "last_search_window_end": float(window),
    }


def spectral_diagnostics(vdp: VanDerPol, t: np.ndarray, y_cols: np.ndarray) -> dict[str, Any]:
    """y_cols shape (2, N)."""
    radii = []
    re_vals = []
    im_abs = []
    fast_taus = []
    gated_ratios = []
    complex_cnt = 0
    for j in range(y_cols.shape[1]):
        jmat = vdp.jacobian(float(t[j]), y_cols[:, j])
        eigs = np.linalg.eigvals(jmat)
        abs_e = np.abs(eigs)
        rho = float(np.max(abs_e))
        min_e = float(np.min(abs_e))
        radii.append(rho)
        re_vals.extend([float(np.real(e)) for e in eigs])
        max_im = float(np.max(np.abs(np.imag(eigs))))
        im_abs.append(max_im)
        if max_im > 1e-7:
            complex_cnt += 1
        if rho > 1e-12:
            fast_taus.append(1.0 / rho)
        # Gate near-zero eigenvalues (> 1e-2) to avoid misleading ratio spikes
        if min_e > 1e-2:
            gated_ratios.append(rho / min_e)
    r_arr = np.asarray(radii, dtype=np.float64)
    return {
        "n_samples": int(len(t)),
        "real_min": float(np.min(re_vals)),
        "real_max": float(np.max(re_vals)),
        "max_abs_imag": float(np.max(im_abs)),
        "fraction_complex": float(complex_cnt / len(t)),
        "spectral_radius_min": float(np.min(r_arr)),
        "spectral_radius_median": float(np.median(r_arr)),
        "spectral_radius_p95": float(np.percentile(r_arr, 95)),
        "spectral_radius_max": float(np.max(r_arr)),
        "fastest_timescale_tau_min": float(min(fast_taus)) if fast_taus else None,
        "gated_eig_ratio_max_min_gt_1e2": float(max(gated_ratios)) if gated_ratios else None,
        "gated_eig_ratio_median_min_gt_1e2": float(np.median(gated_ratios)) if gated_ratios else None,
        "gated_ratio_valid_count": int(len(gated_ratios)),
        "max_abs_y2": float(np.max(np.abs(y_cols[1]))),
    }


def _safe_solve(name: str, vdp: VanDerPol, method: str, t_span, y0, t_eval, rtol, atol, use_jac=True):
    kwargs = {"method": method, "t_eval": t_eval, "rtol": rtol, "atol": atol}
    if use_jac and method in ("Radau", "BDF"):
        kwargs["jac"] = vdp.jacobian
    sol = solve_ivp(vdp.rhs, t_span, y0, **kwargs)
    return name, sol


def solve_ref_suite(vdp: VanDerPol, t_span: tuple[float, float], y0: np.ndarray, t_eval: np.ndarray) -> dict[str, Any]:
    """Run primary Radau, independent BDF, independent LSODA, and refined Radau.
    Preserves solver failures cleanly without crashing or silently relaxing thresholds.
    """
    _, s_radau = _safe_solve("Radau", vdp, "Radau", t_span, y0, t_eval, REF_RTOL, REF_ATOL)
    if not s_radau.success:
        raise RuntimeError(f"Primary Radau reference failed for mu={vdp.mu} t_span={t_span}: {s_radau.message}")

    _, s_bdf = _safe_solve("BDF", vdp, "BDF", t_span, y0, t_eval, REF_RTOL, REF_ATOL)
    _, s_lsoda = _safe_solve("LSODA", vdp, "LSODA", t_span, y0, t_eval, REF_RTOL, REF_ATOL, use_jac=False)
    _, s_tight = _safe_solve("Radau_tight", vdp, "Radau", t_span, y0, t_eval, TIGHT_RTOL, TIGHT_ATOL)

    def _compare(sol):
        if not sol.success or sol.y.shape != s_radau.y.shape or not np.all(np.isfinite(sol.y)):
            return {"status": "FAILED", "message": sol.message, "rel_l2": None, "max_abs_diff": None}
        m = err_metrics(sol.y, s_radau.y)
        m["status"] = "SUCCESS"
        return m

    m_bdf = _compare(s_bdf)
    m_lsoda = _compare(s_lsoda)
    m_tight = _compare(s_tight)

    # Crossing timing agreement check (rising & falling events)
    ev_r = make_crossing_event(1.0)
    ev_f = make_crossing_event(-1.0)
    e_rad = solve_ivp(vdp.rhs, t_span, y0, method="Radau", jac=vdp.jacobian, rtol=REF_RTOL, atol=REF_ATOL, events=[ev_r, ev_f])
    e_bdf = solve_ivp(vdp.rhs, t_span, y0, method="BDF", jac=vdp.jacobian, rtol=REF_RTOL, atol=REF_ATOL, events=[ev_r, ev_f])
    max_cross_diff = None
    if e_bdf.success and len(e_rad.t_events[0]) == len(e_bdf.t_events[0]) and len(e_rad.t_events[0]) > 0:
        max_cross_diff = float(np.max(np.abs(e_rad.t_events[0] - e_bdf.t_events[0])))

    # Rapid-transition agreement: top 5% |y2| points
    rt_rel_l2 = None
    if m_bdf["status"] == "SUCCESS":
        thresh = float(np.percentile(np.abs(s_radau.y[1]), 95))
        mask = np.abs(s_radau.y[1]) >= thresh
        rt_rel_l2 = float(np.linalg.norm(s_bdf.y[:, mask] - s_radau.y[:, mask]) / max(np.linalg.norm(s_radau.y[:, mask]), 1e-12))

    # Strict acceptance gate (NEVER silently relaxed)
    bdf_ok = (m_bdf["status"] == "SUCCESS" and m_bdf["rel_l2"] <= REF_ACCEPT_REL_L2)
    tight_ok = (m_tight["status"] == "SUCCESS" and m_tight["rel_l2"] <= REF_ACCEPT_REL_L2)
    accepted = bdf_ok and tight_ok
    return {
        "radau_y": s_radau.y,
        "bdf_y": s_bdf.y if s_bdf.success else None,
        "lsoda_y": s_lsoda.y if s_lsoda.success else None,
        "tight_y": s_tight.y if s_tight.success else None,
        "metrics": {
            "radau_vs_bdf": m_bdf,
            "radau_vs_lsoda": m_lsoda,
            "radau_vs_radau_tight": m_tight,
            "max_rising_crossing_diff_radau_vs_bdf": max_cross_diff,
            "rapid_transition_top5pct_rel_l2_radau_vs_bdf": rt_rel_l2,
            "reference_work_diagnostics": {
                name: {
                    "success": bool(sol.success),
                    "message": str(sol.message),
                    "nfev": int(sol.nfev),
                    "njev": int(sol.njev),
                    "nlu": int(sol.nlu),
                }
                for name, sol in (("Radau", s_radau), ("BDF", s_bdf), ("LSODA", s_lsoda), ("Radau_tight", s_tight))
            },
            "accepted": bool(accepted),
            "tight_self_convergence_ok": bool(tight_ok),
            "bdf_cross_check_ok": bool(bdf_ok),
            "acceptance_threshold_rel_l2": REF_ACCEPT_REL_L2,
        },
        "n_rising_events_fixed": int(len(e_rad.t_events[0])),
        "n_falling_events_fixed": int(len(e_rad.t_events[1])),
    }


def make_figures(run_dir: Path, summary: dict[str, Any], trajs: dict[str, dict[str, np.ndarray]]) -> list[str]:
    pdir = run_dir / "plots"
    pdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 180, "font.size": 9.3,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    })
    cmap = plt.get_cmap("viridis")
    colors = {mu: cmap(i / (len(MU_VALUES) - 1)) for i, mu in enumerate(MU_VALUES)}
    generated = []

    # 1. Fixed-horizon trajectories across all mu
    fig, axes = plt.subplots(2, 1, figsize=(11.2, 6.2), sharex=True)
    for mu in MU_VALUES:
        d = trajs[f"5ai_mu{int(mu)}"]
        axes[0].plot(d["t"], d["y"][0], color=colors[mu], lw=1.4, label=f"μ={int(mu)}")
        axes[1].plot(d["t"], d["y"][1], color=colors[mu], lw=1.2)
    axes[0].set_ylabel("Position y1")
    axes[1].set_ylabel("Velocity y2")
    axes[1].set_xlabel("Time t (fixed horizon [0, 30])")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, bbox_to_anchor=(0.5, 0.01), frameon=True, fontsize=8.2)
    fig.suptitle("5A-I Fixed-Horizon Trajectories (t ∈ [0, 30], y0 = [2, 0])", fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(pdir / "01_fixed_horizon_trajectories.png", facecolor="white"); plt.close(fig)
    generated.append("01_fixed_horizon_trajectories.png")

    # 2. Comparable-cycle trajectories (normalized phase s = (t - t0) / T_period in [0, 2])
    fig, axes = plt.subplots(2, 1, figsize=(11.2, 6.2), sharex=True)
    for mu in MU_VALUES:
        d = trajs[f"5aii_mu{int(mu)}"]
        rec = summary["by_mu"][str(int(mu))]["cycle_discovery"]
        phase = (d["t"] - rec["cycle_t_start"]) / rec["mean_period"]
        axes[0].plot(phase, d["y"][0], color=colors[mu], lw=1.4, label=f"μ={int(mu)}")
        axes[1].plot(phase, d["y"][1] / mu, color=colors[mu], lw=1.2)
    axes[0].set_ylabel("Position y1")
    axes[1].set_ylabel("Scaled velocity y2 / μ")
    axes[1].set_xlabel("Normalized cycle phase (2 complete cycles)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, bbox_to_anchor=(0.5, 0.01), frameon=True, fontsize=8.2)
    fig.suptitle("5A-II Comparable-Cycle Trajectories (2 Converged Cycles per μ)", fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(pdir / "02_comparable_cycle_trajectories.png", facecolor="white"); plt.close(fig)
    generated.append("02_comparable_cycle_trajectories.png")

    # 3. Oscillation period vs mu
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    mus = list(MU_VALUES)
    pers = [summary["by_mu"][str(int(m))]["cycle_discovery"]["mean_period"] for m in mus]
    asym = [summary["by_mu"][str(int(m))]["cycle_discovery"]["asymptotic_period_formula_ref"] for m in mus]
    ax.plot(mus, pers, "o-", lw=2.0, color="#265ba5", label="Measured converged period (Radau)")
    ax.plot(mus, asym, "--", lw=1.5, color="#b54322", label="Large-μ asymptotic: (3 − 2 ln 2)μ")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(mus, [str(int(m)) for m in mus])
    ax.set_xlabel("Van der Pol parameter μ (log scale)")
    ax.set_ylabel("Oscillation period T(μ) (log scale)")
    ax.set_title("Oscillation Period Growth vs μ (Why Fixed Horizons Fail)")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(pdir / "03_oscillation_period_vs_mu.png", facecolor="white"); plt.close(fig)
    generated.append("03_oscillation_period_vs_mu.png")

    # 4. Fixed-horizon cycle coverage vs mu
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    cov = [summary["by_mu"][str(int(m))]["study_5ai"]["estimated_cycles_in_0_30"] for m in mus]
    bars = ax.bar([str(int(m)) for m in mus], cov, color=[colors[m] for m in mus], edgecolor="#142d47")
    for b, v in zip(bars, cov):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", fontsize=8.5, weight="bold")
    ax.axhline(1.0, ls="--", lw=1.2, color="#b54322", label="1 full cycle")
    ax.set_xlabel("Van der Pol parameter μ")
    ax.set_ylabel("Estimated cycles inside fixed t ∈ [0, 30]")
    ax.set_title("5A-I Fixed-Horizon Phase Coverage Drops Sharply with μ")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(pdir / "04_fixed_horizon_cycle_coverage.png", facecolor="white"); plt.close(fig)
    generated.append("04_fixed_horizon_cycle_coverage.png")

    # 5. Phase portraits (normalized y2/mu for readability)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8))
    for mu in MU_VALUES:
        d = trajs[f"5aii_mu{int(mu)}"]
        axes[0].plot(d["y"][0], d["y"][1], color=colors[mu], lw=1.2, label=f"μ={int(mu)}")
        axes[1].plot(d["y"][0], d["y"][1] / mu, color=colors[mu], lw=1.3)
    axes[0].set_title("Raw Phase Portrait (y1 vs y2)")
    axes[0].set_xlabel("y1"); axes[0].set_ylabel("y2")
    axes[1].set_title("Scaled Phase Portrait (y1 vs y2 / μ)")
    axes[1].set_xlabel("y1"); axes[1].set_ylabel("y2 / μ")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, bbox_to_anchor=(0.5, 0.01), frameon=True, fontsize=8.2)
    fig.suptitle("Van der Pol Limit-Cycle Phase Portraits (5A-II Converged Cycles)", fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(pdir / "05_phase_portraits.png", facecolor="white"); plt.close(fig)
    generated.append("05_phase_portraits.png")

    # 6. Jacobian spectral diagnostics vs mu
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))
    rho_max = [summary["by_mu"][str(int(m))]["study_5aii"]["spectral"]["spectral_radius_max"] for m in mus]
    rho_med = [summary["by_mu"][str(int(m))]["study_5aii"]["spectral"]["spectral_radius_median"] for m in mus]
    tau_min = [summary["by_mu"][str(int(m))]["study_5aii"]["spectral"]["fastest_timescale_tau_min"] for m in mus]
    axes[0].plot(mus, rho_max, "o-", lw=2.0, color="#b54322", label="Max ρ(J)")
    axes[0].plot(mus, rho_med, "s--", lw=1.6, color="#265ba5", label="Median ρ(J)")
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xticks(mus, [str(int(m)) for m in mus])
    axes[0].set_xlabel("μ (log scale)"); axes[0].set_ylabel("Spectral radius ρ(J) (log scale)")
    axes[0].set_title("Analytical Jacobian Spectral Radius (5A-II)")
    axes[0].legend(frameon=True)
    axes[1].plot(mus, tau_min, "o-", lw=2.0, color="#00786d", label="Fastest τ = 1 / max ρ(J)")
    axes[1].set_xscale("log"); axes[1].set_yscale("log")
    axes[1].set_xticks(mus, [str(int(m)) for m in mus])
    axes[1].set_xlabel("μ (log scale)"); axes[1].set_ylabel("Fastest local timescale τ (log scale)")
    axes[1].set_title("Fastest Local Spectral Timescale (5A-II)")
    axes[1].legend(frameon=True)
    fig.tight_layout()
    fig.savefig(pdir / "06_jacobian_spectral_diagnostics.png", facecolor="white"); plt.close(fig)
    generated.append("06_jacobian_spectral_diagnostics.png")

    # 7. Reference agreement & convergence (skip None/failed points cleanly)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6), sharey=True)
    for ax, st, title in zip(axes, ("study_5ai", "study_5aii"), ("5A-I Fixed Horizon", "5A-II Comparable Cycles")):
        for key, style, lbl in (
            ("radau_vs_bdf", "o-", "Radau vs BDF"),
            ("radau_vs_lsoda", "s--", "Radau vs LSODA"),
            ("radau_vs_radau_tight", "^:", "Radau vs Radau-tight"),
        ):
            xs, ys = [], []
            for m in mus:
                val = summary["by_mu"][str(int(m))][st]["reference"][key].get("rel_l2")
                if val is not None and val > 0:
                    xs.append(m); ys.append(val)
            if xs:
                ax.plot(xs, ys, style, lw=1.6, label=lbl)
        ax.axhline(REF_ACCEPT_REL_L2, color="#b54322", ls="--", lw=1.2, label="Target 1e-9")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks(mus, [str(int(m)) for m in mus])
        ax.set_xlabel("μ (log scale)")
        ax.set_title(title)
        ax.legend(fontsize=7.8, frameon=True)
    axes[0].set_ylabel("Relative L2 Disagreement (log scale)")
    fig.suptitle("Independent Reference Convergence Verification (float64)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(pdir / "07_reference_agreement_convergence.png", facecolor="white"); plt.close(fig)
    generated.append("07_reference_agreement_convergence.png")

    # 8. Zoomed rapid-transition comparison (mu=10, 50, 100 centered at peak |y2|)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))
    for ax, mu in zip(axes, (10.0, 50.0, 100.0)):
        d = trajs[f"5aii_dense_mu{int(mu)}"]
        peak_i = int(np.argmax(np.abs(d["y"][1])))
        t_pk = float(d["t"][peak_i])
        ax.plot(d["t"] - t_pk, d["y"][1], color=colors[mu], lw=1.9, label=f"μ={int(mu)}")
        ax.set_xlim(-1.0, 1.0)
        ax.set_title(f"μ = {int(mu)} (peak |y2| = {abs(d['y'][1, peak_i]):.1f})")
        ax.set_xlabel("t − t_peak")
        ax.set_ylabel("Velocity y2")
        ax.legend(frameon=True, fontsize=8.0)
    fig.suptitle("Zoomed Rapid-Transition Velocity Spikes (5A-II Dense Diagnostics)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(pdir / "08_rapid_transition_zoomed.png", facecolor="white"); plt.close(fig)
    generated.append("08_rapid_transition_zoomed.png")

    return generated


def main() -> int:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_exp5a_phase1"
    run_dir = ROOT_DIR / "runs" / "exp5a_phase1" / run_id
    traj_dir = run_dir / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)

    # 1. Freeze Phase 1 protocol BEFORE any integration
    protocol = {
        "schema_version": "exp5a_phase1_protocol_v1",
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Untimed reference generation, cycle discovery, reference convergence, spectral diagnostics ONLY",
        "git": git_info(),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
            "cpu_threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
        },
        "source_sha256": {
            "benchmarks/systems.py": sha256_file(ROOT_DIR / "benchmarks" / "systems.py"),
            "experiments/stage1_exp5a_runner.py": sha256_file(ROOT_DIR / "experiments" / "stage1_exp5a_runner.py"),
            "experiments/stage1_exp5a_phase1_ref.py": sha256_file(Path(__file__)),
        },
        "mu_values": list(MU_VALUES),
        "fixed_y0": list(FIXED_Y0),
        "fixed_t_span": list(FIXED_T_SPAN),
        "common_output_points": COMMON_N_PTS,
        "dense_diag_points": DENSE_DIAG_PTS,
        "ref_rtol": REF_RTOL,
        "ref_atol": REF_ATOL,
        "tight_rtol": TIGHT_RTOL,
        "tight_atol": TIGHT_ATOL,
        "ref_acceptance_rel_l2": REF_ACCEPT_REL_L2,
        "cycle_period_rel_tol": CYCLE_PERIOD_REL_TOL,
        "cycle_state_rel_tol": CYCLE_STATE_REL_TOL,
        "target_complete_cycles": TARGET_COMPLETE_CYCLES,
    }
    (run_dir / "frozen_phase1_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")

    summary: dict[str, Any] = {"run_id": run_id, "by_mu": {}, "failures": []}
    trajs: dict[str, dict[str, np.ndarray]] = {}

    for mu in MU_VALUES:
        print(f"[Phase 1] mu={int(mu)} ...")
        vdp = VanDerPol(mu=mu)

        # 5A-II cycle discovery
        cyc = discover_cycles(vdp)
        if cyc["status"] != "CONVERGED":
            summary["failures"].append({"mu": mu, "stage": "cycle_discovery", "detail": cyc})
            summary["by_mu"][str(int(mu))] = {"cycle_discovery": cyc}
            continue

        # 5A-I fixed-horizon reference [0, 30]
        t_5ai = np.linspace(FIXED_T_SPAN[0], FIXED_T_SPAN[1], COMMON_N_PTS, dtype=np.float64)
        t_5ai_dense = np.linspace(FIXED_T_SPAN[0], FIXED_T_SPAN[1], DENSE_DIAG_PTS, dtype=np.float64)
        ref_5ai = solve_ref_suite(vdp, FIXED_T_SPAN, FIXED_Y0, t_5ai)
        sol_5ai_d = solve_ivp(vdp.rhs, FIXED_T_SPAN, FIXED_Y0, method="Radau", jac=vdp.jacobian, t_eval=t_5ai_dense, rtol=REF_RTOL, atol=REF_ATOL)
        spec_5ai = spectral_diagnostics(vdp, t_5ai_dense, sol_5ai_d.y)
        est_cycles_5ai = float((FIXED_T_SPAN[1] - FIXED_T_SPAN[0]) / cyc["mean_period"])

        np.savez_compressed(traj_dir / f"ref_5ai_mu{int(mu)}.npz", t=t_5ai, y=ref_5ai["radau_y"])
        trajs[f"5ai_mu{int(mu)}"] = {"t": t_5ai, "y": ref_5ai["radau_y"]}

        # 5A-II comparable-cycle reference [t_start, t_end] starting from frozen y0_cycle
        t_span_5aii = (cyc["cycle_t_start"], cyc["cycle_t_end"])
        y0_5aii = np.asarray(cyc["y0_cycle"], dtype=np.float64)
        t_5aii = np.linspace(t_span_5aii[0], t_span_5aii[1], COMMON_N_PTS, dtype=np.float64)
        t_5aii_dense = np.linspace(t_span_5aii[0], t_span_5aii[1], DENSE_DIAG_PTS, dtype=np.float64)
        ref_5aii = solve_ref_suite(vdp, t_span_5aii, y0_5aii, t_5aii)
        sol_5aii_d = solve_ivp(vdp.rhs, t_span_5aii, y0_5aii, method="Radau", jac=vdp.jacobian, t_eval=t_5aii_dense, rtol=REF_RTOL, atol=REF_ATOL)
        spec_5aii = spectral_diagnostics(vdp, t_5aii_dense, sol_5aii_d.y)

        np.savez_compressed(traj_dir / f"ref_5aii_mu{int(mu)}.npz", t=t_5aii, y=ref_5aii["radau_y"])
        trajs[f"5aii_mu{int(mu)}"] = {"t": t_5aii, "y": ref_5aii["radau_y"]}
        trajs[f"5aii_dense_mu{int(mu)}"] = {"t": t_5aii_dense, "y": sol_5aii_d.y}

        summary["by_mu"][str(int(mu))] = {
            "cycle_discovery": cyc,
            "study_5ai": {
                "t_span": list(FIXED_T_SPAN),
                "y0": [float(x) for x in FIXED_Y0],
                "estimated_cycles_in_0_30": est_cycles_5ai,
                "n_rising_events": ref_5ai["n_rising_events_fixed"],
                "n_falling_events": ref_5ai["n_falling_events_fixed"],
                "reference": ref_5ai["metrics"],
                "spectral": spec_5ai,
            },
            "study_5aii": {
                "t_span": [t_span_5aii[0], t_span_5aii[1]],
                "y0": [float(x) for x in y0_5aii],
                "reference": ref_5aii["metrics"],
                "spectral": spec_5aii,
            },
        }
        def _fmt(d):
            return f"{d['rel_l2']:.2e}" if d.get("rel_l2") is not None else "FAIL"
        print(
            f"  T={cyc['mean_period']:.4f} | cov_30={est_cycles_5ai:.2f} | "
            f"5A-I rb={_fmt(ref_5ai['metrics']['radau_vs_bdf'])} rt={_fmt(ref_5ai['metrics']['radau_vs_radau_tight'])} rl={_fmt(ref_5ai['metrics']['radau_vs_lsoda'])} ({ref_5ai['metrics']['accepted']}) | "
            f"5A-II rb={_fmt(ref_5aii['metrics']['radau_vs_bdf'])} rt={_fmt(ref_5aii['metrics']['radau_vs_radau_tight'])} rl={_fmt(ref_5aii['metrics']['radau_vs_lsoda'])} ({ref_5aii['metrics']['accepted']}) | "
            f"rho_max={spec_5aii['spectral_radius_max']:.1f}"
        )

    (run_dir / "phase1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    figs = make_figures(run_dir, summary, trajs)

    # Generate SHA-256 checksums for all artifacts in run_dir
    csums = []
    for p in sorted(run_dir.rglob("*")):
        if p.is_file() and p.name != "checksums.sha256":
            csums.append(f"{sha256_file(p)}  {p.relative_to(run_dir).as_posix()}")
    (run_dir / "checksums.sha256").write_text("\n".join(csums) + "\n", encoding="utf-8")

    print(f"\n[DONE] Phase 1 run saved to: {run_dir}")
    print(f"  Figures generated: {len(figs)} -> {figs}")
    print(f"  Failures: {len(summary['failures'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
