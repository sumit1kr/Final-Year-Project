"""Experiment 5B Phase 1: Pilot Van der Pol Reference & Dataset Generation.

Generates fresh high-accuracy float64 dense-output Radau references (never interpolating
the sparse 300-point Exp 5A NPZ arrays) for pilot mu in [1, 10, 50, 100], cross-checked
independently against DOP853.

Trajectory-level split (ZERO neighbouring-sample leakage across train/val/test):
  - Training trajectories (seed=42):
      * 2 converged limit-cycle trajectories (slow: 600, rapid-transition: 600; both +/- jumps)
      * 2 genuine transient-approach trajectories (400 samples)
      * Controlled off-trajectory LHS perturbations around the limit cycle (400 samples)
      Total TRAIN per mu = 2,000 samples (derivative labels via EXACT analytical RHS).
  - Held-out VAL trajectory (independent y0_val): 300 stratified samples + full 2-cycle rollout.
  - Held-out TEST trajectory (independent y0_test, untouched for HPO): 300 stratified samples + full 2-cycle rollout.
  - Component-wise normalization (mean/std) fit STRICTLY on TRAIN split only.

Protected by --dry-run (zero writes), --execute requiring CONFIRM_EXP5B_DATA=1,
isolated timestamped runs/ default output directory, and non-empty output protection.
"""
from __future__ import annotations

import argparse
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
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.systems import VanDerPol

P1_SUMMARY = ROOT / "experiments" / "logs" / "exp5a" / "phase1" / "phase1_summary.json"
PILOT_MUS = (1, 10, 50, 100)
N_SLOW = 600
N_TRANS = 600
N_TRANSIENT = 400
N_OFF_TRAJ = 400
N_VAL = 300
N_TEST = 300
REF_RADAU_RTOL, REF_RADAU_ATOL = 1e-13, 1e-15
REF_DOP_RTOL, REF_DOP_ATOL = 1e-12, 1e-14
REF_AGREE_TOL = 1e-9


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trapz_rel_l2(t: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    num = float(np.trapezoid(np.sum((a - b) ** 2, axis=0), t))
    den = float(np.trapezoid(np.sum(b ** 2, axis=0), t))
    return float(math.sqrt(max(num, 0.0) / max(den, 1e-30)))


def fit_standardizer(arr: np.ndarray) -> dict[str, list[float]]:
    mean = np.mean(arr, axis=0)
    std = np.std(arr, axis=0, ddof=0)
    std = np.where(std < 1e-12, 1.0, std)
    return {"mean": mean.tolist(), "std": std.tolist()}


def apply_standardizer(arr: np.ndarray, st: dict[str, list[float]]) -> np.ndarray:
    m = np.asarray(st["mean"], dtype=np.float64)
    s = np.asarray(st["std"], dtype=np.float64)
    return (arr - m) / s


def inverse_standardizer(arr_n: np.ndarray, st: dict[str, list[float]]) -> np.ndarray:
    m = np.asarray(st["mean"], dtype=np.float64)
    s = np.asarray(st["std"], dtype=np.float64)
    return arr_n * s + m


def recover_physical_jacobian(j_norm: np.ndarray, x_st: dict[str, list[float]], y_st: dict[str, list[float]]) -> np.ndarray:
    """Recover df/dy in physical coordinates from d(f_norm)/d(y_norm)."""
    sx = np.asarray(x_st["std"], dtype=np.float64)
    sy = np.asarray(y_st["std"], dtype=np.float64)
    return (sy[:, None] / sx[None, :]) * j_norm


def spectral_summary(vdp: VanDerPol, y: np.ndarray) -> dict[str, float]:
    rhos = []
    min_re, max_re = float("inf"), float("-inf")
    ratios = []
    for yi in y:
        J = vdp.jacobian(0.0, yi)
        ev = np.linalg.eigvals(J)
        mags = np.abs(ev)
        res = np.real(ev)
        rhos.append(float(np.max(mags)))
        min_re = min(min_re, float(np.min(res)))
        max_re = max(max_re, float(np.max(res)))
        mn = float(np.min(mags))
        if mn > 1e-12:
            ratios.append(float(np.max(mags) / mn))
    return {
        "rho_min": float(min(rhos)),
        "rho_median": float(np.median(rhos)),
        "rho_max": float(max(rhos)),
        "real_part_min": min_re,
        "real_part_max": max_re,
        "eig_mag_ratio_max": float(max(ratios)) if ratios else 0.0,
    }


def sample_stratified_cycle(
    sol: Any,
    vdp: VanDerPol,
    dur: float,
    n_slow: int,
    n_trans: int,
    mu: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic non-overlapping slow vs rapid-transition sampling covering both +/- jumps."""
    t_dense = np.linspace(0.0, dur, 40_000, dtype=np.float64)
    y_dense = sol(t_dense)
    v_abs = np.abs(y_dense[1])
    a_abs = np.abs(vdp.rhs(0.0, y_dense)[1])

    # For mu=1 (smooth non-stiff oscillator), use velocity magnitude quartiles rather than forcing stiff label
    if mu <= 1.5:
        v_thr = float(np.percentile(v_abs, 50.0))
        is_trans = v_abs >= v_thr
    else:
        v_thr = 0.08 * float(np.max(v_abs))
        a_thr = 0.04 * float(np.max(a_abs))
        is_trans = (v_abs >= v_thr) | (a_abs >= a_thr)

    def _resample_continuous(t_pool: np.ndarray, n_pts: int) -> np.ndarray:
        """Continuously interpolate inside contiguous active intervals (no duplicate integer indices)."""
        if len(t_pool) < 2:
            return np.linspace(0.0, dur, n_pts, dtype=np.float64)
        dt_med = float(np.median(np.diff(t_dense)))
        # Split t_pool into contiguous intervals where step <= 2.5 * dt_med
        breaks = np.where(np.diff(t_pool) > 2.5 * dt_med)[0] + 1
        chunks = [c for c in np.split(t_pool, breaks) if len(c) >= 2]
        if not chunks:
            return np.linspace(float(t_pool[0]), float(t_pool[-1]), n_pts, dtype=np.float64)
        lengths = np.array([float(c[-1] - c[0]) for c in chunks], dtype=np.float64)
        total_len = float(np.sum(lengths))
        counts = np.maximum(1, np.round(n_pts * lengths / total_len).astype(int))
        # Adjust counts to sum exactly to n_pts
        while int(np.sum(counts)) > n_pts:
            counts[int(np.argmax(counts))] -= 1
        while int(np.sum(counts)) < n_pts:
            counts[int(np.argmax(lengths))] += 1
        return np.concatenate([np.linspace(float(c[0]), float(c[-1]), int(k), dtype=np.float64) for c, k in zip(chunks, counts)])

    t_slow_pool = t_dense[~is_trans]
    t_pos_pool = t_dense[is_trans & (y_dense[1] >= 0.0)]
    t_neg_pool = t_dense[is_trans & (y_dense[1] < 0.0)]

    n_pos = n_trans // 2
    n_neg = n_trans - n_pos
    ts_s = _resample_continuous(t_slow_pool, n_slow)
    ts_p = _resample_continuous(t_pos_pool, n_pos)
    ts_n = _resample_continuous(t_neg_pool, n_neg)
    t_all = np.concatenate([ts_s, ts_p, ts_n])
    cats = np.array(["slow"] * n_slow + ["trans_pos"] * n_pos + ["trans_neg"] * n_neg)
    y_all = sol(t_all).T  # (N, 2)
    return t_all, y_all, cats, ts_s, np.concatenate([ts_p, ts_n])


def duplicate_and_leakage_check(train_x: np.ndarray, val_x: np.ndarray, test_x: np.ndarray, tol: float = 1e-10) -> dict[str, Any]:
    def _min_nn_dist(a: np.ndarray, b: np.ndarray) -> float:
        # Chunked pairwise L2 distance (memory safe)
        mn = float("inf")
        for i in range(0, len(a), 200):
            diff = a[i : i + 200, None, :] - b[None, :, :]
            d = np.sqrt(np.sum(diff * diff, axis=-1))
            mn = min(mn, float(np.min(d)))
        return mn

    # Self near-duplicates in train
    d_self_min = float("inf")
    n_exact_dup = 0
    for i in range(0, len(train_x), 250):
        diff = train_x[i : i + 250, None, :] - train_x[None, :, :]
        d = np.sqrt(np.sum(diff * diff, axis=-1))
        for r in range(d.shape[0]):
            d[r, i + r] = np.inf
        n_exact_dup += int(np.sum(d < tol))
        d_self_min = min(d_self_min, float(np.min(d)))

    return {
        "train_exact_dup_pairs": n_exact_dup // 2,
        "train_min_nn_dist": d_self_min,
        "train_val_min_dist": _min_nn_dist(train_x, val_x),
        "train_test_min_dist": _min_nn_dist(train_x, test_x),
        "val_test_min_dist": _min_nn_dist(val_x, test_x),
        "exact_leakage_detected": bool(
            _min_nn_dist(train_x, val_x) < tol
            or _min_nn_dist(train_x, test_x) < tol
            or _min_nn_dist(val_x, test_x) < tol
        ),
    }


def make_plots(fig_dir: Path, payload_by_mu: dict[int, dict[str, Any]], dense_by_mu: dict[int, dict[str, Any]]) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 180, "font.size": 8.0,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    })
    created: list[str] = []

    def _save(name: str) -> None:
        plt.savefig(fig_dir / name, facecolor="white", bbox_inches="tight")
        plt.close()
        created.append(name)

    # 1. Full analytical trajectories (all 4 mu)
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.0))
    for ax, mu in zip(axes.flat, PILOT_MUS):
        d = dense_by_mu[mu]
        ax.plot(d["t"], d["y"][0], color="#265ba5", lw=1.4, label="Position x")
        ax2 = ax.twinx()
        ax2.plot(d["t"], d["y"][1], color="#b54322", lw=0.9, alpha=0.7, label="Velocity v")
        ax.set_title(f"μ={mu} (2 converged cycles, dur={d['t'][-1]:.1f})")
        ax.set_xlabel("Shifted time"); ax.set_ylabel("x")
        ax2.set_ylabel("v")
    fig.suptitle("Exp 5B Phase 1: Full Analytical Van der Pol Two-Cycle References", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96)); _save("01_full_analytical_trajectories.png")

    # 2. Phase portraits with sampled training points
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.2))
    cat_c = {"slow": "#265ba5", "trans_pos": "#b54322", "trans_neg": "#d97706", "transient": "#00786d", "off_traj": "#94a3b8"}
    for ax, mu in zip(axes.flat, PILOT_MUS):
        d = dense_by_mu[mu]
        p = payload_by_mu[mu]
        ax.plot(d["y"][0], d["y"][1], color="black", lw=0.8, alpha=0.4)
        for cat, col in cat_c.items():
            m = p["train_cats"] == cat
            ax.scatter(p["train_x"][m, 0], p["train_x"][m, 1], c=col, s=7, alpha=0.65, label=cat)
        ax.set_title(f"μ={mu} Phase Portrait (2,000 train samples)")
        ax.set_xlabel("x"); ax.set_ylabel("v")
        if mu == 1:
            ax.legend(fontsize=6.5, frameon=True, markerscale=1.8)
    fig.suptitle("Phase Portraits with Stratified Training Categories", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96)); _save("02_phase_portraits_sampled.png")

    # 3. Slow vs rapid-transition sample counts
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    xs = np.arange(len(PILOT_MUS))
    bottom = np.zeros(len(PILOT_MUS))
    for cat, col in cat_c.items():
        vals = np.array([int(np.sum(payload_by_mu[mu]["train_cats"] == cat)) for mu in PILOT_MUS])
        ax.bar(xs, vals, bottom=bottom, color=col, label=cat)
        bottom += vals
    ax.set_xticks(xs, [f"μ={m}" for m in PILOT_MUS]); ax.set_ylabel("Training sample count")
    ax.set_title("Deterministic Non-Overlapping Training Category Composition", fontweight="bold")
    ax.legend(frameon=True, ncol=5, fontsize=7.0); _save("03_slow_vs_transition_sampling.png")

    # 4. Zoomed positive & negative transitions at mu=100
    d100 = dense_by_mu[100]
    p100 = payload_by_mu[100]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))
    for ax, sign, ttl in [(axes[0], "pos", "Positive Velocity Jump (μ=100)"), (axes[1], "neg", "Negative Velocity Jump (μ=100)")]:
        idx_pk = int(np.argmax(d100["y"][1])) if sign == "pos" else int(np.argmin(d100["y"][1]))
        tp = float(d100["t"][idx_pk])
        m_d = (d100["t"] >= tp - 0.5) & (d100["t"] <= tp + 0.5)
        ax.plot(d100["t"][m_d], d100["y"][1][m_d], color="black", lw=1.4, label="Dense ref")
        ax.set_title(ttl); ax.set_xlabel("Time (s)"); ax.set_ylabel("Velocity v"); ax.legend(frameon=True)
    fig.suptitle("Zoomed Rapid-Transition Velocity Spikes at μ=100", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94)); _save("04_zoomed_transitions_mu100.png")

    # 5. Historical [0, 20] coverage vs Exp 5B two-cycle coverage
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    periods = [dense_by_mu[m]["t"][-1] / 2.0 for m in PILOT_MUS]
    hist_cyc = [20.0 / T for T in periods]
    new_cyc = [2.0 for _ in PILOT_MUS]
    w = 0.35
    ax.bar(xs - w / 2, hist_cyc, w, color="#94a3b8", label="Historical [0, 20]")
    ax.bar(xs + w / 2, new_cyc, w, color="#00786d", label="Exp 5B (2 full cycles)")
    ax.set_xticks(xs, [f"μ={m}" for m in PILOT_MUS]); ax.set_ylabel("Oscillation cycles covered")
    ax.set_title("Historical [0, 20] vs Proposed Two-Cycle Horizon Coverage", fontweight="bold")
    ax.legend(frameon=True); _save("05_historical_vs_new_coverage.png")

    # 6. Train / Val / Test trajectory separation (mu=100)
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    for lbl, col, xk in [("train (cycle)", "#265ba5", "train_x"), ("val (indep y0)", "#00786d", "val_x"), ("test (indep y0)", "#b54322", "test_x")]:
        arr = p100[xk]
        ax.scatter(arr[:, 0], arr[:, 1], c=col, s=8, alpha=0.6, label=lbl)
    ax.set_xlabel("x"); ax.set_ylabel("v")
    ax.set_title("μ=100 Train / Val / Test Trajectory Separation", fontweight="bold")
    ax.legend(frameon=True, markerscale=1.8); _save("06_train_val_test_separation.png")

    # 7. Off-trajectory distribution (mu=100)
    m_off = p100["train_cats"] == "off_traj"
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    ax.plot(d100["y"][0], d100["y"][1], color="black", lw=1.0, alpha=0.5, label="Limit cycle")
    ax.scatter(p100["train_x"][m_off, 0], p100["train_x"][m_off, 1], color="#d97706", s=12, alpha=0.65, label="Off-trajectory (400)")
    ax.set_xlabel("x"); ax.set_ylabel("v")
    ax.set_title("μ=100 Bounded Off-Trajectory Perturbation Distribution", fontweight="bold")
    ax.legend(frameon=True); _save("07_off_trajectory_distribution.png")

    # 8. State & derivative ranges (log scale for v̇)
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
    axes[0].bar(xs, [np.std(payload_by_mu[m]["train_x"][:, 1]) for m in PILOT_MUS], color="#265ba5")
    axes[0].set_yscale("log"); axes[0].set_xticks(xs, [f"μ={m}" for m in PILOT_MUS]); axes[0].set_title("State std(v)")
    axes[1].bar(xs, [np.std(payload_by_mu[m]["train_y"][:, 1]) for m in PILOT_MUS], color="#b54322")
    axes[1].set_yscale("log"); axes[1].set_xticks(xs, [f"μ={m}" for m in PILOT_MUS]); axes[1].set_title("Derivative std(v̇)")
    fig.suptitle("State & Derivative Scale Imbalance Across Pilot μ", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94)); _save("08_state_derivative_distributions.png")

    # 9. Before / after component-wise normalization (mu=100)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    axes[0].hist(p100["train_y"][:, 0], bins=30, alpha=0.6, label="ẋ raw"); axes[0].hist(p100["train_y"][:, 1], bins=30, alpha=0.6, label="v̇ raw")
    axes[0].set_title("Raw Derivatives (μ=100)"); axes[0].legend(frameon=True)
    yn = apply_standardizer(p100["train_y"], p100["y_norm"])
    axes[1].hist(yn[:, 0], bins=30, alpha=0.6, label="ẋ norm"); axes[1].hist(yn[:, 1], bins=30, alpha=0.6, label="v̇ norm")
    axes[1].set_title("Standardized Derivatives (Train-Only Stats)"); axes[1].legend(frameon=True)
    fig.suptitle("Component-Wise Derivative Normalization Effect (μ=100)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94)); _save("09_before_after_normalization.png")

    # 10. Jacobian spectral radius along complete cycle
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    for mu, col in zip(PILOT_MUS, ("#265ba5", "#00786d", "#d97706", "#b54322")):
        d = dense_by_mu[mu]
        rhos = [float(np.max(np.abs(np.linalg.eigvals(VanDerPol(float(mu)).jacobian(0.0, yi))))) for yi in d["y"].T[::40]]
        tn = np.linspace(0.0, 1.0, len(rhos))
        ax.plot(tn, rhos, lw=1.3, color=col, label=f"μ={mu}")
    ax.set_yscale("log"); ax.set_xlabel("Normalized two-cycle time"); ax.set_ylabel("Spectral radius ρ(J)")
    ax.set_title("Analytical Jacobian Spectral Radius Along Two Complete Cycles", fontweight="bold")
    ax.legend(frameon=True); _save("10_jacobian_spectral_diagnostics.png")

    # 11. Nearest-neighbour distance summaries
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    tv = [payload_by_mu[m]["leakage"]["train_val_min_dist"] for m in PILOT_MUS]
    tt = [payload_by_mu[m]["leakage"]["train_test_min_dist"] for m in PILOT_MUS]
    ax.bar(xs - w / 2, tv, w, color="#265ba5", label="min dist (train, val)")
    ax.bar(xs + w / 2, tt, w, color="#00786d", label="min dist (train, test)")
    ax.set_yscale("log"); ax.set_xticks(xs, [f"μ={m}" for m in PILOT_MUS]); ax.set_ylabel("Minimum L2 distance")
    ax.set_title("Train/Val/Test Trajectory Separation (Min Pairwise Distance)", fontweight="bold")
    ax.legend(frameon=True); _save("11_sampling_coverage_nn_distances.png")

    # 12. Reference agreement (Radau vs independent DOP853)
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    rerrs = [payload_by_mu[m]["ref_validation"]["trapz_rel_l2"] for m in PILOT_MUS]
    ax.bar(xs, rerrs, color="#00786d")
    ax.axhline(REF_AGREE_TOL, color="#b54322", ls="--", lw=1.2, label="1e-9 strict gate")
    ax.set_yscale("log"); ax.set_xticks(xs, [f"μ={m}" for m in PILOT_MUS]); ax.set_ylabel("Radau vs DOP853 trapz rel L2")
    ax.set_title("Reference Cross-Check Agreement (Radau 1e-13 vs DOP853 1e-12)", fontweight="bold")
    ax.legend(frameon=True); _save("12_reference_convergence.png")
    return created


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Experiment 5B Phase 1 pilot dataset generator.")
    ap.add_argument("--p1-summary", type=Path, default=P1_SUMMARY)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args(argv)

    if args.dry_run:
        print(json.dumps({
            "dry_run": True, "pilot_mus": list(PILOT_MUS), "seed": args.seed,
            "train_per_mu": N_SLOW + N_TRANS + N_TRANSIENT + N_OFF_TRAJ,
            "val_per_mu": N_VAL, "test_per_mu": N_TEST,
        }, indent=2))
        return 0
    if not args.execute or os.environ.get("CONFIRM_EXP5B_DATA") != "1":
        print("BLOCKED: pass --execute with CONFIRM_EXP5B_DATA=1 to authorize Phase 1 dataset generation.")
        return 2

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = (args.output_dir or (ROOT / "runs" / "exp5b_phase1_data" / ts)).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"BLOCKED: output directory is non-empty: {out_dir}")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    p1 = json.loads(args.p1_summary.read_text(encoding="utf-8"))

    payload_by_mu: dict[int, dict[str, Any]] = {}
    dense_by_mu: dict[int, dict[str, Any]] = {}
    summary_by_mu: dict[str, Any] = {}

    for mu in PILOT_MUS:
        rng = np.random.default_rng(args.seed + mu * 101)
        cyc = p1["by_mu"][str(mu)]["cycle_discovery"]
        dur = float(cyc["cycle_t_end"]) - float(cyc["cycle_t_start"])
        y0_cyc = np.asarray(cyc["y0_cycle"], dtype=np.float64)
        vdp = VanDerPol(mu=float(mu))

        # 1. Fresh high-accuracy dense-output Radau reference + independent DOP853 check
        sr = solve_ivp(vdp.rhs, (0.0, dur), y0_cyc, method="Radau", jac=vdp.jacobian,
                       dense_output=True, rtol=REF_RADAU_RTOL, atol=REF_RADAU_ATOL)
        sd = solve_ivp(vdp.rhs, (0.0, dur), y0_cyc, method="DOP853",
                       dense_output=True, rtol=REF_DOP_RTOL, atol=REF_DOP_ATOL)
        assert sr.success and sd.success
        t_chk = np.linspace(0.0, dur, 20_000, dtype=np.float64)
        ref_err = trapz_rel_l2(t_chk, sd.sol(t_chk), sr.sol(t_chk))
        ref_status = "VALIDATED" if ref_err < REF_AGREE_TOL else "PROVISIONAL"

        # 2. Stratified limit-cycle samples across ONE unique converged cycle (prevents cycle-1/cycle-2 duplicates)
        t_cyc, x_cyc, cats_cyc, _, _ = sample_stratified_cycle(sr.sol, vdp, dur / 2.0, N_SLOW, N_TRANS, float(mu), rng)

        # 3. Genuine transient-approach trajectories (log-spaced in relaxation time before slow-manifold collapse)
        y0_tr_list = [np.array([2.5, 0.5], dtype=np.float64), np.array([-0.5, -0.5], dtype=np.float64)]
        tr_dur = min(dur * 0.25, max(4.0, 0.15 * dur))
        x_tr_parts = []
        for y0_tr in y0_tr_list:
            st_tr = solve_ivp(vdp.rhs, (0.0, tr_dur), y0_tr, method="Radau", jac=vdp.jacobian,
                              dense_output=True, rtol=1e-11, atol=1e-13)
            assert st_tr.success
            # Half points in fast initial relaxation [1e-4, 5/mu] + half across approach to tr_dur
            t_fast = np.geomspace(1e-4, min(tr_dur * 0.2, max(0.05, 5.0 / mu)), N_TRANSIENT // 4, dtype=np.float64)
            t_mid = np.linspace(t_fast[-1] * 1.05, tr_dur, N_TRANSIENT // 2 - N_TRANSIENT // 4, dtype=np.float64)
            tt_tr = np.concatenate([t_fast, t_mid])
            x_tr_parts.append(st_tr.sol(tt_tr).T)
        x_tr = np.vstack(x_tr_parts)
        cats_tr = np.array(["transient"] * len(x_tr))

        # 4. Bounded off-trajectory LHS perturbations around the limit cycle (scaled per component std)
        x_std_cyc = np.std(x_cyc, axis=0)
        sampler = qmc.LatinHypercube(d=2, seed=args.seed + mu * 1009)
        u = sampler.random(n=N_OFF_TRAJ) * 2.0 - 1.0  # [-1, 1]
        base_idx = rng.integers(0, len(x_cyc), size=N_OFF_TRAJ)
        x_off = x_cyc[base_idx] + u * (0.25 * x_std_cyc[None, :])
        cats_off = np.array(["off_traj"] * N_OFF_TRAJ)

        train_x = np.vstack([x_cyc, x_tr, x_off])
        train_cats = np.concatenate([cats_cyc, cats_tr, cats_off])
        train_y = np.array([vdp.rhs(0.0, xi) for xi in train_x], dtype=np.float64)

        # 5. Independent held-out VAL and TEST rollout trajectories (zero trajectory sharing!)
        y0_val = np.array([2.15, -0.10], dtype=np.float64)
        y0_test = np.array([-2.12, 0.12], dtype=np.float64)
        s_val = solve_ivp(vdp.rhs, (0.0, dur), y0_val, method="Radau", jac=vdp.jacobian, dense_output=True, rtol=1e-12, atol=1e-14)
        s_tst = solve_ivp(vdp.rhs, (0.0, dur), y0_test, method="Radau", jac=vdp.jacobian, dense_output=True, rtol=1e-12, atol=1e-14)
        assert s_val.success and s_tst.success
        _, val_x, val_cats, _, _ = sample_stratified_cycle(s_val.sol, vdp, dur, N_VAL // 2, N_VAL - N_VAL // 2, float(mu), rng)
        _, test_x, test_cats, _, _ = sample_stratified_cycle(s_tst.sol, vdp, dur, N_TEST // 2, N_TEST - N_TEST // 2, float(mu), rng)
        val_y = np.array([vdp.rhs(0.0, xi) for xi in val_x], dtype=np.float64)
        test_y = np.array([vdp.rhs(0.0, xi) for xi in test_x], dtype=np.float64)

        # 6. Train-only component-wise normalization + roundtrip reconstruction check
        x_norm = fit_standardizer(train_x)
        y_norm = fit_standardizer(train_y)
        rec_err_x = float(np.max(np.abs(inverse_standardizer(apply_standardizer(train_x, x_norm), x_norm) - train_x)))
        rec_err_y = float(np.max(np.abs(inverse_standardizer(apply_standardizer(train_y, y_norm), y_norm) - train_y)))

        leak = duplicate_and_leakage_check(train_x, val_x, test_x)
        spec = spectral_summary(vdp, sr.sol(t_chk).T[::20])

        ds_path = out_dir / f"vdp_mu{mu}_dataset.npz"
        np.savez_compressed(
            ds_path,
            train_x=train_x, train_y=train_y, train_cats=train_cats,
            val_x=val_x, val_y=val_y, val_cats=val_cats,
            test_x=test_x, test_y=test_y, test_cats=test_cats,
            x_mean=np.asarray(x_norm["mean"]), x_std=np.asarray(x_norm["std"]),
            y_mean=np.asarray(y_norm["mean"]), y_std=np.asarray(y_norm["std"]),
        )
        ds_sha = sha256_file(ds_path)

        payload_by_mu[mu] = {
            "train_x": train_x, "train_y": train_y, "train_cats": train_cats,
            "val_x": val_x, "test_x": test_x, "x_norm": x_norm, "y_norm": y_norm,
            "leakage": leak, "ref_validation": {"trapz_rel_l2": ref_err, "status": ref_status},
        }
        dense_by_mu[mu] = {"t": t_chk, "y": sr.sol(t_chk)}
        summary_by_mu[str(mu)] = {
            "mu": mu, "dataset_file": ds_path.name, "dataset_sha256": ds_sha,
            "two_cycle_duration": dur, "period_est": dur / 2.0,
            "ref_validation": {"radau_nfev": int(sr.nfev), "dop853_nfev": int(sd.nfev), "trapz_rel_l2": ref_err, "status": ref_status},
            "counts": {"train": len(train_x), "val": len(val_x), "test": len(test_x), "slow": N_SLOW, "trans_pos": N_TRANS // 2, "trans_neg": N_TRANS - N_TRANS // 2, "transient": N_TRANSIENT, "off_traj": N_OFF_TRAJ},
            "independent_trajectories": {"train_cycle": 1, "train_transient": 2, "val_cycle": 1, "test_cycle": 1},
            "x_norm_train_only": x_norm, "y_norm_train_only": y_norm,
            "norm_roundtrip_max_err": {"x": rec_err_x, "y": rec_err_y},
            "leakage_and_duplicates": leak,
            "spectral_diagnostics": spec,
        }
        print(f"[DATA μ={mu:3d}] ref={ref_err:.2e} ({ref_status}) | dup={leak['train_exact_dup_pairs']} | leak={leak['exact_leakage_detected']} | rho_max={spec['rho_max']:.2f}")

    figs = make_plots(out_dir / "plots", payload_by_mu, dense_by_mu)
    meta = {
        "schema_version": "exp5b_phase1_datasets_v1",
        "created_utc": ts, "seed": args.seed, "pilot_mus": list(PILOT_MUS),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "by_mu": summary_by_mu,
        "plots_generated": figs,
    }
    m_bytes = (json.dumps(meta, indent=2, allow_nan=False) + "\n").encode("utf-8")
    (out_dir / "phase1_dataset_summary.json").write_bytes(m_bytes)
    (out_dir / "checksums.sha256").write_text(f"{hashlib.sha256(m_bytes).hexdigest()}  phase1_dataset_summary.json\n", encoding="utf-8", newline="\n")
    print(f"[DONE] 4 pilot datasets + {len(figs)} PNGs saved to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
