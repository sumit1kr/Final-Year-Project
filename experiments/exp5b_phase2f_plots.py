"""Generate reproducible Phase 2F plots for frozen E2 models (mu = 10, 50, 100)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MUS = ("10", "50", "100")
COLS = {"10": "#ff7f0e", "50": "#2ca02c", "100": "#d62728"}


def make_plots(run_dir: Path) -> list[str]:
    pdir = run_dir / "plots"
    pdir.mkdir(parents=True, exist_ok=True)
    s = json.loads((run_dir / "phase2f_summary.json").read_text(encoding="utf-8"))
    by_mu = s["by_mu"]
    saved: list[str] = []

    def _save(fig: plt.Figure, name: str) -> None:
        fig.tight_layout()
        fig.savefig(pdir / name, dpi=150)
        plt.close(fig)
        saved.append(name)

    # 1. Six-cycle trajectories
    fig, axes = plt.subplots(3, 1, figsize=(12, 8))
    for ax, mu in zip(axes, MUS):
        z = np.load(run_dir / "trajs" / f"E2_mu{mu}_6cyc.npz")
        ax.plot(z["t"], z["ya"][0], "k-", linewidth=1.4, label="Analytical")
        ax.plot(z["t"], z["yl"][0], "--", color=COLS[mu], linewidth=1.1, label=f"E2 (μ={mu})")
        ax.set_title(f"μ = {mu}: Six-Cycle Extended Rollout x(t)")
        ax.set_ylabel("x(t)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("t")
    _save(fig, "01_six_cycle_trajectories.png")

    # 2. Cumulative phase drift
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for mu in MUS:
        dr = by_mu[mu]["extended_6cyc"]["cumulative_phase_drift_up"]
        ax.plot(np.arange(1, len(dr) + 1), dr, "o-", color=COLS[mu], label=f"μ={mu}")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Upward Zero Crossing Index")
    ax.set_ylabel("t_learned − t_analytical")
    ax.set_title("E2 Cumulative Phase Drift Across Six Cycles")
    ax.legend()
    ax.grid(alpha=0.25)
    _save(fig, "03_cumulative_phase_drift.png")

    # 3. Unaligned vs period-normalized waveform error
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    x = np.arange(len(MUS))
    ua = [100.0 * by_mu[m]["timing_waveform_decomp"]["unaligned_2cyc_rel_l2"] for m in MUS]
    pn = [100.0 * by_mu[m]["timing_waveform_decomp"]["period_normalized_rel_l2"] for m in MUS]
    px = [100.0 * by_mu[m]["timing_waveform_decomp"]["period_normalized_x_rel_l2"] for m in MUS]
    ax.bar(x - 0.25, ua, 0.24, label="Unaligned 2-cycle L2", color="#e53e3e")
    ax.bar(x, pn, 0.24, label="Period-normalized L2", color="#3182ce")
    ax.bar(x + 0.25, px, 0.24, label="Period-normalized x(t) L2", color="#38a169")
    ax.axhline(5.0, color="black", linestyle="--", label="5% gate")
    ax.set_xticks(x, [f"μ={m}" for m in MUS])
    ax.set_ylabel("Relative L2 Error (%)")
    ax.set_title("E2 Timing vs Waveform Error Decomposition")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    _save(fig, "06_unaligned_vs_aligned_errors.png")

    # 4. Period-normalized waveform comparison
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    for ax, mu in zip(axes, MUS):
        z = np.load(run_dir / "trajs" / f"E2_mu{mu}_pnorm.npz")
        ax.plot(z["t"], z["ya"][0], "k-", linewidth=1.6, label="Analytical")
        ax.plot(z["t"], z["yl"][0], "--", color=COLS[mu], linewidth=1.3, label="E2 (period-scaled)")
        ax.set_title(f"μ = {mu}: Period-Normalized x(t)")
        ax.set_xlabel("t (scaled)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    _save(fig, "07_period_normalized_waveform.png")

    # 5. Structural sensitivity: E2_original vs E2_zero_v_slice period error
    fig, ax = plt.subplots(figsize=(8, 4.2))
    orig_p = [by_mu[m]["extended_6cyc"]["abs_period_error_pct"] for m in MUS]
    slic_p = [by_mu[m]["zero_v_slice_diagnostic"]["abs_period_error_pct"] for m in MUS]
    ax.bar(x - 0.18, orig_p, 0.35, label="E2 original g(x, v)", color="#3182ce")
    ax.bar(x + 0.18, slic_p, 0.35, label="E2 zero-v slice g(x, 0)", color="#805ad5")
    ax.axhline(2.0, color="red", linestyle="--", label="2% period gate")
    ax.set_xticks(x, [f"μ={m}" for m in MUS])
    ax.set_ylabel("|Period Error| (%)")
    ax.set_title("Period Error: Full g(x,v) vs Zero-Velocity Slice g(x,0)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    _save(fig, "12_structural_sensitivity_slice.png")

    return saved


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    saved = make_plots(args.run_dir)
    print(f"Generated {len(saved)} Phase 2F plots in {args.run_dir / 'plots'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
