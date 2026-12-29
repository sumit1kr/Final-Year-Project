"""Reproducible plotting script for Exp 3A pilot training & validation (reads saved JSON only)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
EVIDENCE_DIR = ROOT_DIR / "experiments" / "logs" / "exp3a_pilot"
DEFAULT_PLOT_DIR = ROOT_DIR / "runs" / "regenerated_figures" / "exp3a_pilot_train"
PLOT_DIR = DEFAULT_PLOT_DIR

WIDTHS = [16, 32, 64, 128, 256]
COLORS = {16: "#d62728", 32: "#ff7f0e", 64: "#1f77b4", 128: "#2ca02c", 256: "#9467bd"}


def main(argv: list[str] | None = None) -> int:
    import argparse
    global PLOT_DIR
    ap = argparse.ArgumentParser(description="Regenerate Exp 3A pilot training plots from published JSON.")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_PLOT_DIR)
    args = ap.parse_args(argv)
    PLOT_DIR = args.output_dir.resolve()
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    diags = json.loads((EVIDENCE_DIR / "diagnostics.json").read_text(encoding="utf-8"))
    trajs = json.loads((EVIDENCE_DIR / "trajectories_diag.json").read_text(encoding="utf-8"))

    # 1. Per-width train vs validation loss
    fig, axes = plt.subplots(1, 5, figsize=(20, 3.8), sharey=True)
    for ax, w in zip(axes, WIDTHS):
        h = json.loads((EVIDENCE_DIR / f"lv_w{w}_s42_history.json").read_text(encoding="utf-8"))
        ep = [x["epoch"] for x in h]
        ax.semilogy(ep, [x["train_mse"] for x in h], label="Train MSE", color=COLORS[w], lw=1.6)
        ax.semilogy(ep, [x["val_mse"] for x in h], label="Val MSE", color="#222222", ls="--", lw=1.2)
        ax.set_title(f"W = {w}")
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("MSE loss (log scale)")
    fig.suptitle("Exp 3A Pilot (Seed 42): Training vs. Held-Out Validation Loss", fontsize=12)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "loss_curves_per_width.png", dpi=150)
    plt.close(fig)

    # 2. Combined validation loss comparison
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for w in WIDTHS:
        h = json.loads((EVIDENCE_DIR / f"lv_w{w}_s42_history.json").read_text(encoding="utf-8"))
        ax.semilogy([x["epoch"] for x in h], [x["val_mse"] for x in h], label=f"W = {w}", color=COLORS[w], lw=1.8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Held-out validation MSE (log scale)")
    ax.set_title("Exp 3A Pilot (Seed 42): Combined Validation Loss")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "combined_val_loss.png", dpi=150)
    plt.close(fig)

    # 3. Ground truth vs learned trajectory
    t = np.array(trajs["t"])
    gt = np.array(trajs["gt"])
    fig, axes = plt.subplots(1, 5, figsize=(20, 3.8), sharey=True)
    for ax, w in zip(axes, WIDTHS):
        pr = np.array(trajs["models"][str(w)])
        ax.plot(t, gt[:, 0], color="#111111", lw=1.3, label="GT y1 (prey)")
        ax.plot(t, gt[:, 1], color="#666666", lw=1.3, ls=":", label="GT y2 (pred)")
        ax.plot(t, pr[:, 0], color=COLORS[w], lw=1.5, ls="--", label="Learned y1")
        ax.plot(t, pr[:, 1], color=COLORS[w], lw=1.1, alpha=0.7, ls="-.", label="Learned y2")
        ax.set_title(f"W = {w}")
        ax.set_xlabel("Time t")
        ax.grid(True, alpha=0.25)
        if w == 16:
            ax.legend(fontsize=7)
    axes[0].set_ylabel("Population state")
    fig.suptitle("Exp 3A Pilot (Seed 42): True Lotka–Volterra vs. Learned Trajectory (t in [0, 15])", fontsize=12)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "trajectories_gt_vs_learned.png", dpi=150)
    plt.close(fig)

    # 4. Short-horizon NRMSE vs full-horizon Rel-L2
    x = np.arange(len(WIDTHS))
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bw = 0.36
    ax.bar(x - bw / 2, [d["tier2_short_nrmse"] for d in diags], bw, label="Tier-2 Short-Horizon NRMSE ([0, 3.75])", color="#1f77b4")
    ax.bar(x + bw / 2, [d["dopri5_full_phys_rel_l2"] for d in diags], bw, label="Full-Horizon Physical Rel-L2 ([0, 15])", color="#ff7f0e")
    ax.axhline(0.05, color="#d62728", ls="--", lw=1.2, label="Tier-2 acceptance threshold (0.05)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"W={w}" for w in WIDTHS])
    ax.set_ylabel("Error (log scale)")
    ax.set_title("Exp 3A Pilot (Seed 42): Short-Horizon vs. Full-Horizon Error")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "short_vs_full_horizon_error.png", dpi=150)
    plt.close(fig)

    print(f"Saved 4 plots to {PLOT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
