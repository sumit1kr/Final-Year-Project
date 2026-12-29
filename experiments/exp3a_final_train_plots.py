"""Reproducible generator for Experiment 3A final multi-seed training figures.

Reads strictly from published JSON under experiments/logs/exp3a_final/train/.
Generates the 7 core training figures PLUS a complementary zoomed trajectory
view (trajectories_multiseed_zoomed.png) that clearly shows ground truth and
validated model trajectories without hiding failed models.

By default writes to runs/regenerated_figures/exp3a_final_train so normal
reproduction runs never overwrite tracked checksummed figures.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "experiments" / "logs" / "exp3a_final" / "train"
DEFAULT_OUT_DIR = ROOT / "runs" / "regenerated_figures" / "exp3a_final_train"

WIDTHS = [16, 32, 64, 128, 256]
SEEDS = [42, 100, 2026]
COLORS = {16: "#d62728", 32: "#ff7f0e", 64: "#1f77b4", 128: "#2ca02c", 256: "#9467bd"}
SEED_LS = {42: "-", 100: "--", 2026: ":"}


def generate_plots(train_dir: Path = TRAIN_DIR, out_dir: Path = DEFAULT_OUT_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = json.loads((train_dir / "training_validation_report.json").read_text(encoding="utf-8"))
    records = rep["records"]
    trajs = json.loads((train_dir / "trajectories_diag.json").read_text(encoding="utf-8"))
    pvf = json.loads((train_dir / "pilot_vs_final_seed42.json").read_text(encoding="utf-8"))
    by_ws = {(int(r["width"]), int(r["training_seed"])): r for r in records}

    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 180,
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # 1. pilot_vs_final_seed42.png
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    rows = pvf["models"]
    ws = [int(r["width"]) for r in rows]
    x = np.arange(len(ws))
    wbar = 0.36
    ax.bar(x - wbar / 2, [r["val_mse_pilot"] for r in rows], wbar, label="Pilot (seed 42)", color="#265ba5")
    ax.bar(x + wbar / 2, [r["val_mse_final"] for r in rows], wbar, label="Final (seed 42)", color="#00786d", alpha=0.85)
    ax.set_xticks(x, [f"W{w}" for w in ws])
    ax.set_yscale("log")
    ax.set_ylabel("Best Validation MSE (log scale)")
    ax.set_title("Exp 3A Seed-42 Reproducibility (Pilot vs Final, Max Weight Diff = 0.0)")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "pilot_vs_final_seed42.png", facecolor="white")
    plt.close(fig)

    # 2. seedwise_val_loss_curves.png
    fig, axes = plt.subplots(1, 5, figsize=(19, 3.8), sharey=True)
    for ax, w in zip(axes, WIDTHS):
        for s in SEEDS:
            h = json.loads((train_dir / f"lv_w{w}_s{s}_history.json").read_text(encoding="utf-8"))
            ep = [row["epoch"] for row in h]
            vl = [row["val_mse"] for row in h]
            status = by_ws[(w, s)]["status"]
            tag = "PASS" if status == "PASSED" else "FAIL"
            ax.plot(ep, vl, ls=SEED_LS[s], lw=1.4, label=f"s{s} ({tag})")
        ax.set_yscale("log")
        ax.set_xlabel("Epoch")
        ax.set_title(f"Width {w}")
        ax.legend(fontsize=7.5, frameon=True)
    axes[0].set_ylabel("Validation MSE (log scale)")
    fig.suptitle("Exp 3A Final Multi-Seed: Validation Loss Curves", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "seedwise_val_loss_curves.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Helper for trajectories
    t = np.asarray(trajs["t"], dtype=float)
    gt = np.asarray(trajs["gt"], dtype=float)

    # 3. trajectories_multiseed.png (full scale preserving failed W16 excursion)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharex=True)
    for comp, ax in enumerate(axes):
        for w in WIDTHS:
            for s in SEEDS:
                mid = f"lv_w{w}_s{s}"
                pred = np.asarray(trajs["models"][mid], dtype=float)
                ok = by_ws[(w, s)]["status"] == "PASSED"
                ax.plot(t, pred[:, comp], color=COLORS[w], ls=SEED_LS[s],
                        alpha=0.85 if ok else 0.55, lw=1.1 if ok else 1.4,
                        label=f"W{w} s{s} ({'PASS' if ok else 'FAIL'})" if comp == 0 else None)
        ax.plot(t, gt[:, comp], color="black", lw=2.0, label="Ground truth" if comp == 0 else None)
        ax.set_title(f"State {'Prey (x)' if comp == 0 else 'Predator (y)'} — Full Scale")
        ax.set_xlabel("Simulation time t (model units)")
        ax.set_ylabel("Population state (model units)")
    axes[0].legend(fontsize=6.5, ncol=2, frameon=True, loc="upper left")
    fig.suptitle("Exp 3A Multi-Seed Trajectories (Full Scale — Failed W16 Dominates Y-Axis)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "trajectories_multiseed.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 4. trajectories_multiseed_zoomed.png (complementary zoomed view, failed models noted, legend outside)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.4), sharex=True)
    gt_min = float(np.min(gt))
    gt_max = float(np.max(gt))
    y_lo = gt_min - 0.35
    y_hi = gt_max + 0.55
    for comp, ax in enumerate(axes):
        for w in WIDTHS:
            for s in SEEDS:
                mid = f"lv_w{w}_s{s}"
                pred = np.asarray(trajs["models"][mid], dtype=float)
                ok = by_ws[(w, s)]["status"] == "PASSED"
                ax.plot(t, pred[:, comp], color=COLORS[w], ls=SEED_LS[s],
                        alpha=0.85 if ok else 0.35, lw=1.3 if ok else 1.0,
                        label=f"W{w} s{s} ({'PASS' if ok else 'FAIL'})" if comp == 0 else None)
        ax.plot(t, gt[:, comp], color="black", lw=2.2, label="Ground truth (analytical)" if comp == 0 else None)
        ax.set_ylim(y_lo, y_hi)
        ax.set_title(f"{'Prey (x)' if comp == 0 else 'Predator (y)'} — Zoomed View")
        ax.set_xlabel("Simulation time t (model units)")
        ax.set_ylabel("Population state (model units)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.045),
               ncol=4, fontsize=7.5, frameon=True)
    fig.suptitle("Exp 3A Multi-Seed Trajectories — Zoomed View (11 Validated PASS, 4 Failed Clipped at Y-Limits)", fontweight="bold", y=0.97)
    fig.text(0.5, 0.008, "Complementary view to trajectories_multiseed.png. Failed models (W16 s42/s100/s2026, W32 s42) remain plotted; out-of-range excursions clip at y-limits.",
             ha="center", fontsize=8.0, color="#444444")
    fig.tight_layout(rect=(0, 0.16, 1, 0.94))
    fig.savefig(out_dir / "trajectories_multiseed_zoomed.png", facecolor="white")
    plt.close(fig)

    # 5. validation_pass_rates.png
    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    passed = [sum(1 for s in SEEDS if by_ws[(w, s)]["status"] == "PASSED") for w in WIDTHS]
    bars = ax.bar([f"W{w}" for w in WIDTHS], passed, color=[COLORS[w] for w in WIDTHS], edgecolor="#142d47")
    for b, v in zip(bars, passed):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v}/3", ha="center", weight="bold")
    ax.set_ylim(0, 3.6)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_ylabel("Models Passing All 4 Tiers (out of 3 seeds)")
    ax.set_title("Exp 3A Final Multi-Seed Validation Pass Rates (11/15 Total)")
    fig.tight_layout()
    fig.savefig(out_dir / "validation_pass_rates.png", facecolor="white")
    plt.close(fig)

    # 6. width_vs_full_rel_l2.png
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    gt_norm = float(np.linalg.norm(gt))
    for s in SEEDS:
        vals = [
            float(np.linalg.norm(np.asarray(trajs["models"][f"lv_w{w}_s{s}"], dtype=float) - gt) / gt_norm)
            for w in WIDTHS
        ]
        ax.plot(WIDTHS, vals, marker="o", ls=SEED_LS[s], label=f"Seed {s}")
    ax.set_xscale("log", base=2)
    ax.set_xticks(WIDTHS, [str(w) for w in WIDTHS])
    ax.set_yscale("log")
    ax.set_xlabel("Hidden Layer Width")
    ax.set_ylabel("Full-Horizon Relative L2 Error (log scale)")
    ax.set_title("Exp 3A Width vs Full-Horizon Physical Rel-L2")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "width_vs_full_rel_l2.png", facecolor="white")
    plt.close(fig)

    # 7. width_vs_short_nrmse.png
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for s in SEEDS:
        vals = [by_ws[(w, s)]["validation"]["tier2_nrmse"] for w in WIDTHS]
        ax.plot(WIDTHS, vals, marker="o", ls=SEED_LS[s], label=f"Seed {s}")
    ax.axhline(0.05, color="#b54322", ls="--", lw=1.2, label="Tier-2 threshold (0.05)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(WIDTHS, [str(w) for w in WIDTHS])
    ax.set_yscale("log")
    ax.set_xlabel("Hidden Layer Width")
    ax.set_ylabel("Short-Horizon NRMSE (log scale)")
    ax.set_title("Exp 3A Width vs Short-Horizon NRMSE")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "width_vs_short_nrmse.png", facecolor="white")
    plt.close(fig)

    # 8. width_vs_val_mse.png
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for s in SEEDS:
        vals = [by_ws[(w, s)]["training"]["best_val_loss"] for w in WIDTHS]
        ax.plot(WIDTHS, vals, marker="o", ls=SEED_LS[s], label=f"Seed {s}")
    ax.set_xscale("log", base=2)
    ax.set_xticks(WIDTHS, [str(w) for w in WIDTHS])
    ax.set_yscale("log")
    ax.set_xlabel("Hidden Layer Width")
    ax.set_ylabel("Best Validation MSE (log scale)")
    ax.set_title("Exp 3A Width vs Best Validation MSE")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "width_vs_val_mse.png", facecolor="white")
    plt.close(fig)

    return sorted(p for p in out_dir.glob("*.png") if p.is_file() and p.stat().st_size > 0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Regenerate Exp 3A final training plots from published JSON.")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args(argv)
    pngs = generate_plots(out_dir=args.output_dir.resolve())
    print(f"Generated {len(pngs)} figures in {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
