"""Generate reproducible Phase 2G comparison plots (E2 Folded vs E3)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLS = {"E2_Folded": "#805ad5", "E3": "#2f855a"}
MUS = (10, 50, 100)


def make_plots(run_dir: Path) -> list[str]:
    pdir = run_dir / "plots"
    pdir.mkdir(parents=True, exist_ok=True)
    s = json.loads((run_dir / "phase2g_summary.json").read_text(encoding="utf-8"))
    ev = s["evaluations"]
    saved: list[str] = []

    def _save(fig: plt.Figure, name: str) -> None:
        fig.tight_layout()
        fig.savefig(pdir / name, dpi=150)
        plt.close(fig)
        saved.append(name)

    # 1. E3 training & validation losses
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, mu in zip(axes, MUS):
        h = json.loads((run_dir / f"E3_mu_{mu}" / "history.json").read_text(encoding="utf-8"))
        ep = np.arange(1, len(h["val_loss"]) + 1)
        ax.semilogy(ep, h["train_loss"], label="Train", color="#3182ce")
        ax.semilogy(ep, h["val_loss"], "--", label="Val", color="black")
        ax.set_title(f"E3 (μ={mu}): Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Std Accel MSE")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    _save(fig, "02_e3_train_val_losses.png")

    # 2. Full two-cycle trajectories (E2_Folded vs E3 vs Analytical)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, mu in zip(axes, MUS):
        plotted = False
        for lab in ("E2_Folded", "E3"):
            tp = run_dir / "trajs" / f"{lab}_mu{mu}.npz"
            if tp.exists():
                z = np.load(tp)
                if not plotted:
                    ax.plot(z["t"], z["ya"][0], "k-", linewidth=1.6, label="Analytical")
                    plotted = True
                ax.plot(z["t"], z["yl"][0], "--", color=COLS[lab], linewidth=1.25, label=lab)
        ax.set_title(f"μ = {mu}: Two-Cycle x(t)")
        ax.set_xlabel("t")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    _save(fig, "05_full_trajectories_e2f_e3.png")

    # 3. Period & peak errors + unaligned 2-cycle L2
    x = np.arange(len(MUS))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    for j, lab in enumerate(("E2_Folded", "E3")):
        ul = [100.0 * ev[f"{lab}_{m}"]["two_cycle_unaligned_rel_l2"] for m in MUS]
        pe = [abs(ev[f"{lab}_{m}"]["signed_period_err_pct"]) for m in MUS]
        pk = [ev[f"{lab}_{m}"]["peak_vel_err_pct"] for m in MUS]
        axes[0].bar(x + (j - 0.5) * 0.34, ul, 0.32, label=lab, color=COLS[lab])
        axes[1].bar(x + (j - 0.5) * 0.34, pe, 0.32, label=lab, color=COLS[lab])
        axes[2].bar(x + (j - 0.5) * 0.34, pk, 0.32, label=lab, color=COLS[lab])
    axes[0].axhline(5.0, color="red", linestyle="--", label="5% gate")
    axes[1].axhline(2.0, color="red", linestyle="--", label="2% gate")
    axes[2].axhline(5.0, color="red", linestyle="--", label="5% gate")
    for ax, ttl in zip(axes, ("Unaligned 2-Cycle L2 (%)", "|Period Error| (%)", "Peak Velocity Error (%)")):
        ax.set_xticks(x, [f"μ={m}" for m in MUS])
        ax.set_title(ttl)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)
    _save(fig, "13_architecture_accuracy_comparison.png")

    # 4. Final model admission matrix
    keys = [f"{lab}_{m}" for m in MUS for lab in ("E2_Folded", "E3")]
    mat = np.zeros((len(keys), 4))
    txts = []
    for i, k in enumerate(keys):
        e = ev[k]
        p_r2 = e["accel_test_r2"] >= 0.99
        p_l2 = e["two_cycle_unaligned_rel_l2"] <= 0.05
        p_per = abs(e["signed_period_err_pct"]) <= 2.0
        p_pk = e["peak_vel_err_pct"] <= 5.0
        row = [p_r2, p_l2, p_per, p_pk]
        mat[i] = [1.0 if v else 0.0 for v in row]
        txts.append([
            f"PASS\n{e['accel_test_r2']:.4f}" if p_r2 else "FAIL",
            f"PASS\n{100*e['two_cycle_unaligned_rel_l2']:.1f}%" if p_l2 else f"FAIL\n{100*e['two_cycle_unaligned_rel_l2']:.1f}%",
            f"PASS\n{e['signed_period_err_pct']:+.2f}%" if p_per else f"FAIL\n{e['signed_period_err_pct']:+.2f}%",
            f"PASS\n{e['peak_vel_err_pct']:.2f}%" if p_pk else f"FAIL\n{e['peak_vel_err_pct']:.2f}%",
        ])
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(4), ["Accel R² ≥ 0.99", "Unaligned L2 ≤ 5%", "|Period Err| ≤ 2%", "Peak Vel Err ≤ 5%"])
    ax.set_yticks(range(len(keys)), keys)
    for i in range(len(keys)):
        for j in range(4):
            ax.text(j, i, txts[i][j], ha="center", va="center", fontsize=8.0, fontweight="bold")
    ax.set_title("Phase 2G Final Model Admission Matrix (E2 Folded vs E3)")
    _save(fig, "14_final_model_admission_matrix.png")

    return saved


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    saved = make_plots(args.run_dir)
    print(f"Generated {len(saved)} Phase 2G plots in {args.run_dir / 'plots'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
