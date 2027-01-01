"""Generate reproducible comparison plots for Experiment 5B Phase 2E (A vs E1 vs E2)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ACOL = {"A": "#718096", "E1": "#3182ce", "E2": "#2f855a"}
MUS = (10, 50, 100)


def make_plots(run_dir: Path, p2_dir: Path, out_dir: Path | None = None) -> list[str]:
    pdir = out_dir or (run_dir / "plots")
    pdir.mkdir(parents=True, exist_ok=True)
    s = json.loads((run_dir / "phase2e_summary.json").read_text(encoding="utf-8"))
    ev = s["evaluations"]
    p2 = json.loads((p2_dir / "phase2_summary.json").read_text(encoding="utf-8"))
    saved: list[str] = []

    def _save(fig: plt.Figure, name: str) -> None:
        fig.tight_layout()
        fig.savefig(pdir / name, dpi=150)
        plt.close(fig)
        saved.append(name)

    # 1. Training & validation histories (E1 vs E2)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    for ax, mu in zip(axes, MUS):
        for arm in ("E1", "E2"):
            hp = run_dir / f"{arm}_mu_{mu}" / "history.json"
            if hp.exists():
                h = json.loads(hp.read_text(encoding="utf-8"))
                ax.semilogy(np.arange(1, len(h["val_loss"]) + 1), h["val_loss"], color=ACOL[arm], label=f"{arm} val")
        ax.set_title(f"μ = {mu}: Validation Accel MSE")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Std Accel MSE")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    _save(fig, "02_train_val_histories.png")

    # 2. Slow-region acceleration rel L2 (A vs E1 vs E2)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    x = np.arange(len(MUS))
    a_slow = [100.0 * np.nan, 100.0 * np.nan, 100.0 * np.nan]
    for i, m in enumerate(MUS):
        # Load baseline slow v_dot rel L2 from Phase 2C summary if available; else use joint test slow rel L2
        a_slow[i] = 100.0 * p2["models"][str(m)]["derivative_validation"]["test"]["by_region"]["slow"]["rel_l2"]
    e1_slow = [100.0 * ev[f"E1_{m}"]["slow_accel_test_rel_l2"] for m in MUS]
    e2_slow = [100.0 * ev[f"E2_{m}"]["slow_accel_test_rel_l2"] for m in MUS]
    ax.bar(x - 0.25, a_slow, 0.24, label="Arm A (baseline, joint slow)", color=ACOL["A"])
    ax.bar(x, e1_slow, 0.24, label="Arm E1 (ẋ=v)", color=ACOL["E1"])
    ax.bar(x + 0.25, e2_slow, 0.24, label="Arm E2 (ẋ=v, -x+v·g)", color=ACOL["E2"])
    ax.set_xticks(x, [f"μ={m}" for m in MUS])
    ax.set_ylabel("Slow-Region Relative L2 Error (%)")
    ax.set_title("Phase 2E: Slow-Region Error (A vs E1 vs E2)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    _save(fig, "04_slow_region_errors.png")

    # 3. Full two-cycle trajectories (E1 vs E2 vs Analytical)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, mu in zip(axes, MUS):
        plotted = False
        for arm in ("E1", "E2"):
            tp = run_dir / "trajs" / f"{arm}_mu{mu}.npz"
            if tp.exists():
                z = np.load(tp)
                if not plotted:
                    ax.plot(z["t"], z["ya"][0], "k-", linewidth=1.6, label="Analytical")
                    plotted = True
                ax.plot(z["t"], z["yl"][0], "--", color=ACOL[arm], linewidth=1.25, label=arm)
        ax.set_title(f"μ = {mu}: Two-Cycle x(t)")
        ax.set_xlabel("t")
        ax.set_ylabel("x(t)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    _save(fig, "07_full_two_cycle_trajectories.png")

    # 4. Phase portraits
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, mu in zip(axes, MUS):
        plotted = False
        for arm in ("E1", "E2"):
            tp = run_dir / "trajs" / f"{arm}_mu{mu}.npz"
            if tp.exists():
                z = np.load(tp)
                if not plotted:
                    ax.plot(z["ya"][0], z["ya"][1], "k-", linewidth=1.4, label="Analytical")
                    plotted = True
                ax.plot(z["yl"][0], z["yl"][1], "--", color=ACOL[arm], linewidth=1.1, label=arm)
        ax.set_title(f"μ = {mu}: Phase Portrait")
        ax.set_xlabel("x")
        ax.set_ylabel("v")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    _save(fig, "08_phase_portraits.png")

    # 5. Stiffness preservation (rho_max ratio & median J frob error)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for j, arm in enumerate(("E1", "E2")):
        rr = [ev[f"{arm}_{m}"]["stiffness"]["rho_max_ratio"] for m in MUS]
        jf = [100.0 * ev[f"{arm}_{m}"]["stiffness"]["j_frob_rel_med"] for m in MUS]
        axes[0].bar(x + (j - 0.5) * 0.32, rr, 0.30, label=arm, color=ACOL[arm])
        axes[1].bar(x + (j - 0.5) * 0.32, jf, 0.30, label=arm, color=ACOL[arm])
    axes[0].axhline(1.0, color="black", linestyle="--", linewidth=0.8)
    axes[0].set_title("ρ_max Ratio (Learned / Analytical)")
    axes[1].set_title("Median Physical Jacobian Rel Err (%)")
    for ax in axes:
        ax.set_xticks(x, [f"μ={m}" for m in MUS])
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
    _save(fig, "12_jacobian_spectral_comparisons.png")

    # 6. Model eligibility matrix
    keys = [f"{arm}_{m}" for m in MUS for arm in ("E1", "E2")]
    mat = np.zeros((len(keys), 3))
    txts = []
    for i, k in enumerate(keys):
        ad = ev[k]["admission"]
        row_t = [ad["DERIVATIVE_FIDELITY"], ad["TRAJECTORY_FIDELITY"], ad["FUTURE_BENCHMARK_ELIGIBILITY"]]
        txts.append(row_t)
        for j, v in enumerate(row_t):
            mat[i, j] = 1.0 if v in ("PASS", "ELIGIBLE") else 0.0
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks([0, 1, 2], ["Deriv Fidelity", "Trajectory Fidelity", "Benchmark Eligible"])
    ax.set_yticks(range(len(keys)), keys)
    for i in range(len(keys)):
        for j in range(3):
            ax.text(j, i, txts[i][j], ha="center", va="center", fontsize=8.5, fontweight="bold")
    ax.set_title("Experiment 5B Phase 2E Structured Model Eligibility Matrix")
    _save(fig, "14_model_eligibility_matrix.png")

    return saved


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--p2-dir", type=Path, default=Path("runs/exp5b_phase2_train/20261231T063736Z_pilot_4model"))
    args = parser.parse_args()
    saved = make_plots(args.run_dir, args.p2_dir)
    print(f"Generated {len(saved)} Phase 2E plots in {args.run_dir / 'plots'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
