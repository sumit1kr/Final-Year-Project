"""Generate all 12 reproducible comparison plots for Experiment 5B Phase 2C (Arms A/B/C)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARM_COLORS = {"A": "#718096", "B": "#3182ce", "C": "#38a169"}
MUS = (10, 50, 100)


def make_plots(run_dir: Path, p1_dir: Path, p2_dir: Path, out_dir: Path | None = None) -> list[str]:
    pdir = out_dir or (run_dir / "plots")
    pdir.mkdir(parents=True, exist_ok=True)
    s = json.loads((run_dir / "phase2c_summary.json").read_text(encoding="utf-8"))
    evals = s["evaluations"]
    trains = s["training"]
    saved: list[str] = []

    def _save(fig: plt.Figure, name: str) -> None:
        fig.tight_layout()
        fig.savefig(pdir / name, dpi=150)
        plt.close(fig)
        saved.append(name)

    # 1. Slow-region v_dot relative error (A/B/C)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    x = np.arange(len(MUS))
    for j, arm in enumerate(("A", "B", "C")):
        vals = [100.0 * evals[f"{arm}_{m}"]["slow_v_rel_l2"] if f"{arm}_{m}" in evals else np.nan for m in MUS]
        ax.bar(x + (j - 1) * 0.25, vals, 0.24, label=f"Arm {arm}", color=ARM_COLORS[arm])
    ax.set_xticks(x, [f"μ={m}" for m in MUS])
    ax.set_ylabel("Exploratory Test Slow-Region v̇ Rel L2 (%)")
    ax.set_title("Phase 2C: Slow-Region v̇ Error Across Arms A / B / C")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    _save(fig, "04_slow_region_vdot_errors.png")

    # 2. Training convergence (Arm B vs C)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    for ax, mu in zip(axes, MUS):
        # Arm A (Phase 2)
        ha = json.loads((p2_dir / f"mu_{mu}" / "history.json").read_text(encoding="utf-8"))
        ax.semilogy(np.arange(1, len(ha["val_loss"]) + 1), ha["val_loss"], color=ARM_COLORS["A"], label="A (baseline)")
        for arm in ("B", "C"):
            hp = run_dir / f"{arm}_mu_{mu}" / "history.json"
            if hp.exists():
                h = json.loads(hp.read_text(encoding="utf-8"))
                ax.semilogy(np.arange(1, len(h["val_loss_global_std"]) + 1), h["val_loss_global_std"], color=ARM_COLORS[arm], label=f"Arm {arm}")
        ax.set_title(f"μ = {mu}: Global Std Val MSE")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Val Loss")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    _save(fig, "03_training_convergence_abc.png")

    # 3. Full two-cycle trajectories (A/B/C)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, mu in zip(axes, MUS):
        plotted_ana = False
        for arm in ("A", "B", "C"):
            tp = run_dir / "trajs" / f"{arm}_mu{mu}.npz"
            if tp.exists():
                z = np.load(tp)
                if not plotted_ana:
                    ax.plot(z["t"], z["ya"][0], "k-", linewidth=1.6, label="Analytical")
                    plotted_ana = True
                ax.plot(z["t"], z["yl"][0], "--", color=ARM_COLORS[arm], linewidth=1.2, label=f"Arm {arm}")
        ax.set_title(f"μ = {mu}: Two-Cycle x(t)")
        ax.set_xlabel("t")
        ax.set_ylabel("x(t)")
        ax.legend(fontsize=7.5)
        ax.grid(alpha=0.25)
    _save(fig, "07_full_two_cycle_trajectories.png")

    # 4. Rapid-transition zooms
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, mu in zip(axes, MUS):
        tp_a = run_dir / "trajs" / f"A_mu{mu}.npz"
        if tp_a.exists():
            za = np.load(tp_a)
            idx = int(np.argmax(np.abs(za["ya"][1])))
            lo, hi = max(0, idx - 30), min(len(za["t"]), idx + 30)
            ax.plot(za["t"][lo:hi], za["ya"][1, lo:hi], "k-", label="Analytical")
            for arm in ("A", "B", "C"):
                tp = run_dir / "trajs" / f"{arm}_mu{mu}.npz"
                if tp.exists():
                    z = np.load(tp)
                    ax.plot(z["t"][lo:hi], z["yl"][1, lo:hi], "--", color=ARM_COLORS[arm], label=f"Arm {arm}")
        ax.set_title(f"μ = {mu}: Rapid-Transition Zoom (v)")
        ax.set_xlabel("t")
        ax.set_ylabel("v(t)")
        ax.legend(fontsize=7.5)
        ax.grid(alpha=0.25)
    _save(fig, "08_rapid_transition_zooms.png")

    # 5. Phase portraits (A/B/C)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, mu in zip(axes, MUS):
        plotted_ana = False
        for arm in ("A", "B", "C"):
            tp = run_dir / "trajs" / f"{arm}_mu{mu}.npz"
            if tp.exists():
                z = np.load(tp)
                if not plotted_ana:
                    ax.plot(z["ya"][0], z["ya"][1], "k-", linewidth=1.4, label="Analytical")
                    plotted_ana = True
                ax.plot(z["yl"][0], z["yl"][1], "--", color=ARM_COLORS[arm], linewidth=1.1, label=f"Arm {arm}")
        ax.set_title(f"μ = {mu}: Phase Portrait")
        ax.set_xlabel("x")
        ax.set_ylabel("v")
        ax.legend(fontsize=7.5)
        ax.grid(alpha=0.25)
    _save(fig, "09_phase_portraits_abc.png")

    # 6. Period and peak velocity errors
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for j, arm in enumerate(("A", "B", "C")):
        per = [evals[f"{arm}_{m}"]["rollout"].get("period_err_pct") or 0.0 if f"{arm}_{m}" in evals else np.nan for m in MUS]
        pk = [evals[f"{arm}_{m}"]["rollout"].get("peak_vel_err_pct") or 0.0 if f"{arm}_{m}" in evals else np.nan for m in MUS]
        axes[0].bar(x + (j - 1) * 0.25, per, 0.24, label=f"Arm {arm}", color=ARM_COLORS[arm])
        axes[1].bar(x + (j - 1) * 0.25, pk, 0.24, label=f"Arm {arm}", color=ARM_COLORS[arm])
    axes[0].axhline(2.0, color="red", linestyle="--", label="2% gate")
    axes[1].axhline(5.0, color="red", linestyle="--", label="5% gate")
    for ax, ttl in zip(axes, ("Period Error (%)", "Peak Velocity Error (%)")):
        ax.set_xticks(x, [f"μ={m}" for m in MUS])
        ax.set_title(ttl)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)
    _save(fig, "10_period_and_peak_errors.png")

    # 7. Stiffness preservation (rho_max ratio & median J frob error)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for j, arm in enumerate(("A", "B", "C")):
        rr = [evals[f"{arm}_{m}"]["stiffness"]["rho_max_ratio"] if f"{arm}_{m}" in evals else np.nan for m in MUS]
        jf = [100.0 * evals[f"{arm}_{m}"]["stiffness"]["j_frob_rel_med"] if f"{arm}_{m}" in evals else np.nan for m in MUS]
        axes[0].bar(x + (j - 1) * 0.25, rr, 0.24, label=f"Arm {arm}", color=ARM_COLORS[arm])
        axes[1].bar(x + (j - 1) * 0.25, jf, 0.24, label=f"Arm {arm}", color=ARM_COLORS[arm])
    axes[0].axhline(1.0, color="black", linestyle="--", linewidth=0.8)
    axes[0].set_title("ρ_max Ratio (Learned / Analytical)")
    axes[1].set_title("Median Physical Jacobian Rel Error (%)")
    for ax in axes:
        ax.set_xticks(x, [f"μ={m}" for m in MUS])
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)
    _save(fig, "11_jacobian_and_stiffness_abc.png")

    # 8. Model acceptance matrix (8 rows: A10, A50, A100, B50, B100, C10, C50, C100)
    keys = [k for k in ("A_10", "A_50", "A_100", "B_50", "B_100", "C_10", "C_50", "C_100") if k in evals]
    mat = np.zeros((len(keys), 3))
    txts = []
    for i, k in enumerate(keys):
        ad = evals[k]["admission"]
        row_t = [ad["DERIVATIVE_FIDELITY"], ad["TRAJECTORY_FIDELITY"], ad["FUTURE_BENCHMARK_ELIGIBILITY"]]
        txts.append(row_t)
        for j, v in enumerate(row_t):
            mat[i, j] = 1.0 if v in ("PASS", "ELIGIBLE") else 0.0
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks([0, 1, 2], ["Deriv Fidelity", "Trajectory Fidelity", "Benchmark Eligible"])
    ax.set_yticks(range(len(keys)), keys)
    for i in range(len(keys)):
        for j in range(3):
            ax.text(j, i, txts[i][j], ha="center", va="center", fontsize=8.5, fontweight="bold")
    ax.set_title("Phase 2C Controlled Ablation Acceptance Matrix")
    _save(fig, "12_model_acceptance_matrix.png")

    return saved


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--p1-dir", type=Path, default=Path("runs/exp5b_phase1_data/pilot_v3"))
    parser.add_argument("--p2-dir", type=Path, default=Path("runs/exp5b_phase2_train/20261231T063736Z_pilot_4model"))
    args = parser.parse_args()
    saved = make_plots(args.run_dir, args.p1_dir, args.p2_dir)
    print(f"Generated {len(saved)} Phase 2C plots in {args.run_dir / 'plots'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
