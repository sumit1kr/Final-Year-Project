"""Generate all 12 scientific diagnostic plots for Experiment 5B Phase 2B."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make_plots(diag_dir: Path, p2_dir: Path, out_dir: Path | None = None) -> list[str]:
    pdir = out_dir or (diag_dir / "plots")
    pdir.mkdir(parents=True, exist_ok=True)
    d = json.loads((diag_dir / "phase2b_diagnostics.json").read_text(encoding="utf-8"))
    s_recs = d["solver_diagnostics"]
    saved: list[str] = []

    def _save(fig: plt.Figure, name: str) -> None:
        fig.tight_layout()
        fig.savefig(pdir / name, dpi=150)
        plt.close(fig)
        saved.append(name)

    # 1. Solver diagnostic outcome matrix
    labels = [f"{r['method']}_{r['jac_mode']}\n{r['rtol']:.0e}" for r in s_recs if r["mu"] == 50]
    m50 = [r for r in s_recs if r["mu"] == 50]
    m100 = [r for r in s_recs if r["mu"] == 100]
    mat = np.array([
        [1.0 if r["status"] == "CONVERGED" else (0.5 if r.get("horizon_frac", 0) > 0.2 else 0.0) for r in m50],
        [1.0 if r["status"] == "CONVERGED" else (0.5 if r.get("horizon_frac", 0) > 0.2 else 0.0) for r in m100],
    ])
    fig, ax = plt.subplots(figsize=(11, 3.3))
    ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(labels)), labels, fontsize=7.5)
    ax.set_yticks([0, 1], ["μ = 50", "μ = 100"])
    for i, row in enumerate((m50, m100)):
        for j, r in enumerate(row):
            pct = f"{100.0 * (r.get('horizon_frac') or 0.0):.0f}%"
            st = "OK" if r["status"] == "CONVERGED" else ("CAP" if "CAP" in r["status"] else "TO")
            ax.text(j, i, f"{st}\n({pct})", ha="center", va="center", fontsize=7.5, fontweight="bold")
    ax.set_title("Phase 2B Solver Diagnostic Outcome Matrix (Frozen W64 Checkpoints)")
    _save(fig, "01_solver_outcome_matrix.png")

    # 2. Horizon progress vs actual RHS evaluations
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for mu, mk in ((50, "o"), (100, "s")):
        rs = [r for r in s_recs if r["mu"] == mu and r.get("actual_rhs_evals")]
        ax.scatter([r["actual_rhs_evals"] for r in rs], [100.0 * (r.get("horizon_frac") or 0) for r in rs],
                   marker=mk, s=70, label=f"μ={mu}", alpha=0.85)
    ax.set_xscale("log")
    ax.set_xlabel("Actual RHS State-Vector Evaluations")
    ax.set_ylabel("Horizon Completed (%)")
    ax.set_title("Integration Progress vs Evaluation Count")
    ax.legend()
    ax.grid(alpha=0.25)
    _save(fig, "02_progress_vs_evals.png")

    # 3. Internal step-size distributions (dt_min, dt_med, dt_max)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ok_rs = [r for r in s_recs if r.get("dt_median")]
    if ok_rs:
        x = np.arange(len(ok_rs))
        ax.semilogy(x, [r["dt_min"] for r in ok_rs], "v", label="dt_min", color="#d62728")
        ax.semilogy(x, [r["dt_median"] for r in ok_rs], "o", label="dt_median", color="#1f77b4")
        ax.semilogy(x, [r["dt_max"] for r in ok_rs], "^", label="dt_max", color="#2ca02c")
        ax.set_xticks(x, [f"μ{r['mu']}\n{r['method']}\n{r['jac_mode']}\n{r['rtol']:.0e}" for r in ok_rs], fontsize=7)
    ax.set_ylabel("Internal Step Size Δt")
    ax.set_title("Solver Internal Step-Size Ranges (True Solver Mesh)")
    ax.legend()
    ax.grid(alpha=0.25)
    _save(fig, "03_internal_step_sizes.png")

    # 4. Partial / converged trajectories for mu=50, 100
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, mu in zip(axes, (50, 100)):
        plotted = False
        for r in [rr for rr in s_recs if rr["mu"] == mu and rr.get("traj_file")]:
            tp = diag_dir / "trajs" / r["traj_file"]
            if tp.exists():
                z = np.load(tp)
                if "t" in z and "y" in z:
                    ax.plot(z["t"], z["y"][0], label=f"{r['method']}_{r['jac_mode']} {r['rtol']:.0e}", alpha=0.8)
                    plotted = True
        ax.set_title(f"μ = {mu}: Diagnostic Rollout x(t)")
        ax.set_xlabel("t")
        ax.set_ylabel("x(t)")
        if plotted:
            ax.legend(fontsize=6.5)
        ax.grid(alpha=0.25)
    _save(fig, "04_partial_trajectories.png")

    # 5-7. Regional loss shares, slow/trans rel errors, gradient norms
    reg = d["regional_loss_and_grads"]
    mus = ("1", "10", "50", "100")
    cats = ("slow", "trans_pos", "trans_neg", "transient", "off_traj")
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    bottom = np.zeros(len(mus))
    for c in cats:
        vals = np.array([reg[m]["by_category"][c]["loss_share_pct"] for m in mus])
        ax.bar(mus, vals, bottom=bottom, label=c)
        bottom += vals
    ax.set_ylabel("Share of Total Standardized Train MSE (%)")
    ax.set_xlabel("μ")
    ax.set_title("Category Contributions to Frozen-Checkpoint Training Loss")
    ax.legend(fontsize=8)
    _save(fig, "11_regional_loss_contributions.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    x = np.arange(len(mus))
    for i, c in enumerate(("slow", "trans_pos", "trans_neg")):
        vals = [100.0 * reg[m]["by_category"][c]["phys_v_rel_l2"] for m in mus]
        ax.bar(x + (i - 1) * 0.25, vals, 0.24, label=c)
    ax.set_xticks(x, [f"μ={m}" for m in mus])
    ax.set_ylabel("Physical v̇ Relative L2 Error (%)")
    ax.set_title("Slow vs Rapid-Transition Physical v̇ Relative Error")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    _save(fig, "06_slow_manifold_deriv_error.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for i, c in enumerate(("slow", "trans_pos", "trans_neg", "transient", "off_traj")):
        vals = [reg[m]["by_category"][c]["grad_norm_frozen"] for m in mus]
        ax.plot(mus, vals, "o-", label=c)
    ax.set_ylabel("Frozen-Checkpoint L2 Gradient Norm")
    ax.set_xlabel("μ")
    ax.set_title("Per-Category Gradient Norms (No Optimizer Updates)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    _save(fig, "07_regional_gradient_norms.png")

    # 8. Simple placeholder-free copies for requested numbered suite from Phase 2 summary
    p2_sum = json.loads((p2_dir / "phase2_summary.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(mus))
    ra = [p2_sum["models"][m]["stiffness"]["common_states_analytical"]["rho_max"] for m in mus]
    rl = [p2_sum["models"][m]["stiffness"]["common_states_learned"]["rho_max"] for m in mus]
    ax.bar(x - 0.18, ra, 0.35, label="Analytical ρ_max")
    ax.bar(x + 0.18, rl, 0.35, label="Learned ρ_max")
    ax.set_xticks(x, [f"μ={m}" for m in mus])
    ax.set_ylabel("ρ_max (common test states)")
    ax.set_title("Analytical vs Learned Spectral Radius")
    ax.legend()
    _save(fig, "08_jacobian_spectrum_comparison.png")

    # 9-10. mu=10 crossing drift & alignment decomposition
    md = d["mu10_drift_analysis"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    labels_m = ["Unaligned\n2-cycle", "Cycle 1", "Cycle 2", "Global\nshift", "Period-\nscaled"]
    vals_m = [
        md["unaligned_two_cycle_rel_l2"], md["cycle1_rel_l2"], md["cycle2_rel_l2"],
        md["best_global_shift_rel_l2"], md["period_scaled_rel_l2"],
    ]
    ax.bar(labels_m, [100.0 * v for v in vals_m], color=["#e53e3e", "#3182ce", "#dd6b20", "#805ad5", "#38a169"])
    ax.axhline(5.0, color="black", linestyle="--", label="5% gate")
    ax.set_ylabel("Transition-Resolved Relative L2 Error (%)")
    ax.set_title("μ = 10 Timing vs Waveform Error Decomposition")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    _save(fig, "10_mu10_alignment_decomposition.png")

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    zc_labels = ["1st down", "1st up", "2nd down", "2nd up"]
    ana_zc = [md["ana_down_crossings"][0], md["ana_up_crossings"][0], md["ana_down_crossings"][1], md["ana_up_crossings"][1]]
    lrn_zc = [md["lrn_down_crossings"][0], md["lrn_up_crossings"][0], md["lrn_down_crossings"][1], md["lrn_up_crossings"][1]]
    diffs = [l - a for a, l in zip(ana_zc, lrn_zc)]
    ax.bar(zc_labels, diffs, color="#d62728")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("t_learned − t_analytical")
    ax.set_title("μ = 10 Cumulative Zero-Crossing Timing Drift")
    ax.grid(axis="y", alpha=0.25)
    _save(fig, "09_mu10_crossing_drift.png")

    # 5. Vector field error summary (physical v_rmse by mu)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for c in ("slow", "trans_pos", "trans_neg"):
        ax.semilogy(mus, [reg[m]["by_category"][c]["phys_v_rmse"] for m in mus], "o-", label=c)
    ax.set_xlabel("μ")
    ax.set_ylabel("Physical v̇ RMSE")
    ax.set_title("Analytical vs Learned Vector-Field Error Across Regimes")
    ax.legend()
    ax.grid(alpha=0.25)
    _save(fig, "05_vector_field_error_summary.png")

    # 12. Final training convergence trends (last 500 epochs)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    for ax, mu in zip(axes.flat, mus):
        h = json.loads((p2_dir / f"mu_{mu}" / "history.json").read_text(encoding="utf-8"))
        vl = np.array(h["val_loss"])
        ep = np.arange(1, len(vl) + 1)
        lo = max(0, len(vl) - 500)
        ax.semilogy(ep[lo:], vl[lo:], label="Val loss")
        ax.set_title(f"μ={mu}: Final {len(vl)-lo} Epochs")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Std MSE")
        ax.grid(alpha=0.25)
    _save(fig, "12_final_training_trends.png")

    return saved


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diag-dir", type=Path, required=True)
    parser.add_argument("--p2-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    saved = make_plots(args.diag_dir, args.p2_dir, args.output_dir)
    print(f"Generated {len(saved)} Phase 2B plots in {args.output_dir or (args.diag_dir / 'plots')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
