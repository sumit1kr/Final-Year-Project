"""Generate all 15 publication-quality plots for Experiment 5B Phase 2 from saved evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MUS = ("1", "10", "50", "100")
COLORS = {"1": "#1f77b4", "10": "#ff7f0e", "50": "#2ca02c", "100": "#d62728"}


def make_all_plots(run_dir: Path, out_dir: Path | None = None) -> list[str]:
    pdir = out_dir or (run_dir / "plots")
    pdir.mkdir(parents=True, exist_ok=True)
    summary = json.loads((run_dir / "phase2_summary.json").read_text(encoding="utf-8"))
    models = summary["models"]
    saved: list[str] = []

    def _save(fig: plt.Figure, name: str) -> None:
        fp = pdir / name
        fig.tight_layout()
        fig.savefig(fp, dpi=150)
        plt.close(fig)
        saved.append(name)

    # 1. Training and validation losses
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, mu in zip(axes.flat, MUS):
        hp = run_dir / f"mu_{mu}" / "history.json"
        if hp.exists():
            h = json.loads(hp.read_text(encoding="utf-8"))
            ep = np.arange(1, len(h["train_loss"]) + 1)
            ax.semilogy(ep, h["train_loss"], label="Train", color=COLORS[mu])
            ax.semilogy(ep, h["val_loss"], label="Val", linestyle="--", color="black")
            be = models[mu]["training"]["best_epoch"]
            ax.axvline(be, color="gray", linestyle=":", alpha=0.8, label=f"Best ep {be}")
        ax.set_title(f"μ = {mu} Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Standardized MSE")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    _save(fig, "01_train_val_losses.png")

    # 2. Learning rate histories
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for mu in MUS:
        hp = run_dir / f"mu_{mu}" / "history.json"
        if hp.exists():
            h = json.loads(hp.read_text(encoding="utf-8"))
            ax.semilogy(np.arange(1, len(h["lr"]) + 1), h["lr"], label=f"μ={mu}", color=COLORS[mu])
    ax.set_title("Learning Rate Schedules (ReduceLROnPlateau on Val Loss)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.legend()
    ax.grid(alpha=0.25)
    _save(fig, "02_learning_rate_histories.png")

    # 3. Component-wise derivative R^2
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(MUS))
    w = 0.25
    r2x = [models[m]["derivative_validation"]["test"]["overall"]["r2_x"] for m in MUS]
    r2v = [models[m]["derivative_validation"]["test"]["overall"]["r2_v"] for m in MUS]
    r2p = [models[m]["derivative_validation"]["test"]["overall"]["r2_pooled_diagnostic"] for m in MUS]
    ax.bar(x - w, r2x, w, label="Test R² (ẋ)", color="#2b6cb0")
    ax.bar(x, r2v, w, label="Test R² (v̇)", color="#dd6b20")
    ax.bar(x + w, r2p, w, label="Pooled R² (diag)", color="#a0aec0")
    ax.axhline(0.99, color="red", linestyle="--", linewidth=1.2, label="Gate 0.99")
    ax.set_xticks(x, [f"μ={m}" for m in MUS])
    ax.set_ylim(min(0.0, min(r2x + r2v) - 0.05), 1.02)
    ax.set_title("Held-Out Test Component-wise Derivative R²")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    _save(fig, "03_component_derivative_r2.png")

    # 4. Predicted vs analytical derivatives (v̇)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, mu in zip(axes.flat, MUS):
        dp = run_dir / f"mu_{mu}" / "test_deriv_preds.npz"
        if dp.exists():
            z = np.load(dp, allow_pickle=True)
            yt, yp = z["true_y"][:, 1], z["pred_y"][:, 1]
            mn, mx = min(yt.min(), yp.min()), max(yt.max(), yp.max())
            ax.scatter(yt, yp, s=10, alpha=0.7, color=COLORS[mu])
            ax.plot([mn, mx], [mn, mx], "k--", linewidth=1)
        ax.set_title(f"μ = {mu}: Predicted vs Analytical v̇")
        ax.set_xlabel("Analytical v̇")
        ax.set_ylabel("Learned v̇")
        ax.grid(alpha=0.25)
    _save(fig, "04_pred_vs_analytical_derivatives.png")

    # 5. Full two-cycle trajectories (x(t))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, mu in zip(axes.flat, MUS):
        tp = run_dir / f"mu_{mu}" / "rollout_trajs.npz"
        if tp.exists():
            z = np.load(tp)
            if "two_cycle_t" in z:
                ax.plot(z["two_cycle_t"], z["two_cycle_ya"][0], "k-", label="Analytical", linewidth=1.6)
                ax.plot(z["two_cycle_t"], z["two_cycle_yl"][0], "--", color=COLORS[mu], label="Learned", linewidth=1.3)
        ax.set_title(f"μ = {mu}: Two-Cycle x(t)")
        ax.set_xlabel("t")
        ax.set_ylabel("x(t)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    _save(fig, "05_full_trajectories.png")

    # 6. Phase portraits
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, mu in zip(axes.flat, MUS):
        tp = run_dir / f"mu_{mu}" / "rollout_trajs.npz"
        if tp.exists():
            z = np.load(tp)
            if "two_cycle_dense_ya" in z:
                ya, yl = z["two_cycle_dense_ya"], z["two_cycle_dense_yl"]
                ax.plot(ya[0], ya[1], "k-", label="Analytical", linewidth=1.4)
                ax.plot(yl[0], yl[1], "--", color=COLORS[mu], label="Learned", linewidth=1.2)
        ax.set_title(f"μ = {mu}: Phase Portrait")
        ax.set_xlabel("x")
        ax.set_ylabel("v")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    _save(fig, "06_phase_portraits.png")

    # 7. Rapid-transition zooms (around analytical max |v|)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, mu in zip(axes.flat, MUS):
        tp = run_dir / f"mu_{mu}" / "rollout_trajs.npz"
        if tp.exists():
            z = np.load(tp)
            if "two_cycle_dense_t" in z:
                t, ya, yl = z["two_cycle_dense_t"], z["two_cycle_dense_ya"], z["two_cycle_dense_yl"]
                idx = int(np.argmax(np.abs(ya[1])))
                half = max(15, int(0.03 * len(t)))
                lo, hi = max(0, idx - half), min(len(t), idx + half)
                ax.plot(t[lo:hi], ya[1, lo:hi], "k-", label="Analytical")
                ax.plot(t[lo:hi], yl[1, lo:hi], "--", color=COLORS[mu], label="Learned")
        ax.set_title(f"μ = {mu}: Rapid-Transition Zoom (v)")
        ax.set_xlabel("t")
        ax.set_ylabel("v(t)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    _save(fig, "07_rapid_transition_zooms.png")

    # 8. Slow-manifold zooms
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, mu in zip(axes.flat, MUS):
        tp = run_dir / f"mu_{mu}" / "rollout_trajs.npz"
        if tp.exists():
            z = np.load(tp)
            if "two_cycle_dense_t" in z:
                t, ya, yl = z["two_cycle_dense_t"], z["two_cycle_dense_ya"], z["two_cycle_dense_yl"]
                hi = max(50, int(0.2 * len(t)))
                ax.plot(t[:hi], ya[0, :hi], "k-", label="Analytical")
                ax.plot(t[:hi], yl[0, :hi], "--", color=COLORS[mu], label="Learned")
        ax.set_title(f"μ = {mu}: Slow-Manifold Zoom (x)")
        ax.set_xlabel("t")
        ax.set_ylabel("x(t)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    _save(fig, "08_slow_manifold_zooms.png")

    # 9. Pointwise trajectory errors
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, mu in zip(axes.flat, MUS):
        tp = run_dir / f"mu_{mu}" / "rollout_trajs.npz"
        if tp.exists():
            z = np.load(tp)
            if "two_cycle_dense_t" in z:
                t, ya, yl = z["two_cycle_dense_t"], z["two_cycle_dense_ya"], z["two_cycle_dense_yl"]
                err = np.sqrt(np.sum((yl - ya) ** 2, axis=0))
                ax.semilogy(t, np.maximum(err, 1e-12), color=COLORS[mu])
        ax.set_title(f"μ = {mu}: Pointwise L2 Error")
        ax.set_xlabel("t")
        ax.set_ylabel("||y_learned - y_ana||_2")
        ax.grid(alpha=0.25)
    _save(fig, "09_pointwise_trajectory_errors.png")

    # 10. Period and peak velocity errors
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(MUS))
    per_e = [models[m]["rollout_validation"].get("rollouts", {}).get("two_cycle", {}).get("period_err_pct") or 0.0 for m in MUS]
    pk_e = [models[m]["rollout_validation"].get("rollouts", {}).get("two_cycle", {}).get("peak_vel_err_pct") or 0.0 for m in MUS]
    ax.bar(x - 0.18, per_e, 0.35, label="Period error (%)", color="#3182ce")
    ax.bar(x + 0.18, pk_e, 0.35, label="Peak velocity error (%)", color="#e53e3e")
    ax.axhline(2.0, color="#3182ce", linestyle=":", label="Period gate (2%)")
    ax.axhline(5.0, color="#e53e3e", linestyle="--", label="Peak vel gate (5%)")
    ax.set_xticks(x, [f"μ={m}" for m in MUS])
    ax.set_ylabel("Relative Error (%)")
    ax.set_title("Two-Cycle Period & Peak Velocity Errors")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    _save(fig, "10_period_and_peak_errors.png")

    # 11. Analytical vs learned spectral radius
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ra = [models[m]["stiffness"]["common_states_analytical"]["rho_max"] for m in MUS]
    rl = [models[m]["stiffness"]["common_states_learned"]["rho_max"] for m in MUS]
    ax.bar(x - 0.18, ra, 0.35, label="Analytical ρ_max", color="#2d3748")
    ax.bar(x + 0.18, rl, 0.35, label="Learned ρ_max", color="#38a169")
    ax.set_xticks(x, [f"μ={m}" for m in MUS])
    ax.set_ylabel("Spectral Radius ρ_max (common test states)")
    ax.set_title("Analytical vs Learned Maximum Spectral Radius")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    _save(fig, "11_spectral_radius_comparison.png")

    # 12. Jacobian eigenvalue distributions
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, mu in zip(axes.flat, MUS):
        sa = models[mu]["stiffness"]["common_states_analytical"]
        sl = models[mu]["stiffness"]["common_states_learned"]
        ax.scatter(sa["eig_real_sample"], sa["eig_imag_sample"], s=10, alpha=0.5, color="black", label="Analytical")
        ax.scatter(sl["eig_real_sample"], sl["eig_imag_sample"], s=10, alpha=0.5, color=COLORS[mu], label="Learned")
        ax.axvline(0, color="gray", linestyle=":", linewidth=0.8)
        ax.set_title(f"μ = {mu}: Eigenvalues (common test states)")
        ax.set_xlabel("Re(λ)")
        ax.set_ylabel("Im(λ)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    _save(fig, "12_jacobian_eigenvalue_distributions.png")

    # 13. Stiffness diagnostics vs mu
    fig, ax = plt.subplots(figsize=(8, 4.5))
    mu_vals = [float(m) for m in MUS]
    ratios = [models[m]["stiffness"]["rho_max_ratio_learned_to_analytical"] for m in MUS]
    jfrob = [models[m]["stiffness"]["jacobian_frob_rel_err_median"] for m in MUS]
    ax.plot(mu_vals, ratios, "o-", label="ρ_max ratio (learned/ana)", color="#2b6cb0")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Stiffness parameter μ")
    ax.set_ylabel("Ratio / Discrepancy")
    ax.plot(mu_vals, jfrob, "s--", label="Median Jacobian rel Frobenius err", color="#d69e2e")
    ax.set_title("Learned Stiffness Preservation Diagnostics vs μ")
    ax.legend()
    ax.grid(alpha=0.25)
    _save(fig, "13_stiffness_diagnostics_vs_mu.png")

    # 14. Trajectory accuracy vs stiffness preservation
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    l2s = [models[m]["rollout_validation"].get("rollouts", {}).get("two_cycle", {}).get("primary_rel_l2") or np.nan for m in MUS]
    for m, l2v, rv in zip(MUS, l2s, ratios):
        if np.isfinite(l2v):
            ax.scatter([l2v], [rv], s=90, color=COLORS[m], label=f"μ={m}")
            ax.annotate(f"μ={m}", (l2v, rv), textcoords="offset points", xytext=(6, 4))
    ax.axvline(0.05, color="red", linestyle="--", linewidth=1, label="L2 gate (0.05)")
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("Two-cycle transition-resolved rel L2")
    ax.set_ylabel("ρ_max ratio (learned / analytical)")
    ax.set_title("Trajectory Fidelity vs Stiffness Preservation")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    _save(fig, "14_accuracy_vs_stiffness.png")

    # 15. Model admission matrix
    cols = ["DERIVATIVE_FIDELITY", "TRAJECTORY_FIDELITY", "STIFFNESS_PRESERVATION", "FUTURE_BENCHMARK_ELIGIBILITY"]
    mat = np.zeros((len(MUS), len(cols)))
    labels = []
    for i, m in enumerate(MUS):
        row_l = []
        for j, c in enumerate(cols):
            val = models[m]["admission"][c]
            row_l.append(val)
            mat[i, j] = 1.0 if val in ("PASS", "ELIGIBLE") else (0.5 if "DIAG" in val else 0.0)
        labels.append(row_l)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.imshow(mat, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(cols)), ["Deriv\nFidelity", "Trajectory\nFidelity", "Stiffness\n(Diagnostic)", "Benchmark\nEligible"])
    ax.set_yticks(range(len(MUS)), [f"μ = {m}" for m in MUS])
    for i in range(len(MUS)):
        for j in range(len(cols)):
            ax.text(j, i, labels[i][j], ha="center", va="center", fontsize=8.5, fontweight="bold")
    ax.set_title("Experiment 5B Phase 2 Pilot Model Admission Matrix")
    _save(fig, "15_model_admission_matrix.png")

    return saved


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    saved = make_all_plots(args.run_dir, args.output_dir)
    print(f"Generated {len(saved)} plots in {args.output_dir or (args.run_dir / 'plots')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
