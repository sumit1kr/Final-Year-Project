"""Generate key diagnostic plots for Experiment 5B Phase 2D (V0/V1/V2/V3)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

VCOL = {"V0": "#000000", "V1": "#d62728", "V2": "#2ca02c", "V3": "#1f77b4"}
PRIMARY = ("A_1", "A_10", "A_50", "A_100")


def make_plots(run_dir: Path, out_dir: Path | None = None) -> list[str]:
    pdir = out_dir or (run_dir / "plots")
    pdir.mkdir(parents=True, exist_ok=True)
    s = json.loads((run_dir / "phase2d_summary.json").read_text(encoding="utf-8"))
    models = s["models"]
    saved: list[str] = []

    def _save(fig: plt.Figure, name: str) -> None:
        fig.tight_layout()
        fig.savefig(pdir / name, dpi=150)
        plt.close(fig)
        saved.append(name)

    # 1. Full trajectories V0/V1/V2/V3
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    for ax, key in zip(axes.flat, PRIMARY):
        for var in ("V0", "V1", "V2", "V3"):
            tp = run_dir / "trajs" / f"{key}_{var}.npz"
            if tp.exists():
                z = np.load(tp)
                ls = "-" if var == "V0" else "--"
                lw = 1.8 if var == "V0" else 1.2
                ax.plot(z["t"], z["yl"][0], linestyle=ls, linewidth=lw, color=VCOL[var], label=var)
        ax.set_title(f"{key}: Two-Cycle x(t) (V0–V3)")
        ax.set_xlabel("t")
        ax.set_ylabel("x(t)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    _save(fig, "07_v0123_full_trajectories.png")

    # 2. Phase portraits V0/V1/V2/V3
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, key in zip(axes.flat, PRIMARY):
        for var in ("V0", "V1", "V2", "V3"):
            tp = run_dir / "trajs" / f"{key}_{var}.npz"
            if tp.exists():
                z = np.load(tp)
                ls = "-" if var == "V0" else "--"
                lw = 1.6 if var == "V0" else 1.1
                ax.plot(z["yl"][0], z["yl"][1], linestyle=ls, linewidth=lw, color=VCOL[var], label=var)
        ax.set_title(f"{key}: Phase Portrait (V0–V3)")
        ax.set_xlabel("x")
        ax.set_ylabel("v")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    _save(fig, "08_v0123_phase_portraits.png")

    # 3. Trajectory error by intervention (two-cycle rel L2)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(len(PRIMARY))
    for j, var in enumerate(("V1", "V2", "V3")):
        vals = [models[k]["variants"][var]["rollouts"].get("two_cycle", {}).get("rel_l2") or np.nan for k in PRIMARY]
        ax.bar(x + (j - 1) * 0.25, vals, 0.24, label=var, color=VCOL[var])
    ax.axhline(0.05, color="red", linestyle="--", label="5% gate")
    ax.set_xticks(x, PRIMARY)
    ax.set_ylabel("Two-Cycle Rel L2 Error")
    ax.set_title("Phase 2D: Structural Intervention Trajectory Error (V1 vs V2 vs V3)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    _save(fig, "11_trajectory_error_by_intervention.png")

    # 4. Intervention outcome matrix (6 models x 3 neural variants)
    keys = [k for k in ("A_1", "A_10", "A_50", "A_100", "B_50", "B_100") if k in models]
    mat = np.zeros((len(keys), 3))
    txts = []
    for i, k in enumerate(keys):
        row_t = []
        for j, var in enumerate(("V1", "V2", "V3")):
            tc = models[k]["variants"][var]["rollouts"].get("two_cycle", {})
            l2 = tc.get("rel_l2")
            per = tc.get("period_err_pct")
            pk = tc.get("peak_vel_err_pct")
            ok = l2 is not None and l2 <= 0.05 and per is not None and per <= 2.0 and pk is not None and pk <= 5.0
            n_osc = tc.get("completed_oscillations", 0)
            if ok:
                mat[i, j] = 1.0
                row_t.append(f"PASS\nL2={l2:.3f}")
            elif n_osc and n_osc >= 1:
                mat[i, j] = 0.5
                row_t.append(f"OSC({n_osc})\nL2={l2:.2f}" if l2 is not None else f"OSC({n_osc})")
            else:
                mat[i, j] = 0.0
                row_t.append(f"FAIL\nL2={l2:.2f}" if l2 is not None else "FAIL")
        txts.append(row_t)
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks([0, 1, 2], ["V1\n(Original NN)", "V2\n(dx/dt = v)", "V3\n(dv/dt = ana)"])
    ax.set_yticks(range(len(keys)), keys)
    for i in range(len(keys)):
        for j in range(3):
            ax.text(j, i, txts[i][j], ha="center", va="center", fontsize=8.5, fontweight="bold")
    ax.set_title("Phase 2D Structural Failure Isolation Outcome Matrix")
    _save(fig, "14_intervention_outcome_matrix.png")

    # 5. Artificial equilibrium counts (V1 vs V2 vs V3)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    xk = np.arange(len(keys))
    for j, var in enumerate(("V1", "V2", "V3")):
        vals = [models[k]["variants"][var]["equilibria"]["num_artificial_stable"] for k in keys]
        ax.bar(xk + (j - 1) * 0.25, vals, 0.24, label=var, color=VCOL[var])
    ax.set_xticks(xk, keys)
    ax.set_ylabel("Count of Artificial Stable Equilibria")
    ax.set_title("Artificial Stable Equilibria Detected (Multi-Start + 1D V2 Scan)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    _save(fig, "02_artificial_equilibria_counts.png")

    # 6. Slow-manifold kinematic identity vs acceleration RMSE
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    id_rmses = [models[k]["slow_geometry"]["slow_kinematic_id_rmse"] for k in keys]
    ac_rmses = [models[k]["slow_geometry"]["slow_accel_rmse"] for k in keys]
    axes[0].bar(keys, id_rmses, color="#2b6cb0")
    axes[0].set_title("Slow-Manifold Kinematic Error RMSE |NN₁ - v|")
    axes[1].bar(keys, ac_rmses, color="#dd6b20")
    axes[1].set_title("Slow-Manifold Accel Error RMSE |NN₂ - f₂|")
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    _save(fig, "06_slow_manifold_drift_errors.png")

    return saved


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    saved = make_plots(args.run_dir)
    print(f"Generated {len(saved)} Phase 2D plots in {args.run_dir / 'plots'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
