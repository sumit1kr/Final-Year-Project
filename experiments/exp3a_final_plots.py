"""Regenerate Experiment 3A Final Multi-Seed benchmark figures from saved public JSON.

Uses only repository-relative paths. Does not execute training or benchmarking.
"""
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FINAL_JSON = ROOT / "experiments" / "logs" / "exp3a_final" / "bench" / "exp3a_final_primary_results_public.json"
PILOT_JSON = ROOT / "experiments" / "logs" / "exp3a_pilot_primary" / "exp3a_pilot_primary_results_public.json"
DEFAULT_OUT_DIR = ROOT / "runs" / "regenerated_figures" / "exp3a_final_bench"


def generate_plots(final_json: Path = FINAL_JSON, pilot_json: Path = PILOT_JSON, plots_dir: Path = DEFAULT_OUT_DIR) -> int:
    plots_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(final_json.read_text(encoding="utf-8"))
    pilot = json.loads(pilot_json.read_text(encoding="utf-8"))

    records = data["records"]
    by_key = {(r["solver_name"], r["width"], r["training_seed"]): r for r in records}
    pilot_by_key = {(r["solver_name"], r["width"], r["training_seed"]): r for r in pilot["records"]}

    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 180,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    seed_colors = {42: "#1f77b4", 100: "#ff7f0e", 2026: "#2ca02c"}
    seed_markers = {42: "o", 100: "s", 2026: "^"}
    rk4_color, dop_color = "#1f77b4", "#d62728"
    net_color, res_color = "#2b6cb0", "#ed8936"
    widths_all = [32, 64, 128, 256]
    widths_bal = [64, 128, 256]
    x_pos = {32: 0, 64: 1, 128: 2, 256: 3}
    mean_xs = [x_pos[w] for w in widths_bal]

    # 1. width_vs_rk4_runtime.png
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    for s in (42, 100, 2026):
        ws = [w for w in widths_all if ("rk4", w, s) in by_key]
        ax.plot([x_pos[w] for w in ws], [by_key[("rk4", w, s)]["runtime_ms_median"] for w in ws],
                marker=seed_markers[s], color=seed_colors[s], alpha=0.85, linewidth=1.6, label=f"Seed {s}")
    ax.plot(mean_xs, [statistics.mean(by_key[("rk4", w, s)]["runtime_ms_median"] for s in (42, 100, 2026)) for w in widths_bal],
            "k--", linewidth=2.0, marker="D", markersize=6, label="Group A mean (n=3)")
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["W32\n(1,218p, n=2)", "W64\n(4,482p, n=3)", "W128\n(17,154p, n=3)", "W256\n(67,074p, n=3)"])
    ax.set_ylabel("Median Wall-Clock Runtime (ms)")
    ax.set_title("Exp 3A Final: Width vs. RK4 Runtime (Fixed NFE = 800)")
    ax.legend(frameon=True, fontsize=9)
    ax.annotate("W32: n=2 seeds only\n(seed 42 failed Tier 2)", xy=(0, 32.74), xytext=(0.15, 34.9),
                fontsize=8, color="#444444", arrowprops=dict(arrowstyle="->", color="#777777", lw=0.9))
    plt.tight_layout()
    plt.savefig(plots_dir / "width_vs_rk4_runtime.png")
    plt.close(fig)

    # 2. width_vs_dopri5_runtime.png
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    for s in (42, 100, 2026):
        ws = [w for w in widths_all if ("dopri5", w, s) in by_key]
        ax.plot([x_pos[w] for w in ws], [by_key[("dopri5", w, s)]["runtime_ms_median"] for w in ws],
                marker=seed_markers[s], color=seed_colors[s], alpha=0.85, linewidth=1.6, label=f"Seed {s}")
    ax.plot(mean_xs, [statistics.mean(by_key[("dopri5", w, s)]["runtime_ms_median"] for s in (42, 100, 2026)) for w in widths_bal],
            "k--", linewidth=2.0, marker="D", markersize=6, label="Group A mean (n=3)")
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["W32\n(1,218p, n=2)", "W64\n(4,482p, n=3)", "W128\n(17,154p, n=3)", "W256\n(67,074p, n=3)"])
    ax.set_ylabel("Median Wall-Clock Runtime (ms)")
    ax.set_title("Exp 3A Final: Width vs. Dopri5 Runtime (rtol=1e-5, atol=1e-7)")
    ax.legend(frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig(plots_dir / "width_vs_dopri5_runtime.png")
    plt.close(fig)

    # 3. width_vs_dopri5_nfe.png
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    for s in (42, 100, 2026):
        ws = [w for w in widths_all if ("dopri5", w, s) in by_key]
        ax.plot([x_pos[w] for w in ws], [by_key[("dopri5", w, s)]["nfe_median"] for w in ws],
                marker=seed_markers[s], color=seed_colors[s], alpha=0.85, linewidth=1.6, label=f"Seed {s}")
    ax.plot(mean_xs, [statistics.mean(by_key[("dopri5", w, s)]["nfe_median"] for s in (42, 100, 2026)) for w in widths_bal],
            "k--", linewidth=2.0, marker="D", markersize=6, label="Group A mean (n=3)")
    ax.axhline(800, color=rk4_color, linestyle=":", linewidth=1.6, label="RK4 fixed NFE = 800")
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["W32\n(n=2)", "W64\n(n=3)", "W128\n(n=3)", "W256\n(n=3)"])
    ax.set_ylabel("Observed NFE")
    ax.set_ylim(590, 825)
    ax.set_title("Exp 3A Final: Width vs. Adaptive Dopri5 NFE")
    ax.legend(frameon=True, fontsize=9, loc="lower right")
    plt.tight_layout()
    plt.savefig(plots_dir / "width_vs_dopri5_nfe.png")
    plt.close(fig)

    # 4. params_vs_tf.png
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    for s in (42, 100, 2026):
        ws = [w for w in widths_all if ("rk4", w, s) in by_key]
        ax.scatter([by_key[("rk4", w, s)]["num_params"] for w in ws],
                   [by_key[("rk4", w, s)]["tf_median_us"] for w in ws],
                   marker=seed_markers[s], color=seed_colors[s], s=55, alpha=0.9, label=f"Seed {s}")
    all_ps = [by_key[("rk4", w, 100)]["num_params"] for w in widths_all]
    all_tfs = [statistics.mean(by_key[("rk4", w, s)]["tf_median_us"] for s in ([100, 2026] if w == 32 else [42, 100, 2026])) for w in widths_all]
    ax.plot(all_ps, all_tfs, "k--", linewidth=1.5, alpha=0.7, label="Width mean")
    ax.set_xscale("log")
    ax.set_xlabel("Parameter Count (log scale)")
    ax.set_ylabel("Isolated Forward Latency T_f (µs)")
    ax.set_title("Exp 3A Final: Parameter Count vs. Isolated Forward Latency (T_f)")
    for w, p, t in zip(widths_all, all_ps, all_tfs):
        ax.annotate(f"W{w}", xy=(p, t), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold")
    ax.annotate("55.1× params (W32→W256)\n→ only +15.1% mean T_f", xy=(all_ps[-1], all_tfs[-1]), xytext=(5500, 23.6),
                fontsize=8.5, bbox=dict(boxstyle="round,pad=0.3", fc="#f8f9fa", ec="#aaaaaa"),
                arrowprops=dict(arrowstyle="->", color="#666666", lw=0.9))
    ax.legend(frameon=True, fontsize=9, loc="upper left")
    plt.tight_layout()
    plt.savefig(plots_dir / "params_vs_tf.png")
    plt.close(fig)

    # 5. nfe_vs_runtime_both_solvers.png
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    for solver, color, label in (("rk4", rk4_color, "RK4 (fixed step)"), ("dopri5", dop_color, "Dopri5 (adaptive)")):
        recs = [r for r in records if r["solver_name"] == solver]
        ax.scatter([r["nfe_median"] for r in recs], [r["runtime_ms_median"] for r in recs],
                   s=[25 + 22 * x_pos[r["width"]] for r in recs], color=color, alpha=0.82, edgecolors="white", linewidth=0.6, label=label)
    ax.set_xlabel("Observed NFE")
    ax.set_ylabel("Median Wall-Clock Runtime (ms)")
    ax.set_title("Exp 3A Final: Cross-Solver NFE vs. Runtime\nRanking Inversion (11 Checkpoints)")
    ax.annotate("Dopri5: 14–23% FEWER NFE\nyet 1.66–1.80× SLOWER", xy=(668, 59.0), xytext=(618, 46.5),
                fontsize=8.8, bbox=dict(boxstyle="round,pad=0.35", fc="#fff5f5", ec=dop_color, alpha=0.9),
                arrowprops=dict(arrowstyle="->", color=dop_color, lw=1.0))
    ax.set_xlim(600, 820)
    ax.set_ylim(28, 66)
    ax.legend(frameon=True, fontsize=9, loc="lower left")
    plt.tight_layout()
    plt.savefig(plots_dir / "nfe_vs_runtime_both_solvers.png")
    plt.close(fig)

    # 6. network_vs_residual_breakdown.png
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.5), sharey=True)
    for ax, solver, title in ((axes[0], "rk4", "RK4 (Fixed NFE = 800)"), (axes[1], "dopri5", "Dopri5 (Adaptive)")):
        labels, t_nets, t_ress = [], [], []
        for w in widths_all:
            seeds = [100, 2026] if w == 32 else [42, 100, 2026]
            t_nets.append(statistics.mean(by_key[(solver, w, s)]["t_net_hat_ms"] for s in seeds))
            t_ress.append(statistics.mean(by_key[(solver, w, s)]["t_residual_raw_ms_est"] for s in seeds))
            labels.append(f"W{w}\n(n={len(seeds)})")
        x = np.arange(len(labels))
        ax.bar(x, t_nets, color=net_color, width=0.58, label="Estimated network (NFE × T_f)")
        ax.bar(x, t_ress, bottom=t_nets, color=res_color, width=0.58, label="Estimated non-network residual")
        for i, (tn, tr) in enumerate(zip(t_nets, t_ress)):
            tot = tn + tr
            ax.text(i, tn / 2, f"{tn:.1f}", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
            ax.text(i, tn + tr / 2, f"{tr:.1f}\n({tr/tot*100:.0f}%)", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title(title)
        if ax is axes[0]:
            ax.set_ylabel("Mean Runtime Decomposition (ms)")
    axes[1].set_ylim(0, 74)
    axes[1].legend(frameon=True, fontsize=8.5, loc="upper left")
    fig.suptitle("Exp 3A Final: Estimated Network Time vs. Non-Network Residual (Derived Estimate)", fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(plots_dir / "network_vs_residual_breakdown.png", bbox_inches="tight")
    plt.close(fig)

    # 7. runtime_vs_phys_error.png
    fig, ax = plt.subplots(figsize=(7.6, 4.7))
    for solver, color, marker, label in (("rk4", rk4_color, "o", "RK4"), ("dopri5", dop_color, "s", "Dopri5")):
        recs = [r for r in records if r["solver_name"] == solver]
        for r in recs:
            ax.scatter(r["runtime_ms_median"], r["phys_rel_l2"], color=color, marker=marker, s=50, alpha=0.82)
        w_xs = [statistics.mean(by_key[(solver, w, s)]["runtime_ms_median"] for s in ([100, 2026] if w == 32 else [42, 100, 2026])) for w in widths_all]
        w_ys = [statistics.mean(by_key[(solver, w, s)]["phys_rel_l2"] for s in ([100, 2026] if w == 32 else [42, 100, 2026])) for w in widths_all]
        ax.plot(w_xs, w_ys, color=color, linestyle="--", linewidth=1.4, alpha=0.75, label=f"{label} (width mean)")
        for w, wx, wy in zip(widths_all, w_xs, w_ys):
            ax.annotate(f"W{w}", xy=(wx, wy), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8, color=color)
    ax.set_yscale("log")
    ax.set_xlabel("Median Wall-Clock Runtime (ms)")
    ax.set_ylabel("Full-Horizon Physical Relative L2 Error (log scale)")
    ax.set_title("Exp 3A Final: Runtime vs. Physical Trajectory Error")
    ax.legend(frameon=True, fontsize=9, loc="upper right")
    plt.tight_layout()
    plt.savefig(plots_dir / "runtime_vs_phys_error.png")
    plt.close(fig)

    # 8. per_seed_solver_runtime_ratios.png
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    pairs, labels = [], []
    for w in widths_all:
        for s in ([100, 2026] if w == 32 else [42, 100, 2026]):
            ratio = by_key[("dopri5", w, s)]["runtime_ms_median"] / by_key[("rk4", w, s)]["runtime_ms_median"]
            pairs.append((w, s, ratio))
            labels.append(f"W{w}\ns{s}")
    x = np.arange(len(pairs))
    ax.bar(x, [p[2] for p in pairs], color=[seed_colors[s] for _, s, _ in pairs], width=0.65, alpha=0.9, edgecolor="white")
    ax.axhline(1.0, color="#333333", linestyle="--", linewidth=1.2)
    for i, (_, _, rt) in enumerate(pairs):
        ax.text(i, rt + 0.018, f"{rt:.2f}×", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylim(0, 2.02)
    ax.set_ylabel("Dopri5 / RK4 Median Runtime Ratio")
    ax.set_title("Exp 3A Final: Per-Checkpoint Dopri5 / RK4 Runtime Ratio")
    ax.legend(handles=[Patch(facecolor=seed_colors[s], label=f"Seed {s}") for s in (42, 100, 2026)],
              frameon=True, fontsize=8.5, loc="lower right")
    plt.tight_layout()
    plt.savefig(plots_dir / "per_seed_solver_runtime_ratios.png")
    plt.close(fig)

    # 9. raw_timing_distributions.png
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, solver, color, title in ((axes[0], "rk4", rk4_color, "RK4 Raw Timings (n=15 each)"),
                                     (axes[1], "dopri5", dop_color, "Dopri5 Raw Timings (n=15 each)")):
        groups, labels = [], []
        for w in widths_all:
            for s in ([100, 2026] if w == 32 else [42, 100, 2026]):
                groups.append(by_key[(solver, w, s)]["raw_runtimes_ms"])
                labels.append(f"W{w}\ns{s}")
        bp = ax.boxplot(groups, patch_artist=True, showfliers=True, medianprops=dict(color="black", linewidth=1.4))
        for patch in bp["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
        ax.set_xticklabels(labels, fontsize=7.2)
        ax.set_ylabel("Wall-Clock Runtime (ms)")
        ax.set_title(title)
    fig.suptitle("Exp 3A Final: Raw Measured Timing Distributions (330 Total Observations, 0 High-IQR Flags)", fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(plots_dir / "raw_timing_distributions.png", bbox_inches="tight")
    plt.close(fig)

    # 10. pilot_vs_final_seed42_benchmark.png
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
    for ax, solver, color, title in ((axes[0], "rk4", rk4_color, "RK4 (Seed 42): Pilot vs. Final"),
                                     (axes[1], "dopri5", dop_color, "Dopri5 (Seed 42): Pilot vs. Final")):
        x, w = np.arange(3), 0.34
        p_vals = [pilot_by_key[(solver, width, 42)]["runtime_ms_median"] for width in widths_bal]
        f_vals = [by_key[(solver, width, 42)]["runtime_ms_median"] for width in widths_bal]
        ax.bar(x - w / 2, p_vals, w, color=color, alpha=0.55, edgecolor=color, linewidth=1.2, label="Pilot session (PR #7)")
        ax.bar(x + w / 2, f_vals, w, color=color, alpha=0.95, edgecolor="black", linewidth=0.7, label="Final session (this run)")
        for i, (pv, fv) in enumerate(zip(p_vals, f_vals)):
            ax.text(i, max(pv, fv) + 0.6, f"{(fv - pv) / pv * 100.0:+.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(["W64", "W128", "W256"])
        ax.set_ylabel("Median Runtime (ms)")
        ax.set_ylim(0, max(max(p_vals), max(f_vals)) * 1.18)
        ax.set_title(title)
        ax.legend(frameon=True, fontsize=8.5, loc="lower right")
    fig.suptitle("Cross-Session Reproducibility (Seed 42, Bit-for-Bit Identical Weights)", fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(plots_dir / "pilot_vs_final_seed42_benchmark.png", bbox_inches="tight")
    plt.close(fig)

    return len(list(plots_dir.glob("*.png")))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Regenerate Exp 3A final benchmark plots from published JSON.")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()
    n = generate_plots(plots_dir=args.output_dir.resolve())
    print(f"Regenerated {n} figures in {args.output_dir.resolve()}")
