"""Reproducible plotting script for Exp 3A primary pilot benchmark (reads saved JSON only)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "experiments" / "logs" / "exp3a_pilot_primary" / "exp3a_pilot_primary_results_public.json"
DEFAULT_PLOT_DIR = ROOT_DIR / "runs" / "regenerated_figures" / "exp3a_pilot_bench"
PLOT_DIR = DEFAULT_PLOT_DIR


def main(argv: list[str] | None = None) -> int:
    import argparse
    global PLOT_DIR
    ap = argparse.ArgumentParser(description="Regenerate Exp 3A primary pilot benchmark plots from published JSON.")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_PLOT_DIR)
    args = ap.parse_args(argv)
    PLOT_DIR = args.output_dir.resolve()
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    recs = data["records"]
    rk = sorted([r for r in recs if r["solver_name"] == "rk4"], key=lambda r: r["width"])
    dp = sorted([r for r in recs if r["solver_name"] == "dopri5"], key=lambda r: r["width"])
    widths = [r["width"] for r in rk]
    params = [r["num_params"] for r in rk]
    ordered = rk + dp
    labels = [f"{r['solver_name'].upper()} W{r['width']}" for r in ordered]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.errorbar(widths, [r["runtime_ms_median"] for r in rk], yerr=[r["runtime_ms_iqr"] / 2 for r in rk], marker="o", capsize=4, lw=1.8, label="RK4 (fixed 800 NFE)")
    ax.errorbar(widths, [r["runtime_ms_median"] for r in dp], yerr=[r["runtime_ms_iqr"] / 2 for r in dp], marker="s", capsize=4, lw=1.8, label="Dopri5 (adaptive 1e-5/1e-7)")
    ax.set_xticks(widths)
    ax.set_xlabel("Hidden layer width W")
    ax.set_ylabel("Median CPU runtime (ms) ± IQR/2")
    ax.set_title("Exp 3A Primary Pilot: Width vs. Wall-Clock Runtime")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "width_vs_runtime.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(widths, [r["nfe_median"] for r in rk], marker="o", lw=1.8, label="RK4 (fixed)")
    ax.plot(widths, [r["nfe_median"] for r in dp], marker="s", lw=1.8, label="Dopri5 (adaptive)")
    ax.set_xticks(widths)
    ax.set_xlabel("Hidden layer width W")
    ax.set_ylabel("Median NFE (vector-field evaluations)")
    ax.set_title("Exp 3A Primary Pilot: Width vs. NFE")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "width_vs_nfe.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.errorbar(params, [r["tf_median_us"] for r in rk], yerr=[r["tf_iqr_us"] / 2 for r in rk], marker="D", capsize=4, lw=1.8, color="#2ca02c", label="Isolated T_f (median ± IQR/2)")
    for r in rk:
        ax.annotate(f"W={r['width']}", (r["num_params"], r["tf_median_us"]), textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.set_xlabel("Parameter count")
    ax.set_ylabel("Isolated forward latency T_f (µs)")
    ax.set_title("Exp 3A Primary Pilot: Parameter Count vs. Isolated T_f")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "params_vs_tf.png", dpi=150)
    plt.close(fig)

    tnet = np.array([r["t_net_hat_ms"] for r in ordered])
    tres = np.array([r["t_residual_clipped_ms_est"] for r in ordered])
    x = np.arange(len(ordered))
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.bar(x, tnet, label="Est. network time (NFE × T_f)", color="#1f77b4")
    ax.bar(x, tres, bottom=tnet, label="Est. non-network residual (T_total − NFE × T_f)", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15)
    ax.set_ylabel("Time (ms)")
    ax.set_title("Exp 3A Primary Pilot: Estimated Network Time vs. Residual")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "network_vs_residual.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.scatter([r["runtime_ms_median"] for r in rk], [r["phys_rel_l2"] for r in rk], s=80, marker="o", label="RK4")
    ax.scatter([r["runtime_ms_median"] for r in dp], [r["phys_rel_l2"] for r in dp], s=80, marker="s", label="Dopri5")
    for r in ordered:
        ax.annotate(f"{r['solver_name'][0].upper()}-W{r['width']}", (r["runtime_ms_median"], r["phys_rel_l2"]), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_yscale("log")
    ax.set_xlabel("Median CPU runtime (ms)")
    ax.set_ylabel("Full-horizon physical Rel-L2 (log scale)")
    ax.set_title("Exp 3A Primary Pilot: Runtime vs. Physical Prediction Error")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "runtime_vs_phys_error.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.boxplot([r["raw_runtimes_ms"] for r in ordered], tick_labels=labels, showfliers=True)
    ax.set_ylabel("Wall-clock runtime per solve (ms)")
    ax.set_title("Exp 3A Primary Pilot: Raw Timing Distributions (n=15 each, interleaved)")
    ax.grid(True, axis="y", alpha=0.25)
    plt.xticks(rotation=15)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "raw_timing_distributions.png", dpi=150)
    plt.close(fig)

    print(f"Saved 6 plots to {PLOT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
