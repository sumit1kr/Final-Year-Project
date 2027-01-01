"""Generate publication-quality Phase 3B plots from full 144-config evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make_plots(run_dir: Path) -> list[str]:
    pdir = run_dir / "plots"
    pdir.mkdir(parents=True, exist_ok=True)
    s = json.loads((run_dir / "phase3b_full_summary.json").read_text(encoding="utf-8"))
    rows = [r for r in s["rows"] if r["status"] == "CONVERGED"]
    mic = s["microbenchmarks"]
    saved: list[str] = []

    def _save(fig: plt.Figure, name: str) -> None:
        fig.tight_layout()
        fig.savefig(pdir / name, dpi=150)
        plt.close(fig)
        saved.append(name)

    # 1. NFE vs Runtime across all 144 configs
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    for sys_n, mk, col in (("analytical", "o", "#2b6cb0"), ("E3", "s", "#d62728")):
        rs = [r for r in rows if r["system"] == sys_n]
        ax.scatter([r["reported_nfev"] for r in rs], [r["median_ms"] for r in rs], marker=mk, s=42, alpha=0.8, color=col, label=sys_n)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Reported NFE")
    ax.set_ylabel("Median Wall-Clock Runtime (ms)")
    ax.set_title("Phase 3B (144 Configs): Reported NFE vs Measured Runtime")
    ax.legend()
    ax.grid(alpha=0.25)
    _save(fig, "03_nfe_vs_runtime_all.png")

    # 2. Explicit vs implicit crossover (two_cycle, primary 1e-5/1e-7)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    mus = (10, 50, 100)
    for ax, sys_n in zip(axes, ("analytical", "E3")):
        for sv, col in (("RK45", "#e53e3e"), ("DOP853", "#dd6b20"), ("Radau_jac", "#2b6cb0"), ("Radau_FD", "#63b3ed"), ("BDF_jac", "#2f855a")):
            ys = []
            for mu in mus:
                m = [r for r in rows if r["mu"] == mu and r["system"] == sys_n and r["solver_label"] == sv and r["tier"] == "primary" and r["horizon"] == "two_cycle"]
                ys.append(m[0]["median_ms"] if m else np.nan)
            ax.plot(mus, ys, "o-", label=sv, color=col)
        ax.set_yscale("log")
        ax.set_xticks(mus, [f"μ={m}" for m in mus])
        ax.set_ylabel("Median Runtime (ms)")
        ax.set_title(f"{sys_n}: Two-Cycle Primary Crossover")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    _save(fig, "05_explicit_implicit_crossover.png")

    # 3. Accuracy vs Runtime (two_cycle, E3, all tiers)
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    for sv, mk in (("RK45", "o"), ("DOP853", "s"), ("Radau_jac", "^"), ("Radau_FD", "v"), ("BDF_jac", "D"), ("BDF_FD", "P")):
        rs = [r for r in rows if r["system"] == "E3" and r["horizon"] == "two_cycle" and r["solver_label"] == sv]
        ax.scatter([r["num_err_same_field_teval"] for r in rs], [r["median_ms"] for r in rs], marker=mk, s=55, alpha=0.85, label=sv)
    ax.axvline(1e-3, color="red", linestyle="--", linewidth=0.9, label="1e-3 filter")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Numerical Error vs Same-Field Reference")
    ax.set_ylabel("Median Runtime (ms)")
    ax.set_title("Phase 3B: E3 Neural ODE Accuracy vs Runtime (Two-Cycle)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    _save(fig, "12_accuracy_vs_runtime_e3.png")

    # 4. P5 non-overlapping proxy vs measured runtime
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for sys_n, col in (("analytical", "#2b6cb0"), ("E3", "#d62728")):
        rs = [r for r in rows if r["system"] == sys_n]
        ax.scatter([r["P5_nonoverlap_ms"] for r in rs], [r["median_ms"] for r in rs], s=36, alpha=0.75, color=col, label=sys_n)
    all_v = [r["P5_nonoverlap_ms"] for r in rows] + [r["median_ms"] for r in rows]
    ax.plot([min(all_v), max(all_v)], [min(all_v), max(all_v)], "k--", linewidth=1, label="y = x")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("P5 Non-Overlapping Cost Estimate (ms)")
    ax.set_ylabel("Measured Median Runtime (ms)")
    ax.set_title("Phase 3B: P5 Cost Accounting vs Measured Runtime")
    ax.legend()
    ax.grid(alpha=0.25)
    _save(fig, "14_p5_vs_measured_runtime.png")

    # 5. Slow vs transition microbenchmark RHS latency
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    mu_s = ("10", "50", "100")
    x = np.arange(len(mu_s))
    ax.bar(x - 0.25, [mic[m]["slow"]["e3_rhs_complete"]["median_us"] for m in mu_s], 0.24, label="E3 RHS (slow)", color="#2f855a")
    ax.bar(x, [mic[m]["transition"]["e3_rhs_complete"]["median_us"] for m in mu_s], 0.24, label="E3 RHS (trans)", color="#38a169")
    ax.bar(x + 0.25, [mic[m]["all_rep"]["e3_jac_ad"]["median_us"] for m in mu_s], 0.24, label="E3 AD Jac", color="#805ad5")
    ax.set_xticks(x, [f"μ={m}" for m in mu_s])
    ax.set_ylabel("Median Latency (µs)")
    ax.set_title("Phase 3B Microbenchmarks: Slow vs Transition E3 Latency")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    _save(fig, "01_microbenchmarks_slow_vs_trans.png")

    # 6. Raw timing variability distribution (IQR / median %)
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    iqrs = [r["iqr_over_med_pct"] for r in rows]
    ax.hist(iqrs, bins=25, color="#3182ce", edgecolor="white")
    ax.axvline(10.0, color="red", linestyle="--", label="10% flag threshold")
    ax.set_xlabel("IQR / Median (%)")
    ax.set_ylabel("Configuration Count")
    ax.set_title(f"Phase 3B Timing Variability ({sum(v > 10.0 for v in iqrs)}/{len(iqrs)} > 10%)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    _save(fig, "18_timing_variability_hist.png")

    return saved


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    saved = make_plots(args.run_dir)
    print(f"Generated {len(saved)} Phase 3B plots in {args.run_dir / 'plots'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
