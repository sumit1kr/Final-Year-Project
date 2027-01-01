"""Generate reproducible Phase 3A computational stiffness pilot plots."""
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
    s = json.loads((run_dir / "phase3a_pilot_summary.json").read_text(encoding="utf-8"))
    rows = s["rows"]
    mic = s["microbenchmarks"]
    saved: list[str] = []

    def _save(fig: plt.Figure, name: str) -> None:
        fig.tight_layout()
        fig.savefig(pdir / name, dpi=150)
        plt.close(fig)
        saved.append(name)

    # 1. Analytical vs neural RHS latency
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    mus = ("10", "100")
    x = np.arange(len(mus))
    ax.bar(x - 0.18, [mic[m]["ana_rhs"]["median_us"] for m in mus], 0.35, label="Analytical RHS", color="#2d3748")
    ax.bar(x + 0.18, [mic[m]["e3_rhs_complete"]["median_us"] for m in mus], 0.35, label="E3 Complete RHS", color="#2f855a")
    ax.set_xticks(x, [f"μ={m}" for m in mus])
    ax.set_ylabel("Median Latency (µs)")
    ax.set_title("Isolated RHS Callback Latency: Analytical vs E3 Neural")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    _save(fig, "01_rhs_latency_ana_vs_e3.png")

    # 2. NFE vs Runtime (log-log)
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for sys_n, mk, col in (("analytical", "o", "#2b6cb0"), ("E3", "s", "#d62728")):
        rs = [r for r in rows if r["system"] == sys_n and r["status"] == "CONVERGED"]
        ax.scatter([r["reported_nfev"] for r in rs], [r["median_ms"] for r in rs], marker=mk, s=75, color=col, label=sys_n)
        for r in rs:
            ax.annotate(f"{r['solver_label'].replace('_jac','')}({r['mu']})", (r["reported_nfev"], r["median_ms"]), textcoords="offset points", xytext=(4, 3), fontsize=6.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Reported NFE")
    ax.set_ylabel("Median Runtime (ms)")
    ax.set_title("Phase 3A: Reported NFE vs Wall-Clock Runtime")
    ax.legend()
    ax.grid(alpha=0.25)
    _save(fig, "02_nfe_vs_runtime.png")

    # 3. Runtime by solver & system (mu=10, 100)
    solvers = ("RK45", "DOP853", "Radau_jac", "Radau_FD", "BDF_jac", "BDF_FD")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    xs = np.arange(len(solvers))
    for ax, mu in zip(axes, (10, 100)):
        for j, (sys_n, col) in enumerate((("analytical", "#2b6cb0"), ("E3", "#e53e3e"))):
            vals = []
            for sv in solvers:
                match = [r for r in rows if r["mu"] == mu and r["system"] == sys_n and r["solver_label"] == sv and r["status"] == "CONVERGED"]
                vals.append(match[0]["median_ms"] if match else np.nan)
            ax.bar(xs + (j - 0.5) * 0.34, vals, 0.32, label=sys_n, color=col)
        ax.set_yscale("log")
        ax.set_xticks(xs, [sv.replace("_jac", "\n(jac)").replace("_FD", "\n(FD)") for sv in solvers], fontsize=7.5)
        ax.set_ylabel("Median Runtime (ms)")
        ax.set_title(f"μ = {mu}: Solver Wall-Clock Runtime")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)
    _save(fig, "03_runtime_by_solver.png")

    # 4. Hidden FD evaluations
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    fd_rs = [r for r in rows if r["jac_mode"] == "finite_diff" and r["status"] == "CONVERGED"]
    ax.bar([f"{r['system'][:3]}\nμ{r['mu']}\n{r['method']}" for r in fd_rs], [r["hidden_fd_evals"] for r in fd_rs], color="#dd6b20")
    ax.set_ylabel("Hidden FD State-Vector Evaluations")
    ax.set_title("Hidden Finite-Difference Evaluations (Not Counted in nfev)")
    ax.grid(axis="y", alpha=0.25)
    _save(fig, "06_hidden_fd_evals.png")

    # 5. Jacobian vs RHS latency
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(["Ana\nRHS", "Ana\nJac", "E3\nRHS", "E3\nPureNN", "E3\nAD Jac"], [
        mic["100"]["ana_rhs"]["median_us"], mic["100"]["ana_jac"]["median_us"],
        mic["100"]["e3_rhs_complete"]["median_us"], mic["100"]["e3_pure_nn_tensor"]["median_us"],
        mic["100"]["e3_jac_ad"]["median_us"],
    ], color=["#2d3748", "#4a5568", "#2f855a", "#38a169", "#805ad5"])
    ax.set_yscale("log")
    ax.set_ylabel("Median Latency (µs, log scale)")
    ax.set_title("Microbenchmark Breakdown at μ = 100")
    ax.grid(axis="y", alpha=0.25)
    _save(fig, "07_jacobian_vs_rhs_latency.png")

    # 6. Non-overlapping P5 estimate vs actual median runtime
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ok = [r for r in rows if r["status"] == "CONVERGED"]
    pm = [r["P5_nonoverlap_ms"] for r in ok]
    am = [r["median_ms"] for r in ok]
    mn, mx = min(pm + am), max(pm + am)
    ax.scatter(pm, am, s=65, color="#3182ce", alpha=0.85)
    ax.plot([mn, mx], [mn, mx], "k--", linewidth=1, label="y = x")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("P5 Non-Overlapping Cost Estimate (ms)")
    ax.set_ylabel("Measured Median Runtime (ms)")
    ax.set_title("Cost Accounting Proxy P5 vs Measured Runtime")
    ax.legend()
    ax.grid(alpha=0.25)
    _save(fig, "08_cost_accounting_p5.png")

    return saved


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    saved = make_plots(args.run_dir)
    print(f"Generated {len(saved)} Phase 3A plots in {args.run_dir / 'plots'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
