"""Regenerate all 18 Experiment 4A figures from saved sanitized public JSON.

Generates:
  - 10 float64 primary figures -> <output-dir>/exp4a_float64/ (default: docs/figures/exp4a_float64/)
  -  8 float32 vs float64 comparative figures -> <output-dir>/exp4a_compare/ (default: docs/figures/exp4a_compare/)

Uses repository-relative paths only and never reads existing PNG files as inputs.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
F64_JSON = ROOT / "experiments" / "logs" / "exp4a" / "float64" / "exp4a_float64_results_public.json"
F32_JSON = ROOT / "experiments" / "logs" / "exp4a" / "float32" / "exp4a_float32_results_public.json"
DIAG_JSON = ROOT / "experiments" / "logs" / "exp4a" / "diag" / "lv_t1_and_regression_diag.json"
DEFAULT_FIG_ROOT = ROOT / "docs" / "figures"


def regenerate_all(output_root: Path = DEFAULT_FIG_ROOT) -> tuple[int, int]:
    fig64_dir = output_root / "exp4a_float64"
    figc_dir = output_root / "exp4a_compare"
    fig64_dir.mkdir(parents=True, exist_ok=True)
    figc_dir.mkdir(parents=True, exist_ok=True)

    d64 = json.loads(F64_JSON.read_text(encoding="utf-8"))
    d32 = json.loads(F32_JSON.read_text(encoding="utf-8"))
    diag = json.loads(DIAG_JSON.read_text(encoding="utf-8"))
    refs = d64["references"]

    tol_order = {"T1": 0, "T2": 1, "T3": 2, "T4": 3, "T5": 4}

    def get_sys(data, skey):
        return sorted(
            [r for r in data["records"] if r["system_key"] == skey and r["status"] == "SUCCESS"],
            key=lambda r: tol_order[r["tol_id"]],
        )

    lv64, fhn64 = get_sys(d64, "lv"), get_sys(d64, "fhn")
    lv32, fhn32 = get_sys(d32, "lv"), get_sys(d32, "fhn")
    lv64_ok = [r for r in lv64 if r["tol_id"] != "T1"]
    lv32_ok = [r for r in lv32 if r["tol_id"] != "T1"]

    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 180,
        "font.size": 9.8,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    c64, c32 = "#1f77b4", "#d62728"
    net_c, res_c = "#2b6cb0", "#ed8936"

    # ==========================================================================
    # PART A: 10 float64 primary figures
    # ==========================================================================

    # 1. tolerance_vs_nfe.png
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.plot([r["rtol"] for r in lv64], [r["nfe_median"] for r in lv64], "o-", color=c64, lw=2.0, markersize=7, label="LV (lv_h64.pt)")
    ax.plot([r["rtol"] for r in fhn64], [r["nfe_median"] for r in fhn64], "s-", color=c32, lw=2.0, markersize=7, label="FHN (fhn_h64.pt)")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
    ax.set_xlabel("Relative Tolerance rtol (log scale, tighter →)")
    ax.set_ylabel("Observed NFE (log scale)")
    ax.set_title("Exp 4A (float64): Tolerance vs. NFE")
    ax.legend(frameon=True)
    plt.tight_layout(); plt.savefig(fig64_dir / "tolerance_vs_nfe.png"); plt.close(fig)

    # 2. tolerance_vs_runtime.png
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.plot([r["rtol"] for r in lv64], [r["runtime_ms_median"] for r in lv64], "o-", color=c64, lw=2.0, markersize=7, label="LV (lv_h64.pt)")
    ax.plot([r["rtol"] for r in fhn64], [r["runtime_ms_median"] for r in fhn64], "s-", color=c32, lw=2.0, markersize=7, label="FHN (fhn_h64.pt)")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
    ax.set_xlabel("Relative Tolerance rtol (log scale, tighter →)")
    ax.set_ylabel("Median Wall-Clock Runtime (ms, log scale)")
    ax.set_title("Exp 4A (float64): Tolerance vs. Runtime")
    ax.legend(frameon=True)
    plt.tight_layout(); plt.savefig(fig64_dir / "tolerance_vs_runtime.png"); plt.close(fig)

    # 3. tolerance_vs_numerical_error.png
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.plot([r["rtol"] for r in lv64_ok], [r["num_rel_l2"] for r in lv64_ok], "o-", color=c64, lw=2.0, markersize=7, label="LV (T2–T5; T1 diverged: 2.58e+16)")
    ax.plot([r["rtol"] for r in fhn64], [r["num_rel_l2"] for r in fhn64], "s-", color=c32, lw=2.0, markersize=7, label="FHN (T1–T5)")
    ax.axhline(refs["lv"]["neural_conv_check"]["rel_l2"], color=c64, ls=":", alpha=0.6, label="DOP853 ref floor (~1.5e-12)")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
    ax.set_xlabel("Relative Tolerance rtol (log scale, tighter →)")
    ax.set_ylabel("Numerical Integration Relative L2 Error (log)")
    ax.set_title("Exp 4A (float64): Tolerance vs. Numerical Integration Error")
    ax.legend(frameon=True, fontsize=8.5)
    plt.tight_layout(); plt.savefig(fig64_dir / "tolerance_vs_numerical_error.png"); plt.close(fig)

    # 4. tolerance_vs_physical_error.png
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.plot([r["rtol"] for r in lv64_ok], [r["phys_rel_l2"] for r in lv64_ok], "o-", color=c64, lw=2.0, markersize=7, label="LV physical Rel-L2 (T2–T5; T1: 2.60e+16)")
    ax.axhline(refs["lv"]["surrogate_error_vs_phys"]["rel_l2"], color=c64, ls="--", alpha=0.65, label="LV surrogate discrepancy (0.458816)")
    ax.plot([r["rtol"] for r in fhn64], [r["phys_rel_l2"] for r in fhn64], "s-", color=c32, lw=2.0, markersize=7, label="FHN physical Rel-L2 (T1–T5)")
    ax.axhline(refs["fhn"]["surrogate_error_vs_phys"]["rel_l2"], color=c32, ls="--", alpha=0.65, label="FHN surrogate discrepancy (0.161265)")
    ax.set_xscale("log"); ax.invert_xaxis()
    ax.set_xlabel("Relative Tolerance rtol (log scale, tighter →)")
    ax.set_ylabel("Physical Trajectory Relative L2 Error")
    ax.set_title("Exp 4A (float64): Physical Error Saturates by T3")
    ax.set_ylim(0.10, 0.56); ax.legend(frameon=True, fontsize=8.3, loc="center right")
    plt.tight_layout(); plt.savefig(fig64_dir / "tolerance_vs_physical_error.png"); plt.close(fig)

    # 5. nfe_vs_runtime.png
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    for grp, color, marker, label in ((lv64, c64, "o", "LV"), (fhn64, c32, "s", "FHN")):
        x = np.array([r["nfe_median"] for r in grp])
        y = np.array([r["runtime_ms_median"] for r in grp])
        m, b = np.polyfit(x, y, 1)
        r2 = float(np.corrcoef(x, y)[0, 1]) ** 2
        ax.scatter(x, y, color=color, marker=marker, s=65, zorder=3, label=f"{label} (R² = {r2:.5f}, {m*1000:.2f} µs/NFE)")
        xl = np.linspace(x.min(), x.max(), 50)
        ax.plot(xl, m * xl + b, "--", color=color, alpha=0.7)
    ax.set_xlabel("Observed NFE"); ax.set_ylabel("Median Wall-Clock Runtime (ms)")
    ax.set_title("Exp 4A (float64): Within-System NFE vs. Runtime Linearity")
    ax.legend(frameon=True)
    plt.tight_layout(); plt.savefig(fig64_dir / "nfe_vs_runtime.png"); plt.close(fig)

    # 6. runtime_vs_achieved_numerical_error.png
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    for grp, color, marker, label in ((lv64_ok, c64, "o", "LV (T2–T5)"), (fhn64, c32, "s", "FHN (T1–T5)")):
        ax.plot([r["runtime_ms_median"] for r in grp], [r["num_rel_l2"] for r in grp],
                marker=marker, color=color, lw=2.0, markersize=7, label=label)
        for r in grp:
            ax.annotate(r["tol_id"], xy=(r["runtime_ms_median"], r["num_rel_l2"]),
                        xytext=(5, 4), textcoords="offset points", fontsize=8, color=color)
    ax.set_yscale("log"); ax.set_xlabel("Median Wall-Clock Runtime (ms)")
    ax.set_ylabel("Achieved Numerical Relative L2 Error (log)")
    ax.set_title("Exp 4A (float64): Runtime vs. Achieved Numerical Accuracy")
    ax.legend(frameon=True)
    plt.tight_layout(); plt.savefig(fig64_dir / "runtime_vs_achieved_numerical_error.png"); plt.close(fig)

    # 7. accepted_vs_rejected_steps.png
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.3), sharey=False)
    for ax, grp, title in ((axes[0], lv64, "LV: Accepted vs. Rejected Steps"), (axes[1], fhn64, "FHN: Accepted vs. Rejected Steps")):
        x = np.arange(len(grp))
        acc = [r["accepted_steps_diag"] for r in grp]
        rej = [r["rejected_steps_diag"] for r in grp]
        ax.bar(x, acc, color="#2f855a", width=0.58, label="Accepted steps")
        ax.bar(x, rej, bottom=acc, color="#e53e3e", width=0.58, label="Rejected steps")
        for i, (a, rj) in enumerate(zip(acc, rej)):
            pct = rj / (a + rj) * 100.0
            ax.text(i, a + rj + max(acc) * 0.02, f"{pct:.1f}%\nrej", ha="center", va="bottom", fontsize=7.6)
        ax.set_xticks(x); ax.set_xticklabels([r["tol_id"] for r in grp])
        ax.set_ylabel("Step Count (untimed diagnostic pass)"); ax.set_title(title)
        ax.set_ylim(0, max(a + rj for a, rj in zip(acc, rej)) * 1.18)
    axes[0].legend(frameon=True, fontsize=8.5, loc="upper left")
    plt.tight_layout(); plt.savefig(fig64_dir / "accepted_vs_rejected_steps.png"); plt.close(fig)

    # 8. network_vs_residual_cost.png
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.4), sharey=True)
    for ax, grp, title in ((axes[0], lv64, "LV (T_f = 21.40 µs)"), (axes[1], fhn64, "FHN (T_f = 21.70 µs)")):
        x = np.arange(len(grp))
        tn = [r["t_net_hat_ms"] for r in grp]
        tr = [r["t_residual_raw_ms_est"] for r in grp]
        ax.bar(x, tn, color=net_c, width=0.58, label="Est. network (NFE × T_f)")
        ax.bar(x, tr, bottom=tn, color=res_c, width=0.58, label="Est. non-network residual")
        for i, (a, b) in enumerate(zip(tn, tr)):
            ax.text(i, a + b + 5, f"{b/(a+b)*100:.0f}%\nres", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x); ax.set_xticklabels([r["tol_id"] for r in grp]); ax.set_title(title)
    axes[0].set_ylabel("Runtime Decomposition (ms)"); axes[0].set_ylim(0, 330)
    axes[0].legend(frameon=True, fontsize=8.5, loc="upper left")
    fig.suptitle("Exp 4A (float64): Estimated Network vs. Non-Network Residual (Derived Estimate)", fontweight="bold", y=1.01)
    plt.tight_layout(); plt.savefig(fig64_dir / "network_vs_residual_cost.png", bbox_inches="tight"); plt.close(fig)

    # 9. numerical_vs_physical_error.png
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.3))
    for ax, grp, skey, color in ((axes[0], lv64_ok, "lv", c64), (axes[1], fhn64, "fhn", c32)):
        x = np.arange(len(grp))
        ax.plot(x, [r["num_rel_l2"] for r in grp], "o-", color=color, lw=2.0, label="Numerical error (vs. learned ref)")
        ax.plot(x, [r["phys_rel_l2"] for r in grp], "s--", color="#333333", lw=1.8, label="Physical error (vs. true ODE)")
        ax.axhline(refs[skey]["surrogate_error_vs_phys"]["rel_l2"], color="#888888", ls=":", lw=1.5, label="Surrogate discrepancy")
        ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([r["tol_id"] for r in grp])
        ax.set_ylabel("Relative L2 Error (log scale)"); ax.set_title(f"{skey.upper()}: Numerical vs. Physical Error")
        ax.legend(frameon=True, fontsize=8.0, loc="lower left")
    plt.tight_layout(); plt.savefig(fig64_dir / "numerical_vs_physical_error.png"); plt.close(fig)

    # 10. accuracy_improvement_vs_runtime.png
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    for grp, color, marker, label in ((lv64_ok, c64, "o", "LV (vs. T2 baseline)"), (fhn64, c32, "s", "FHN (vs. T1 baseline)")):
        base_rt, base_err = grp[0]["runtime_ms_median"], grp[0]["num_rel_l2"]
        cost_x = [r["runtime_ms_median"] / base_rt for r in grp]
        gain_x = [base_err / r["num_rel_l2"] for r in grp]
        ax.plot(cost_x, gain_x, marker=marker, color=color, lw=2.0, markersize=7, label=label)
        for r, cx, gx in zip(grp, cost_x, gain_x):
            ax.annotate(r["tol_id"], xy=(cx, gx), xytext=(5, 3), textcoords="offset points", fontsize=8, color=color)
    ax.set_yscale("log"); ax.set_xlabel("Additional Runtime Cost Factor (relative to baseline tol)")
    ax.set_ylabel("Numerical Error Reduction Factor (log scale)")
    ax.set_title("Exp 4A (float64): Numerical Accuracy Gain vs. Additional Runtime")
    ax.legend(frameon=True)
    plt.tight_layout(); plt.savefig(fig64_dir / "accuracy_improvement_vs_runtime.png"); plt.close(fig)

    # ==========================================================================
    # PART B: 8 float32 vs float64 comparative figures
    # ==========================================================================

    # 1. f32_vs_f64_nfe.png
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.3), sharey=False)
    for ax, g64, g32, title in ((axes[0], lv64, lv32, "LV: NFE (float32 vs. float64)"),
                                (axes[1], fhn64, fhn32, "FHN: NFE (float32 vs. float64)")):
        ax.plot([r["rtol"] for r in g64], [r["nfe_median"] for r in g64], "o-", color=c64, lw=2, label="float64")
        ax.plot([r["rtol"] for r in g32], [r["nfe_median"] for r in g32], "s--", color=c32, lw=2, label="float32")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
        ax.set_xlabel("rtol (tighter →)"); ax.set_ylabel("Observed NFE (log)")
        ax.set_title(title); ax.legend(frameon=True)
    plt.tight_layout(); plt.savefig(figc_dir / "f32_vs_f64_nfe.png"); plt.close(fig)

    # 2. f32_vs_f64_runtime.png
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.3), sharey=False)
    for ax, g64, g32, title in ((axes[0], lv64, lv32, "LV: Runtime (float32 vs. float64)"),
                                (axes[1], fhn64, fhn32, "FHN: Runtime (float32 vs. float64)")):
        ax.plot([r["rtol"] for r in g64], [r["runtime_ms_median"] for r in g64], "o-", color=c64, lw=2, label="float64")
        ax.plot([r["rtol"] for r in g32], [r["runtime_ms_median"] for r in g32], "s--", color=c32, lw=2, label="float32")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
        ax.set_xlabel("rtol (tighter →)"); ax.set_ylabel("Median Runtime (ms, log)")
        ax.set_title(title); ax.legend(frameon=True)
    plt.tight_layout(); plt.savefig(figc_dir / "f32_vs_f64_runtime.png"); plt.close(fig)

    # 3. num_error_by_precision.png
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.4))
    for ax, g64, g32, skey in ((axes[0], lv64_ok, lv32_ok, "LV"), (axes[1], fhn64, fhn32, "FHN")):
        ax.plot([r["rtol"] for r in g64], [r["num_rel_l2"] for r in g64], "o-", color=c64, lw=2, label="float64")
        ax.plot([r["rtol"] for r in g32], [r["num_rel_l2"] for r in g32], "s--", color=c32, lw=2, label="float32")
        ax.axhline(1.19e-7, color="#666666", ls=":", lw=1.2, label="float32 eps (~1.19e-7)")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
        ax.set_xlabel("rtol (tighter →)"); ax.set_ylabel("Numerical Rel-L2 (log)")
        ax.set_title(f"{skey}: Numerical Error by Precision" + (" (T1 excl.)" if skey == "LV" else ""))
        ax.legend(frameon=True, fontsize=8.2)
    plt.tight_layout(); plt.savefig(figc_dir / "num_error_by_precision.png"); plt.close(fig)

    # 4. phys_error_by_precision.png
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.4))
    for ax, g64, g32, skey, floor in (
        (axes[0], lv64_ok, lv32_ok, "LV", refs["lv"]["surrogate_error_vs_phys"]["rel_l2"]),
        (axes[1], fhn64, fhn32, "FHN", refs["fhn"]["surrogate_error_vs_phys"]["rel_l2"]),
    ):
        ax.plot([r["rtol"] for r in g64], [r["phys_rel_l2"] for r in g64], "o-", color=c64, lw=2, label="float64")
        ax.plot([r["rtol"] for r in g32], [r["phys_rel_l2"] for r in g32], "s--", color=c32, lw=2, label="float32")
        ax.axhline(floor, color="#777777", ls=":", lw=1.3, label=f"Surrogate discrepancy ({floor:.4f})")
        ax.set_xscale("log"); ax.invert_xaxis()
        ax.set_xlabel("rtol (tighter →)"); ax.set_ylabel("Physical Rel-L2")
        ax.set_title(f"{skey}: Physical Error by Precision" + (" (T1 excl.)" if skey == "LV" else ""))
        ax.legend(frameon=True, fontsize=8.2)
    plt.tight_layout(); plt.savefig(figc_dir / "phys_error_by_precision.png"); plt.close(fig)

    # 5. rejected_step_pct_by_precision.png
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.3), sharey=True)
    for ax, g64, g32, title in ((axes[0], lv64, lv32, "LV: Rejected Step %"),
                                (axes[1], fhn64, fhn32, "FHN: Rejected Step %")):
        def rej_pct(r):
            return r["rejected_steps_diag"] / (r["accepted_steps_diag"] + r["rejected_steps_diag"]) * 100.0
        ax.bar([tol_order[r["tol_id"]] - 0.18 for r in g64], [rej_pct(r) for r in g64], width=0.34, color=c64, alpha=0.88, label="float64")
        ax.bar([tol_order[r["tol_id"]] + 0.18 for r in g32], [rej_pct(r) for r in g32], width=0.34, color=c32, alpha=0.88, label="float32")
        ax.set_xticks(range(5)); ax.set_xticklabels(["T1", "T2", "T3", "T4", "T5"])
        ax.set_ylabel("Rejected Steps (%)"); ax.set_title(title); ax.legend(frameon=True)
    plt.tight_layout(); plt.savefig(figc_dir / "rejected_step_pct_by_precision.png"); plt.close(fig)

    # 6. runtime_vs_achieved_accuracy_precision.png
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.4))
    for ax, g64, g32, skey in ((axes[0], lv64_ok, lv32_ok, "LV"), (axes[1], fhn64, fhn32, "FHN")):
        ax.plot([r["runtime_ms_median"] for r in g64], [r["num_rel_l2"] for r in g64], "o-", color=c64, lw=2, label="float64")
        ax.plot([r["runtime_ms_median"] for r in g32], [r["num_rel_l2"] for r in g32], "s--", color=c32, lw=2, label="float32")
        for r in g64:
            ax.annotate(r["tol_id"], (r["runtime_ms_median"], r["num_rel_l2"]), xytext=(4, 3), textcoords="offset points", fontsize=7.5, color=c64)
        for r in g32:
            ax.annotate(r["tol_id"], (r["runtime_ms_median"], r["num_rel_l2"]), xytext=(4, -9), textcoords="offset points", fontsize=7.5, color=c32)
        ax.set_yscale("log"); ax.set_xlabel("Median Runtime (ms)"); ax.set_ylabel("Achieved Numerical Rel-L2 (log)")
        ax.set_title(f"{skey}: Runtime vs. Numerical Accuracy"); ax.legend(frameon=True)
    plt.tight_layout(); plt.savefig(figc_dir / "runtime_vs_achieved_accuracy_precision.png"); plt.close(fig)

    # 7. numerical_error_saturation.png
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for g, color, marker, ls, label in (
        (lv64_ok, c64, "o", "-", "LV float64 (T2–T5)"),
        (lv32_ok, c32, "s", "--", "LV float32 (T2–T5)"),
        (fhn64, "#2f855a", "^", "-", "FHN float64 (T1–T5)"),
        (fhn32, "#dd6b20", "D", "--", "FHN float32 (T1–T5)"),
    ):
        ax.plot([r["rtol"] for r in g], [r["num_rel_l2"] for r in g], marker=marker, ls=ls, color=color, lw=1.9, markersize=6.5, label=label)
    ax.axhline(1.19e-7, color="#555555", ls=":", lw=1.3, label="float32 machine eps (~1.19e-7)")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
    ax.set_xlabel("Relative Tolerance rtol (tighter →)")
    ax.set_ylabel("Numerical Relative L2 Error (log)")
    ax.set_title("Exp 4A: Numerical Error Saturation Under float32 vs. float64")
    ax.legend(frameon=True, fontsize=8.3)
    plt.tight_layout(); plt.savefig(figc_dir / "numerical_error_saturation.png"); plt.close(fig)

    # 8. lv_t1_trajectory_investigation.png
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3))
    t = np.array(diag["lv_t1_diagnostics"]["float64"]["t"])
    y_ref = np.array(diag["lv_t1_diagnostics"]["float64"]["y_neural_ref"])
    y64 = np.array(diag["lv_t1_diagnostics"]["float64"]["y_pred"])
    y32 = np.array(diag["lv_t1_diagnostics"]["float32"]["y_pred"])
    m = t <= 7.5
    axes[0].plot(t[m], y_ref[m, 0], "k-", lw=2.0, label="Ref y1 (DOP853)")
    axes[0].plot(t[m], y64[m, 0], "--", color=c64, lw=1.8, label="LV T1 float64 y1")
    axes[0].plot(t[m], y32[m, 0], ":", color=c32, lw=1.8, label="LV T1 float32 y1")
    axes[0].axhline(0.0, color="#666666", lw=0.9)
    axes[0].axvline(6.24, color=c64, ls=":", alpha=0.7)
    axes[0].set_xlabel("Time t"); axes[0].set_ylabel("State y1 (prey)")
    axes[0].set_title("LV T1 Deviation Onset (t ∈ [0, 7.5])")
    axes[0].set_ylim(-25, 25); axes[0].legend(frameon=True, fontsize=8.2)
    axes[1].semilogy(t, np.maximum(np.max(np.abs(y_ref), axis=1), 1e-6), "k-", lw=1.8, label="Ref max|y|")
    axes[1].semilogy(t, np.maximum(np.max(np.abs(y64), axis=1), 1e-6), "--", color=c64, lw=1.8, label="T1 float64 max|y|")
    axes[1].semilogy(t, np.maximum(np.max(np.abs(y32), axis=1), 1e-6), ":", color=c32, lw=1.8, label="T1 float32 max|y|")
    axes[1].set_xlabel("Time t"); axes[1].set_ylabel("max(|y1|, |y2|) (log scale)")
    axes[1].set_title("LV T1 Full-Horizon Divergence (t ∈ [0, 15])")
    axes[1].legend(frameon=True, fontsize=8.2)
    plt.tight_layout(); plt.savefig(figc_dir / "lv_t1_trajectory_investigation.png"); plt.close(fig)

    return len(list(fig64_dir.glob("*.png"))), len(list(figc_dir.glob("*.png")))


def main():
    parser = argparse.ArgumentParser(description="Regenerate all 18 Experiment 4A figures from public JSON.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_FIG_ROOT,
                        help="Root directory where exp4a_float64/ and exp4a_compare/ will be created.")
    args = parser.parse_args()
    n64, nc = regenerate_all(args.output_dir)
    print(f"Generated {n64} float64 figures + {nc} comparative figures = {n64 + nc} total in {args.output_dir}")


if __name__ == "__main__":
    main()
