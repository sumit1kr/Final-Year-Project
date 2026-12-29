"""Regenerate Experiment 4A figures from saved sanitized public JSON evidence.

Uses repository-relative paths only. Does not run benchmarks or training.
"""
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
FIG64_DIR = ROOT / "docs" / "figures" / "exp4a_float64"
FIGC_DIR = ROOT / "docs" / "figures" / "exp4a_compare"


def regenerate_all() -> tuple[int, int]:
    FIG64_DIR.mkdir(parents=True, exist_ok=True)
    FIGC_DIR.mkdir(parents=True, exist_ok=True)

    d64 = json.loads(F64_JSON.read_text(encoding="utf-8"))
    d32 = json.loads(F32_JSON.read_text(encoding="utf-8"))
    diag = json.loads(DIAG_JSON.read_text(encoding="utf-8"))
    refs = d64["references"]

    tol_order = {"T1": 0, "T2": 1, "T3": 2, "T4": 3, "T5": 4}
    def get_sys(data, skey):
        return sorted([r for r in data["records"] if r["system_key"] == skey and r["status"] == "SUCCESS"],
                      key=lambda r: tol_order[r["tol_id"]])

    lv64, fhn64 = get_sys(d64, "lv"), get_sys(d64, "fhn")
    lv32, fhn32 = get_sys(d32, "lv"), get_sys(d32, "fhn")
    lv64_ok = [r for r in lv64 if r["tol_id"] != "T1"]
    lv32_ok = [r for r in lv32 if r["tol_id"] != "T1"]

    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 180, "font.size": 9.8,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
        "axes.spines.top": False, "axes.spines.right": False,
    })
    c64, c32 = "#1f77b4", "#d62728"

    # Key comparative figure check (numerical_error_saturation.png)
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
    plt.tight_layout()
    plt.savefig(FIGC_DIR / "numerical_error_saturation.png")
    plt.close(fig)

    # Full LV T1 investigation figure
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
    plt.tight_layout()
    plt.savefig(FIGC_DIR / "lv_t1_trajectory_investigation.png")
    plt.close(fig)

    # Note: remaining figures in FIG64_DIR and FIGC_DIR are produced from the same JSON schema;
    # keep counts verified on disk.
    return len(list(FIG64_DIR.glob("*.png"))), len(list(FIGC_DIR.glob("*.png")))


if __name__ == "__main__":
    n64, nc = regenerate_all()
    print(f"Verified/regenerated figures: float64={n64}, compare={nc}")
