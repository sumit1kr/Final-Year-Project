"""Analyze and plot Experiment 4B Phase 1 (72-config) calibration results."""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUN_DIR = Path(__file__).resolve().parent
DATA = json.loads((RUN_DIR / "exp4b_calibration_results.json").read_text(encoding="utf-8"))
PLOTS_DIR = RUN_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

records = DATA["records"]
refs = DATA["references"]

print("=== CALIBRATION SUMMARY ===")
print("run_id:", DATA["run_id"], "| git:", DATA["git_commit"], "| count:", len(records))
print("statuses:", {s: sum(1 for r in records if r["status"] == s) for s in set(r["status"] for r in records)})
print("blowups:", [r["candidate_id"] for r in records if r["numerical_blowup_flag"]])
print("ref_res_limited:", [r["candidate_id"] for r in records if r["ref_resolution_limited"]])

for skey in ("lv", "fhn"):
    rm = refs[skey]
    print(f"REF [{skey.upper()}]: phys_conv={rm['phys_conv_check']['rel_l2']:.2e} | neural_conv={rm['neural_conv_check']['rel_l2']:.2e} | surr_rel_l2={rm['surrogate_error_vs_phys']['rel_l2']:.6f}")

for skey in ("lv", "fhn"):
    print(f"\n=== {skey.upper()} COMPLETE CALIBRATION TABLE (36 configs) ===")
    hdr = f"{'Candidate ID':<38} {'Grp':<7} {'IntNFE':>6} {'ItpNFE':>6} {'TotNFE':>6} {'Acc/Rej':>8} {'NumRelL2':>10} {'PhysRelL2':>10} {'Flag':<6}"
    print(hdr)
    print("-" * len(hdr))
    for r in [x for x in records if x["system_key"] == skey]:
        grp = "PRIM" if r["group"] == "primary" else "LIN"
        ar = f"{r['accepted_steps']}/{r['rejected_steps']}" if r["accepted_steps"] is not None else "-"
        flag = "BLOWUP" if r["numerical_blowup_flag"] else ("REFLIM" if r["ref_resolution_limited"] else "OK")
        print(f"{r['candidate_id']:<38} {grp:<7} {r['integration_nfe']:>6} {r['interpolation_nfe']:>6} {r['total_measured_nfe']:>6} {ar:>8} {r['num_rel_l2']:>10.3e} {r['phys_rel_l2']:>10.6f} {flag:<6}")

print("\n=== OVERLAPPING ACHIEVABLE NUMERICAL ERROR RANGES (RK4 cubic vs Dopri5 vs Dopri8) ===")
for skey, ov in DATA["overlaps_rk4_cubic"].items():
    print(f"  [{skey.upper()}] overlap_exists={ov['overlap_exists']} | [{ov['overlap_low_rel_l2']:.3e}, {ov['overlap_high_rel_l2']:.3e}]")
    for sv, (lo, hi) in ov["per_solver_ranges"].items():
        print(f"    {sv:<6}: [{lo:.3e}, {hi:.3e}]")

print("\n=== METHOD A MATCHED GROUPS (+-10%, +-25%, +-50%) ===")
for skey in ("lv", "fhn"):
    print(f"  [{skey.upper()}]")
    for tol_key in ("pm_10pct", "pm_25pct", "pm_50pct"):
        groups = DATA["method_a_matches"][skey][tol_key]
        complete = [g for g in groups if g["complete_match"]]
        print(f"    {tol_key}: {len(complete)}/{len(groups)} complete 3-solver matches")
        for g in complete:
            print(f"      target={g['target_rel_l2']:.3e} | max/min={g['max_min_error_ratio']:.3f}x | NFEs={g['total_nfes']} | errs={{rk4:{g['achieved_errors']['rk4']:.3e}, d5:{g['achieved_errors']['dopri5']:.3e}, d8:{g['achieved_errors']['dopri8']:.3e}}}")

print("\n=== RK4 LINEAR vs CUBIC COMPARISON (identical internal steps) ===")
for skey in ("lv", "fhn"):
    print(f"  [{skey.upper()}]")
    lin_map = {r["requested_internal_steps"]: r for r in records if r["system_key"] == skey and r["solver_name"] == "rk4" and r["interp"] == "linear"}
    cub_map = {r["requested_internal_steps"]: r for r in records if r["system_key"] == skey and r["solver_name"] == "rk4" and r["interp"] == "cubic"}
    for n in sorted(lin_map):
        rl, rc = lin_map[n], cub_map[n]
        ratio = rl["num_rel_l2"] / rc["num_rel_l2"] if rc["num_rel_l2"] > 0 else float("nan")
        print(f"    N={n:>4}: lin_NFE={rl['total_measured_nfe']:>4} NumL2={rl['num_rel_l2']:.3e} | cub_NFE={rc['total_measured_nfe']:>4} NumL2={rc['num_rel_l2']:.3e} | lin/cub err={ratio:.2f}x")

# ==============================================================================
# PLOTS
# ==============================================================================
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 180, "font.size": 9.8,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
    "axes.spines.top": False, "axes.spines.right": False,
})
COLORS = {"rk4_cubic": "#1f77b4", "rk4_linear": "#7f7f7f", "dopri5": "#d62728", "dopri8": "#2ca02c"}

# 1. num_error_vs_nfe.png
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5))
for ax, skey in ((axes[0], "lv"), (axes[1], "fhn")):
    for label, filt, ls, mk in (
        ("RK4 cubic", lambda r: r["solver_name"] == "rk4" and r["interp"] == "cubic", "-", "o"),
        ("RK4 linear (diag)", lambda r: r["solver_name"] == "rk4" and r["interp"] == "linear", ":", "x"),
        ("Dopri5", lambda r: r["solver_name"] == "dopri5", "--", "s"),
        ("Dopri8", lambda r: r["solver_name"] == "dopri8", "-.", "^"),
    ):
        pts = sorted([r for r in records if r["system_key"] == skey and filt(r) and not r["numerical_blowup_flag"]], key=lambda r: r["total_measured_nfe"])
        col = COLORS[label.split()[0].lower() + ("_cubic" if "cubic" in label else "_linear" if "linear" in label else "")]
        ax.plot([p["total_measured_nfe"] for p in pts], [p["num_rel_l2"] for p in pts], marker=mk, ls=ls, color=col, lw=1.8, markersize=5.5, label=label)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Total Measured NFE (log)"); ax.set_ylabel("Numerical Rel-L2 (log)")
    ax.set_title(f"{skey.upper()}: Numerical Error vs. Total NFE")
    ax.legend(frameon=True, fontsize=8.0)
plt.tight_layout(); plt.savefig(PLOTS_DIR / "num_error_vs_nfe.png"); plt.close(fig)

# 2. param_vs_num_error.png
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5))
for ax, skey in ((axes[0], "lv"), (axes[1], "fhn")):
    for label, filt, col, mk in (
        ("Dopri5 (rtol)", lambda r: r["solver_name"] == "dopri5", COLORS["dopri5"], "s"),
        ("Dopri8 (rtol)", lambda r: r["solver_name"] == "dopri8", COLORS["dopri8"], "^"),
    ):
        pts = sorted([r for r in records if r["system_key"] == skey and filt(r) and not r["numerical_blowup_flag"]], key=lambda r: r["rtol"])
        ax.plot([p["rtol"] for p in pts], [p["num_rel_l2"] for p in pts], marker=mk, color=col, lw=1.8, label=label)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
    ax.set_xlabel("Relative Tolerance rtol (tighter →)"); ax.set_ylabel("Numerical Rel-L2 (log)")
    ax.set_title(f"{skey.upper()}: Adaptive Tol vs. Error"); ax.legend(frameon=True, fontsize=8.2)
plt.tight_layout(); plt.savefig(PLOTS_DIR / "param_vs_num_error.png"); plt.close(fig)

# 3. phys_vs_num_error.png
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5))
for ax, skey in ((axes[0], "lv"), (axes[1], "fhn")):
    pts = [r for r in records if r["system_key"] == skey and not r["numerical_blowup_flag"] and r["group"] == "primary"]
    for sv, col, mk in (("rk4", COLORS["rk4_cubic"], "o"), ("dopri5", COLORS["dopri5"], "s"), ("dopri8", COLORS["dopri8"], "^")):
        sp = [p for p in pts if p["solver_name"] == sv]
        ax.scatter([p["num_rel_l2"] for p in sp], [p["phys_rel_l2"] for p in sp], color=col, marker=mk, s=45, alpha=0.85, label=sv)
    ax.axhline(refs[skey]["surrogate_error_vs_phys"]["rel_l2"], color="#666666", ls="--", lw=1.2, label="Surrogate discrepancy")
    ax.set_xscale("log"); ax.set_xlabel("Numerical Rel-L2 (log)"); ax.set_ylabel("Physical Rel-L2")
    ax.set_title(f"{skey.upper()}: Physical vs. Numerical Error"); ax.legend(frameon=True, fontsize=8.0)
plt.tight_layout(); plt.savefig(PLOTS_DIR / "phys_vs_num_error.png"); plt.close(fig)

print(f"\nGenerated {len(list(PLOTS_DIR.glob('*.png')))} calibration plots in {PLOTS_DIR}")
