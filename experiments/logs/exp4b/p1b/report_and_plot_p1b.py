"""Print full Method A/B tables and generate all 7 Phase 1B plots."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUN_DIR = Path(__file__).resolve().parent
ORIG_DIR = RUN_DIR.parents[1] / "exp4b_calib" / "20261229T051359Z_exp4b_calib"
PLOTS_DIR = RUN_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

orig = json.loads((ORIG_DIR / "exp4b_calibration_results.json").read_text(encoding="utf-8"))
p1b = json.loads((RUN_DIR / "exp4b_p1b_results.json").read_text(encoding="utf-8"))

orig_primary = [r for r in orig["records"] if r["group"] == "primary"]
orig_lin = [r for r in orig["records"] if r["group"] == "diagnostic_rk4_linear"]
all_primary = orig_primary + p1b["new_records"]
rec_by_id = {r["candidate_id"]: r for r in all_primary}

print(f"Original count: {p1b['original_record_count']} (52 primary + 20 RK4 linear)")
print(f"New unique executed: {p1b['new_unique_executed']}")
print(f"Total primary pool: {p1b['total_primary_pool']} | Total preserved: {p1b['total_all_preserved']}")

for skey in ("lv", "fhn"):
    print(f"\n=== METHOD A FINAL TABLE: {skey.upper()} (PRIMARY +-10%) ===")
    for tidx, g in enumerate(p1b["method_a_matches"][skey]["pm_10pct"]):
        t = g["target_rel_l2"]
        mm = f"{g['max_min_error_ratio']:.4f}x" if g["max_min_error_ratio"] is not None else "N/A"
        print(f"  Target {tidx}: {t:.6e} | complete_10%={g['complete_match']} | max/min={mm}")
        for sv in ("rk4", "dopri5", "dopri8"):
            cid = g["selected"][sv]
            att = p1b["attempt_counts_per_pair"][f"{skey}_{sv}_target{tidx}"]
            if cid is not None:
                r = rec_by_id[cid]
                dev = g["relative_deviations"].get(sv, (r["num_rel_l2"] - t) / t) * 100.0
                ar = f"{r['accepted_steps']}/{r['rejected_steps']}" if r["accepted_steps"] is not None else "-"
                print(
                    f"    {sv:<6}: {cid:<42} | err={r['num_rel_l2']:.4e} ({dev:+.2f}%) | "
                    f"phys={r['phys_rel_l2']:.6f} | NFE={r['integration_nfe']}+{r['interpolation_nfe']}={r['total_measured_nfe']} | "
                    f"acc/rej={ar} | att={att}"
                )
            else:
                g25 = p1b["method_a_matches"][skey]["pm_25pct"][tidx]
                c25 = g25["selected"][sv]
                print(f"    {sv:<6}: UNMATCHED at +-10% (att={att}); +-25% match={c25} (err={g25['achieved_errors'][sv]:.4e})")

print("\n=== METHOD B ELIGIBLE CANDIDATE COUNTS (num_rel_l2 <= budget) ===")
for skey in ("lv", "fhn"):
    print(f"  [{skey.upper()}]")
    for tidx, b in enumerate(p1b["method_b_eligible"][skey]):
        cnts = {sv: len(v) for sv, v in b["eligible_by_solver"].items()}
        print(f"    Budget {tidx} ({b['error_budget']:.4e}): eligible counts={cnts}")

# ==============================================================================
# 7 PLOTS
# ==============================================================================
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 180, "font.size": 9.5,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9.8,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
    "axes.spines.top": False, "axes.spines.right": False,
})
COLS = {"rk4": "#1f77b4", "dopri5": "#d62728", "dopri8": "#2ca02c", "lin": "#7f7f7f"}

# 1. initial_vs_refined_coverage.png
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4))
for ax, skey in ((axes[0], "lv"), (axes[1], "fhn")):
    for sv in ("rk4", "dopri5", "dopri8"):
        o = [r for r in orig_primary if r["system_key"] == skey and r["solver_name"] == sv and not r["numerical_blowup_flag"]]
        n = [r for r in p1b["new_records"] if r["system_key"] == skey and r["solver_name"] == sv and not r["numerical_blowup_flag"]]
        ax.scatter([r["total_measured_nfe"] for r in o], [r["num_rel_l2"] for r in o], color=COLS[sv], marker="o", s=38, alpha=0.55, label=f"{sv} init")
        if n:
            ax.scatter([r["total_measured_nfe"] for r in n], [r["num_rel_l2"] for r in n], color=COLS[sv], marker="x", s=50, lw=1.6, label=f"{sv} refined")
    for t in p1b["locked_targets_unrounded"][skey]:
        ax.axhline(t, color="#999999", ls=":", lw=0.9)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Total NFE (log)"); ax.set_ylabel("Numerical Rel-L2 (log)")
    ax.set_title(f"{skey.upper()}: Initial vs. Refined Coverage"); ax.legend(frameon=True, fontsize=7.2, ncol=2)
plt.tight_layout(); plt.savefig(PLOTS_DIR / "initial_vs_refined_coverage.png"); plt.close(fig)

# 2. num_error_vs_nfe_refined.png
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4))
for ax, skey in ((axes[0], "lv"), (axes[1], "fhn")):
    for sv, mk, ls in (("rk4", "o", "-"), ("dopri5", "s", "--"), ("dopri8", "^", "-.")):
        pts = sorted([r for r in all_primary if r["system_key"] == skey and r["solver_name"] == sv and not r["numerical_blowup_flag"]], key=lambda r: r["total_measured_nfe"])
        ax.plot([p["total_measured_nfe"] for p in pts], [p["num_rel_l2"] for p in pts], marker=mk, ls=ls, color=COLS[sv], lw=1.7, markersize=4.5, label=sv)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Total Measured NFE (log)"); ax.set_ylabel("Numerical Rel-L2 (log)")
    ax.set_title(f"{skey.upper()}: Numerical Error vs. Total NFE (Refined)"); ax.legend(frameon=True)
plt.tight_layout(); plt.savefig(PLOTS_DIR / "num_error_vs_nfe_refined.png"); plt.close(fig)

# 3. achieved_vs_requested_accuracy.png
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4))
for ax, skey in ((axes[0], "lv"), (axes[1], "fhn")):
    for sv, mk in (("dopri5", "s"), ("dopri8", "^")):
        pts = sorted([r for r in all_primary if r["system_key"] == skey and r["solver_name"] == sv and not r["numerical_blowup_flag"]], key=lambda r: r["rtol"])
        ax.plot([p["rtol"] for p in pts], [p["num_rel_l2"] for p in pts], marker=mk, color=COLS[sv], lw=1.7, markersize=4.5, label=sv)
    xs = np.logspace(-10, -3, 10)
    ax.plot(xs, xs, "k:", lw=1.0, label="y = rtol")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
    ax.set_xlabel("Requested rtol (tighter →)"); ax.set_ylabel("Achieved Numerical Rel-L2")
    ax.set_title(f"{skey.upper()}: Achieved vs. Requested Accuracy"); ax.legend(frameon=True)
plt.tight_layout(); plt.savefig(PLOTS_DIR / "achieved_vs_requested_accuracy.png"); plt.close(fig)

# 4. target_matching_deviation.png
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), sharey=True)
for ax, skey in ((axes[0], "lv"), (axes[1], "fhn")):
    for i, sv in enumerate(("rk4", "dopri5", "dopri8")):
        xs, ys = [], []
        for tidx, g in enumerate(p1b["method_a_matches"][skey]["pm_10pct"]):
            if g["selected"][sv] is not None:
                xs.append(tidx + (i - 1) * 0.24)
                ys.append((g["achieved_errors"][sv] - g["target_rel_l2"]) / g["target_rel_l2"] * 100.0)
        ax.bar(xs, ys, width=0.22, color=COLS[sv], label=sv)
    ax.axhline(10, color="#666666", ls="--", lw=1.0); ax.axhline(-10, color="#666666", ls="--", lw=1.0); ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"T{i}" for i in range(5)])
    ax.set_ylabel("Deviation from Target (%)"); ax.set_title(f"{skey.upper()}: Method A Deviation (±10% Rule)")
    ax.legend(frameon=True, fontsize=8.0)
plt.tight_layout(); plt.savefig(PLOTS_DIR / "target_matching_deviation.png"); plt.close(fig)

# 5. solver_nfe_at_matched_accuracy.png
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4))
for ax, skey in ((axes[0], "lv"), (axes[1], "fhn")):
    comp = [g for g in p1b["method_a_matches"][skey]["pm_10pct"] if g["complete_match"]]
    x = np.arange(len(comp))
    for i, sv in enumerate(("rk4", "dopri5", "dopri8")):
        ax.bar(x + (i - 1) * 0.25, [g["total_nfes"][sv] for g in comp], width=0.24, color=COLS[sv], label=sv)
    ax.set_xticks(x); ax.set_xticklabels([f"{g['target_rel_l2']:.1e}" for g in comp], fontsize=8.2)
    ax.set_xlabel("Matched Target Numerical Rel-L2 (±10%)"); ax.set_ylabel("Total Measured NFE")
    ax.set_title(f"{skey.upper()}: Total NFE at Matched Accuracy"); ax.legend(frameon=True)
plt.tight_layout(); plt.savefig(PLOTS_DIR / "solver_nfe_at_matched_accuracy.png"); plt.close(fig)

# 6. rk4_linear_vs_cubic.png
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3))
for ax, skey in ((axes[0], "lv"), (axes[1], "fhn")):
    lin = sorted([r for r in orig_lin if r["system_key"] == skey], key=lambda r: r["requested_internal_steps"])
    cub = sorted([r for r in orig_primary if r["system_key"] == skey and r["solver_name"] == "rk4"], key=lambda r: r["requested_internal_steps"])
    ax.plot([r["total_measured_nfe"] for r in lin], [r["num_rel_l2"] for r in lin], "x:", color=COLS["lin"], lw=1.8, label="RK4 linear (diag)")
    ax.plot([r["total_measured_nfe"] for r in cub], [r["num_rel_l2"] for r in cub], "o-", color=COLS["rk4"], lw=1.8, label="RK4 cubic (primary)")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Total Measured NFE (log)"); ax.set_ylabel("Numerical Rel-L2 (log)")
    ax.set_title(f"{skey.upper()}: RK4 Linear vs. Cubic"); ax.legend(frameon=True)
plt.tight_layout(); plt.savefig(PLOTS_DIR / "rk4_linear_vs_cubic.png"); plt.close(fig)

# 7. phys_vs_num_error_refined.png
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3))
for ax, skey in ((axes[0], "lv"), (axes[1], "fhn")):
    for sv, mk in (("rk4", "o"), ("dopri5", "s"), ("dopri8", "^")):
        sp = [r for r in all_primary if r["system_key"] == skey and r["solver_name"] == sv and not r["numerical_blowup_flag"]]
        ax.scatter([r["num_rel_l2"] for r in sp], [r["phys_rel_l2"] for r in sp], color=COLS[sv], marker=mk, s=28, alpha=0.8, label=sv)
    ax.axhline(orig["references"][skey]["surrogate_error_vs_phys"]["rel_l2"], color="#666666", ls="--", lw=1.2, label="Surrogate discrepancy")
    ax.set_xscale("log"); ax.set_xlabel("Numerical Rel-L2 (log)"); ax.set_ylabel("Physical Rel-L2")
    ax.set_title(f"{skey.upper()}: Physical vs. Numerical Error"); ax.legend(frameon=True, fontsize=8.0)
plt.tight_layout(); plt.savefig(PLOTS_DIR / "phys_vs_num_error_refined.png"); plt.close(fig)

print(f"\nGenerated {len(list(PLOTS_DIR.glob('*.png')))} plots in {PLOTS_DIR}")
