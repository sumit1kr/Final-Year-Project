"""Analyze Experiment 4B Phase 2A results and generate all 10 required figures."""
import json
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUN_DIR = Path(__file__).resolve().parent
DATA = json.loads((RUN_DIR / "exp4b_p2a_results.json").read_text(encoding="utf-8"))
PLOTS_DIR = RUN_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

records = DATA["records"]
exec_log = DATA["execution_log"]
by_gs = {(r["group_id"], r["solver_name"]): r for r in records}
groups = sorted({r["group_id"] for r in records}, key=lambda g: (0 if g.startswith("lv") else 1, int(g.split("T")[1])))

print("=== PHASE 2A EXECUTION QUALITY ===")
print(f"configs: {len(records)} | obs: {len(exec_log)} | high_var_flags: {len(DATA['high_variability_configs'])}")
print(f"T_f: {DATA['isolated_tf_by_system']}")

print("\n=== ALL 27 CONFIGURATIONS ===")
hdr = f"{'Config ID':<16} {'Target':>9} {'Solver':<6} {'NFE':>5} {'Med(ms)':>9} {'IQR%':>5} {'Tf(us)':>6} {'us/NFE':>6} {'Tnet':>7} {'Res%':>5} {'NumRelL2':>9} {'PhysRelL2':>9}"
print(hdr); print("-" * len(hdr))
for gid in groups:
    for sv in ("rk4", "dopri5", "dopri8"):
        r = by_gs[(gid, sv)]
        print(
            f"{r['config_id']:<16} {r['target_rel_l2']:>9.2e} {sv:<6} {int(r['nfe_median']):>5} "
            f"{r['runtime_ms_median']:>9.3f} {r['runtime_iqr_ratio']*100:>5.2f} {r['tf_median_us']:>6.2f} "
            f"{r['us_per_nfe']:>6.2f} {r['t_net_hat_ms']:>7.2f} {r['residual_fraction_est']*100:>5.1f} "
            f"{r['num_rel_l2']:>9.2e} {r['phys_rel_l2']:>9.6f}"
        )

# Group rankings, winners, penalties
group_summaries = []
nfe_winners = {"rk4": 0, "dopri5": 0, "dopri8": 0}
rt_winners = {"rk4": 0, "dopri5": 0, "dopri8": 0}
rank_agreements = 0
penalties = []

print("\n=== 9 MATCHED-GROUP RANKINGS & MIN-NFE PENALTY ===")
for gid in groups:
    srecs = [by_gs[(gid, sv)] for sv in ("rk4", "dopri5", "dopri8")]
    nfe_rank = [r["solver_name"] for r in sorted(srecs, key=lambda r: r["nfe_median"])]
    rt_rank = [r["solver_name"] for r in sorted(srecs, key=lambda r: r["runtime_ms_median"])]
    nfe_win = nfe_rank[0]
    rt_win = rt_rank[0]
    nfe_winners[nfe_win] += 1
    rt_winners[rt_win] += 1
    agree = (nfe_rank == rt_rank)
    if agree:
        rank_agreements += 1
    rt_of_min_nfe = by_gs[(gid, nfe_win)]["runtime_ms_median"]
    rt_fastest = by_gs[(gid, rt_win)]["runtime_ms_median"]
    penalty_pct = 100.0 * (rt_of_min_nfe / rt_fastest - 1.0)
    penalties.append(penalty_pct)
    print(f"  {gid:<6} ({srecs[0]['target_rel_l2']:.2e}): NFE_rank={nfe_rank} | RT_rank={rt_rank} | agree={agree} | penalty={penalty_pct:+.2f}%")
    group_summaries.append({
        "group_id": gid, "target_rel_l2": srecs[0]["target_rel_l2"],
        "nfe_rank": nfe_rank, "rt_rank": rt_rank, "agree": agree,
        "min_nfe_solver": nfe_win, "fastest_solver": rt_win, "penalty_pct": penalty_pct,
    })

# All 27 pairwise comparisons (round-by-round paired diffs)
pairwise = []
inversions = 0
print("\n=== ALL 27 PAIRWISE COMPARISONS ===")
for gid in groups:
    for s1, s2 in (("rk4", "dopri5"), ("rk4", "dopri8"), ("dopri5", "dopri8")):
        r1, r2 = by_gs[(gid, s1)], by_gs[(gid, s2)]
        diffs = [b - a for a, b in zip(r1["raw_runtimes_ms"], r2["raw_runtimes_ms"])]
        s_d = sorted(diffs)
        q1, q3 = float(np.percentile(s_d, 25)), float(np.percentile(s_d, 75))
        med_d = float(statistics.median(diffs))
        nfe_inv = (r1["nfe_median"] < r2["nfe_median"] and r1["runtime_ms_median"] > r2["runtime_ms_median"]) or \
                  (r2["nfe_median"] < r1["nfe_median"] and r2["runtime_ms_median"] > r1["runtime_ms_median"])
        if nfe_inv:
            inversions += 1
        pos = sum(1 for d in diffs if d > 0)
        neg = sum(1 for d in diffs if d < 0)
        print(
            f"  {gid:<6} {s1:<6} vs {s2:<6}: NFE {int(r1['nfe_median']):>4}/{int(r2['nfe_median']):>4} ({r2['nfe_median']/r1['nfe_median']:.3f}x) | "
            f"RT {r1['runtime_ms_median']:>7.2f}/{r2['runtime_ms_median']:>7.2f} ({r2['runtime_ms_median']/r1['runtime_ms_median']:.3f}x) | "
            f"pair({s2}-{s1}) med={med_d:+7.2f}ms IQR={q3-q1:.2f} (+{pos}/-{neg}) | INV={nfe_inv}"
        )
        pairwise.append({
            "group_id": gid, "s1": s1, "s2": s2,
            "nfe1": int(r1["nfe_median"]), "nfe2": int(r2["nfe_median"]),
            "rt1_ms": r1["runtime_ms_median"], "rt2_ms": r2["runtime_ms_median"],
            "rt_ratio_s2_s1": r2["runtime_ms_median"] / r1["runtime_ms_median"],
            "nfe_ratio_s2_s1": r2["nfe_median"] / r1["nfe_median"],
            "paired_med_diff_ms": med_d, "paired_iqr_ms": q3 - q1,
            "pos_rounds": pos, "neg_rounds": neg, "inversion": nfe_inv,
        })

print(f"\nSUMMARY: min-NFE winners={nfe_winners} | fastest winners={rt_winners}")
print(f"RANK AGREEMENTS: {rank_agreements}/9 | PAIRWISE INVERSIONS: {inversions}/27")
print(f"MIN-NFE PENALTY %: min={min(penalties):.2f}%, med={statistics.median(penalties):.2f}%, max={max(penalties):.2f}%")

summary = {
    "group_summaries": group_summaries, "pairwise": pairwise,
    "nfe_winners": nfe_winners, "rt_winners": rt_winners,
    "rank_agreements": rank_agreements, "pairwise_inversions": inversions,
    "penalties_pct": penalties,
}
(RUN_DIR / "p2a_analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

# ==============================================================================
# 10 PUBLICATION-QUALITY PLOTS
# ==============================================================================
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 180, "font.size": 9.5,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9.8,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
    "axes.spines.top": False, "axes.spines.right": False,
})
COLS = {"rk4": "#1f77b4", "dopri5": "#d62728", "dopri8": "#2ca02c"}

# 1. matched_accuracy_vs_runtime.png
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4))
for ax, skey in ((axes[0], "lv"), (axes[1], "fhn")):
    for sv, mk, ls in (("rk4", "o", "-"), ("dopri5", "s", "--"), ("dopri8", "^", "-.")):
        pts = sorted([r for r in records if r["system_key"] == skey and r["solver_name"] == sv], key=lambda r: r["target_rel_l2"])
        ax.plot([p["target_rel_l2"] for p in pts], [p["runtime_ms_median"] for p in pts], marker=mk, ls=ls, color=COLS[sv], lw=2.0, label=sv)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
    ax.set_xlabel("Matched Target Numerical Rel-L2 (tighter →)"); ax.set_ylabel("Median Runtime (ms, log)")
    ax.set_title(f"{skey.upper()}: Runtime at Matched Accuracy"); ax.legend(frameon=True)
plt.tight_layout(); plt.savefig(PLOTS_DIR / "matched_accuracy_vs_runtime.png"); plt.close(fig)

# 2. matched_accuracy_vs_nfe.png
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4))
for ax, skey in ((axes[0], "lv"), (axes[1], "fhn")):
    for sv, mk, ls in (("rk4", "o", "-"), ("dopri5", "s", "--"), ("dopri8", "^", "-.")):
        pts = sorted([r for r in records if r["system_key"] == skey and r["solver_name"] == sv], key=lambda r: r["target_rel_l2"])
        ax.plot([p["target_rel_l2"] for p in pts], [p["nfe_median"] for p in pts], marker=mk, ls=ls, color=COLS[sv], lw=2.0, label=sv)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
    ax.set_xlabel("Matched Target Numerical Rel-L2 (tighter →)"); ax.set_ylabel("Total Measured NFE (log)")
    ax.set_title(f"{skey.upper()}: NFE at Matched Accuracy"); ax.legend(frameon=True)
plt.tight_layout(); plt.savefig(PLOTS_DIR / "matched_accuracy_vs_nfe.png"); plt.close(fig)

# 3. nfe_vs_runtime_by_solver.png
fig, ax = plt.subplots(figsize=(7.6, 4.6))
for sv, mk in (("rk4", "o"), ("dopri5", "s"), ("dopri8", "^")):
    pts = [r for r in records if r["solver_name"] == sv]
    x = np.array([p["nfe_median"] for p in pts]); y = np.array([p["runtime_ms_median"] for p in pts])
    m, b = np.polyfit(x, y, 1)
    ax.scatter(x, y, color=COLS[sv], marker=mk, s=55, alpha=0.88, label=f"{sv} (~{m*1000:.1f} µs/NFE)")
    xl = np.linspace(x.min(), x.max(), 50); ax.plot(xl, m * xl + b, "--", color=COLS[sv], alpha=0.65)
ax.set_xlabel("Total Measured NFE"); ax.set_ylabel("Median Wall-Clock Runtime (ms)")
ax.set_title("Exp 4B Phase 2A: NFE vs. Runtime Slope Differs by Solver"); ax.legend(frameon=True)
plt.tight_layout(); plt.savefig(PLOTS_DIR / "nfe_vs_runtime_by_solver.png"); plt.close(fig)

# 4. nfe_ranking_vs_runtime_ranking.png
fig, ax = plt.subplots(figsize=(8.6, 4.6))
y_pos = np.arange(len(groups))
for i, gid in enumerate(groups):
    gs = next(g for g in group_summaries if g["group_id"] == gid)
    ax.text(0.05, i, f"{gid} ({gs['target_rel_l2']:.1e})", va="center", fontsize=8.8, fontweight="bold")
    ax.text(0.32, i, " < ".join(gs["nfe_rank"]), va="center", fontsize=8.6, color="#1f77b4")
    ax.text(0.64, i, " < ".join(gs["rt_rank"]), va="center", fontsize=8.6, color="#2f855a" if gs["agree"] else "#d62728", fontweight="bold")
    ax.text(0.91, i, "AGREE" if gs["agree"] else "INVERT", va="center", fontsize=8.2, color="#2f855a" if gs["agree"] else "#d62728", fontweight="bold")
ax.text(0.32, len(groups) - 0.15, "NFE Ranking (low→high)", fontsize=9.2, fontweight="bold")
ax.text(0.64, len(groups) - 0.15, "Runtime Ranking (fast→slow)", fontsize=9.2, fontweight="bold")
ax.set_ylim(-0.7, len(groups) + 0.3); ax.set_xlim(0, 1.05); ax.axis("off")
ax.set_title("Exp 4B Phase 2A: NFE Ranking vs. Runtime Ranking Across 9 Matched Groups")
plt.tight_layout(); plt.savefig(PLOTS_DIR / "nfe_ranking_vs_runtime_ranking.png"); plt.close(fig)

# 5. pairwise_ranking_inversions.png
fig, ax = plt.subplots(figsize=(7.6, 4.5))
pairs_order = [("rk4", "dopri5"), ("rk4", "dopri8"), ("dopri5", "dopri8")]
labels = [f"{a} vs {b}" for a, b in pairs_order]
inv_cnt = [sum(1 for p in pairwise if (p["s1"], p["s2"]) == pr and p["inversion"]) for pr in pairs_order]
agr_cnt = [9 - c for c in inv_cnt]
x = np.arange(3)
ax.bar(x, agr_cnt, color="#2f855a", width=0.52, label="Agreement (lower NFE faster)")
ax.bar(x, inv_cnt, bottom=agr_cnt, color="#d62728", width=0.52, label="Inversion (lower NFE slower)")
for i, (ag, iv) in enumerate(zip(agr_cnt, inv_cnt)):
    ax.text(i, ag + iv + 0.18, f"{iv}/9 inv", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 10.6)
ax.set_ylabel("Matched Groups (out of 9)")
ax.set_title("Exp 4B Phase 2A: Pairwise NFE-vs-Runtime Ranking Inversions"); ax.legend(frameon=True)
plt.tight_layout(); plt.savefig(PLOTS_DIR / "pairwise_ranking_inversions.png"); plt.close(fig)

# 6. min_nfe_selection_penalty.png
fig, ax = plt.subplots(figsize=(8.6, 4.4))
x = np.arange(len(groups))
cols_bar = ["#2f855a" if p == 0 else "#d62728" for p in penalties]
ax.bar(x, penalties, color=cols_bar, width=0.62)
for i, p in enumerate(penalties):
    ax.text(i, p + max(penalties) * 0.02 + 0.4, f"{p:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels([f"{g}\n({by_gs[(g,'rk4')]['target_rel_l2']:.0e})" for g in groups], fontsize=8.0)
ax.set_ylabel("Runtime Penalty (%) of Picking min-NFE Solver")
ax.set_title("Exp 4B Phase 2A: Runtime Penalty from Selecting the Minimum-NFE Solver")
plt.tight_layout(); plt.savefig(PLOTS_DIR / "min_nfe_selection_penalty.png"); plt.close(fig)

# 7. network_vs_residual_p2a.png
fig, ax = plt.subplots(figsize=(7.6, 4.5))
for sv, mk in (("rk4", "o"), ("dopri5", "s"), ("dopri8", "^")):
    pts = [r for r in records if r["solver_name"] == sv]
    ax.scatter([p["nfe_median"] for p in pts], [p["residual_fraction_est"] * 100.0 for p in pts],
               color=COLS[sv], marker=mk, s=55, label=sv)
ax.set_xlabel("Total Measured NFE"); ax.set_ylabel("Estimated Non-Network Residual (%)")
ax.set_title("Exp 4B Phase 2A: Derived Residual Fraction by Solver"); ax.legend(frameon=True)
plt.tight_layout(); plt.savefig(PLOTS_DIR / "network_vs_residual_p2a.png"); plt.close(fig)

# 8. raw_timing_distributions_p2a.png
fig, ax = plt.subplots(figsize=(12.0, 4.8))
data_bp = [by_gs[(g, sv)]["raw_runtimes_ms"] for g in groups for sv in ("rk4", "dopri5", "dopri8")]
bp = ax.boxplot(data_bp, patch_artist=True, showfliers=True, medianprops=dict(color="black", lw=1.2))
for i, patch in enumerate(bp["boxes"]):
    patch.set_facecolor(COLS[("rk4", "dopri5", "dopri8")[i % 3]]); patch.set_alpha(0.6)
ax.set_yscale("log"); ax.set_xticks(range(2, 28, 3)); ax.set_xticklabels(groups, fontsize=8.8)
ax.set_ylabel("Wall-Clock Runtime (ms, log scale)")
ax.set_title("Exp 4B Phase 2A: Raw Measured Timing Distributions (27 Configs × 15 = 405 Solves, 0 High-IQR Flags)")
plt.tight_layout(); plt.savefig(PLOTS_DIR / "raw_timing_distributions_p2a.png"); plt.close(fig)

# 9. achieved_vs_target_error_p2a.png
fig, ax = plt.subplots(figsize=(7.6, 4.5))
for sv, mk in (("rk4", "o"), ("dopri5", "s"), ("dopri8", "^")):
    pts = [r for r in records if r["solver_name"] == sv]
    ax.scatter([p["target_rel_l2"] for p in pts],
               [(p["num_rel_l2"] - p["target_rel_l2"]) / p["target_rel_l2"] * 100.0 for p in pts],
               color=COLS[sv], marker=mk, s=55, label=sv)
ax.axhline(10, color="#666666", ls="--", lw=1.0); ax.axhline(-10, color="#666666", ls="--", lw=1.0); ax.axhline(0, color="black", lw=0.8)
ax.set_xscale("log"); ax.invert_xaxis(); ax.set_xlabel("Target Numerical Rel-L2"); ax.set_ylabel("Achieved Deviation from Target (%)")
ax.set_title("Exp 4B Phase 2A: Achieved vs. Target Numerical Error (±10% Band)"); ax.legend(frameon=True)
plt.tight_layout(); plt.savefig(PLOTS_DIR / "achieved_vs_target_error_p2a.png"); plt.close(fig)

# 10. work_precision_diagrams.png
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4))
for ax, skey in ((axes[0], "lv"), (axes[1], "fhn")):
    for sv, mk, ls in (("rk4", "o", "-"), ("dopri5", "s", "--"), ("dopri8", "^", "-.")):
        pts = sorted([r for r in records if r["system_key"] == skey and r["solver_name"] == sv], key=lambda r: r["runtime_ms_median"])
        ax.plot([p["runtime_ms_median"] for p in pts], [p["num_rel_l2"] for p in pts], marker=mk, ls=ls, color=COLS[sv], lw=2.0, label=sv)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Median Wall-Clock Runtime (ms, log)"); ax.set_ylabel("Numerical Rel-L2 (log)")
    ax.set_title(f"{skey.upper()}: Work-Precision Diagram"); ax.legend(frameon=True)
plt.tight_layout(); plt.savefig(PLOTS_DIR / "work_precision_diagrams.png"); plt.close(fig)

print(f"\nGenerated {len(list(PLOTS_DIR.glob('*.png')))} plots in {PLOTS_DIR}")
