"""Analyze Experiment 4B Phase 2C (Method B final + Policy A vs B) and generate 12 plots."""
import json
import math
import random
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUN_DIR = Path(__file__).resolve().parent
ROOT = RUN_DIR.parents[2]
ORIG_P2C_PATH = ROOT / "runs" / "exp4b_phase2b" / "20261229T061519Z_exp4b_p2b" / "locked_phase2c_manifest.json"
SUPP_PATH = RUN_DIR.parent / "supplementary_min_nfe_manifest.json"
PLOTS_DIR = RUN_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

data = json.loads((RUN_DIR / "exp4b_p2c_results.json").read_text(encoding="utf-8"))
orig_p2c = json.loads(ORIG_P2C_PATH.read_text(encoding="utf-8"))
supp = json.loads(SUPP_PATH.read_text(encoding="utf-8"))
rec_by_id = {r["candidate_id"]: r for r in data["records"]}

BOOTSTRAP_SEED = 42
BOOTSTRAP_B = 2000


def q_lin(vals, p):
    s = sorted(vals); idx = p * (len(s) - 1); lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    return float(s[lo]) if lo == hi else float(s[lo] + (idx - lo) * (s[hi] - s[lo]))


def boot_ci(diffs):
    rng = random.Random(BOOTSTRAP_SEED); n = len(diffs)
    bs = [statistics.median([diffs[rng.randrange(n)] for _ in range(n)]) for _ in range(BOOTSTRAP_B)]
    return q_lin(bs, 0.025), q_lin(bs, 0.975)


print("=== PHASE 2C PRIMARY METHOD B RESULTS (10 BUDGET GROUPS, 30 CONFIGS) ===")
budget_summaries = []
pairwise = []
full_agree = 0
fastest_correct = 0
prelim_final_win_agree = 0
inversions = 0
equiv_inv = {"1pct": 0, "2pct": 0, "5pct": 0}
penalties = []
drifts = []

for skey in ("lv", "fhn"):
    print(f"\n  [{skey.upper()}]")
    for sel in orig_p2c["selections"][skey]:
        bidx = sel["budget_idx"]
        budget = sel["error_budget"]
        smap = {sv: rec_by_id[sel["selected"][sv]["candidate_id"]] for sv in ("rk4", "dopri5", "dopri8")}
        for sv, r in smap.items():
            assert r["num_rel_l2"] <= budget, f"Budget violation {skey} B{bidx} {sv}"
            drifts.append((r["runtime_ms_median"] - r["prelim_median_ms"]) / r["prelim_median_ms"] * 100.0)

        nfe_rank = [sv for sv in sorted(smap, key=lambda s: smap[s]["nfe_median"])]
        rt_rank = [sv for sv in sorted(smap, key=lambda s: smap[s]["runtime_ms_median"])]
        prelim_win = min(smap, key=lambda s: smap[s]["prelim_median_ms"])
        if nfe_rank == rt_rank:
            full_agree += 1
        if nfe_rank[0] == rt_rank[0]:
            fastest_correct += 1
        if prelim_win == rt_rank[0]:
            prelim_final_win_agree += 1
        pen = 100.0 * (smap[nfe_rank[0]]["runtime_ms_median"] / smap[rt_rank[0]]["runtime_ms_median"] - 1.0)
        penalties.append(pen)

        print(
            f"    B{bidx} ({budget:.2e}): NFE_rank={nfe_rank} | RT_rank={rt_rank} | agree={nfe_rank==rt_rank} | "
            f"prelim_win={prelim_win}({prelim_win==rt_rank[0]}) | pen={pen:+.2f}% | "
            f"RTs={{rk4:{smap['rk4']['runtime_ms_median']:.2f}, d5:{smap['dopri5']['runtime_ms_median']:.2f}, d8:{smap['dopri8']['runtime_ms_median']:.2f}}}"
        )
        budget_summaries.append({
            "system_key": skey, "budget_idx": bidx, "error_budget": budget,
            "nfe_rank": nfe_rank, "rt_rank": rt_rank, "agree": (nfe_rank == rt_rank),
            "min_nfe_solver": nfe_rank[0], "fastest_solver": rt_rank[0],
            "prelim_winner": prelim_win, "prelim_final_agree": (prelim_win == rt_rank[0]),
            "penalty_pct": pen,
            "selected": {sv: {"candidate_id": smap[sv]["candidate_id"], "nfe": smap[sv]["nfe_median"], "prelim_ms": smap[sv]["prelim_median_ms"], "final_ms": smap[sv]["runtime_ms_median"], "num_rel_l2": smap[sv]["num_rel_l2"], "phys_rel_l2": smap[sv]["phys_rel_l2"], "res_pct": smap[sv]["residual_fraction_est"]*100} for sv in ("rk4", "dopri5", "dopri8")},
        })

        for s1, s2 in (("rk4", "dopri5"), ("rk4", "dopri8"), ("dopri5", "dopri8")):
            r1, r2 = smap[s1], smap[s2]
            diffs = [b - a for a, b in zip(r1["raw_runtimes_ms"], r2["raw_runtimes_ms"])]
            med_d = statistics.median(diffs)
            iqr_d = q_lin(diffs, 0.75) - q_lin(diffs, 0.25)
            ci_lo, ci_hi = boot_ci(diffs)
            rel_pct = abs(r2["runtime_ms_median"] - r1["runtime_ms_median"]) / min(r1["runtime_ms_median"], r2["runtime_ms_median"]) * 100.0
            inv = (r1["nfe_median"] < r2["nfe_median"] and r1["runtime_ms_median"] > r2["runtime_ms_median"]) or (r2["nfe_median"] < r1["nfe_median"] and r2["runtime_ms_median"] > r1["runtime_ms_median"])
            if inv:
                inversions += 1
                for k, th in (("1pct", 1.0), ("2pct", 2.0), ("5pct", 5.0)):
                    if rel_pct > th:
                        equiv_inv[k] += 1
            pairwise.append({
                "system_key": skey, "budget_idx": bidx, "s1": s1, "s2": s2,
                "nfe1": r1["nfe_median"], "nfe2": r2["nfe_median"],
                "diff_of_medians_ms": round(r2["runtime_ms_median"] - r1["runtime_ms_median"], 4),
                "median_paired_diff_ms": round(med_d, 4), "iqr_paired_diff_ms": round(iqr_d, 4),
                "ci95": [round(ci_lo, 4), round(ci_hi, 4)], "rel_diff_pct": round(rel_pct, 2),
                "pos": sum(1 for d in diffs if d > 0), "neg": sum(1 for d in diffs if d < 0),
                "raw_inversion": inv,
            })

print(f"\n[PRIMARY METHOD B SUMMARY]")
print(f"  Full 3-solver ranking agreements: {full_agree}/10 (disagreements: {10-full_agree}/10)")
print(f"  Min-NFE fastest-solver correct: {fastest_correct}/10 (incorrect: {10-fastest_correct}/10)")
print(f"  Prelim-vs-final winner agreement: {prelim_final_win_agree}/10")
print(f"  Pairwise inversions (raw): {inversions}/30 | Post-hoc (>1%/>2%/>5%): {equiv_inv}")
inc_pens = [p for p in penalties if p > 0]
print(f"  Penalties: max={max(penalties):.2f}%, mean_all10={statistics.mean(penalties):.2f}%, mean_inc={statistics.mean(inc_pens) if inc_pens else 0:.2f}%, med={statistics.median(penalties):.2f}%")
print(f"  Prelim->Final drift: min={min(drifts):+.2f}%, med={statistics.median(drifts):+.2f}%, max={max(drifts):+.2f}%")

# Policy A (min-NFE) vs Policy B (min-prelim-RT) on independent Phase 2C measurements
print("\n=== SUPPLEMENTARY POLICY A (min-NFE) vs POLICY B (min-prelim-RT) ON PHASE 2C ===")
policy_out = []
pol_agree = 0
pol_a_faster = 0
pol_b_faster = 0
for skey in ("lv", "fhn"):
    for ps in supp["policy_selections"][skey]:
        bidx = ps["budget_idx"]
        ra = rec_by_id[ps["policy_a_min_nfe"]["candidate_id"]]
        rb = rec_by_id[ps["policy_b_min_prelim_rt"]["candidate_id"]]
        agree = (ra["candidate_id"] == rb["candidate_id"])
        rt_diff = ra["runtime_ms_median"] - rb["runtime_ms_median"]
        pct_diff = (ra["runtime_ms_median"] / rb["runtime_ms_median"] - 1.0) * 100.0
        if agree:
            pol_agree += 1
        elif rt_diff < 0:
            pol_a_faster += 1
        else:
            pol_b_faster += 1
        print(
            f"  {skey.upper()} B{bidx}: A={ra['solver_name']}({ra['nfe_median']}NFE, {ra['runtime_ms_median']:.2f}ms) | "
            f"B={rb['solver_name']}({rb['nfe_median']}NFE, {rb['runtime_ms_median']:.2f}ms) | "
            f"A-B={rt_diff:+.2f}ms ({pct_diff:+.2f}%) | agree={agree}"
        )
        policy_out.append({
            "system_key": skey, "budget_idx": bidx, "error_budget": ps["error_budget"],
            "agree": agree, "a_id": ra["candidate_id"], "b_id": rb["candidate_id"],
            "a_solver": ra["solver_name"], "b_solver": rb["solver_name"],
            "a_nfe": ra["nfe_median"], "b_nfe": rb["nfe_median"],
            "a_final_ms": ra["runtime_ms_median"], "b_final_ms": rb["runtime_ms_median"],
            "a_minus_b_ms": round(rt_diff, 4), "a_vs_b_pct": round(pct_diff, 2),
        })

print(f"  POLICY SUMMARY: agree={pol_agree}/10 | Policy A (min-NFE) faster={pol_a_faster} | Policy B (min-prelim-RT) faster={pol_b_faster}")

summary = {
    "budget_summaries": budget_summaries, "pairwise": pairwise,
    "full_agree": full_agree, "fastest_correct": fastest_correct,
    "prelim_final_win_agree": prelim_final_win_agree, "pairwise_inversions": inversions,
    "equiv_inversions": equiv_inv, "penalties_pct": penalties,
    "policy_comparison": policy_out,
    "policy_summary": {"agree": pol_agree, "a_faster": pol_a_faster, "b_faster": pol_b_faster},
    "drift_pct_range": [min(drifts), max(drifts)],
}
(RUN_DIR / "p2c_analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

# ==============================================================================
# 12 PLOTS
# ==============================================================================
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 180, "font.size": 9.3,
    "axes.titlesize": 10.8, "axes.titleweight": "bold", "axes.labelsize": 9.5,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
    "axes.spines.top": False, "axes.spines.right": False,
})
COLS = {"rk4": "#1f77b4", "dopri5": "#d62728", "dopri8": "#2ca02c"}

# 1. budget_vs_runtime.png
fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3))
for ax, skey in ((axes[0], "lv"), (axes[1], "fhn")):
    bs = [b for b in budget_summaries if b["system_key"] == skey]
    for sv, mk, ls in (("rk4", "o", "-"), ("dopri5", "s", "--"), ("dopri8", "^", "-.")):
        ax.plot([b["error_budget"] for b in bs], [b["selected"][sv]["final_ms"] for b in bs], marker=mk, ls=ls, color=COLS[sv], lw=2, label=sv)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
    ax.set_xlabel("Error Budget (tighter →)"); ax.set_ylabel("Final Median Runtime (ms)")
    ax.set_title(f"{skey.upper()}: Error Budget vs. Final Runtime"); ax.legend(frameon=True)
plt.tight_layout(); plt.savefig(PLOTS_DIR / "budget_vs_runtime.png"); plt.close(fig)

# 2. budget_vs_nfe.png
fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3))
for ax, skey in ((axes[0], "lv"), (axes[1], "fhn")):
    bs = [b for b in budget_summaries if b["system_key"] == skey]
    for sv, mk, ls in (("rk4", "o", "-"), ("dopri5", "s", "--"), ("dopri8", "^", "-.")):
        ax.plot([b["error_budget"] for b in bs], [b["selected"][sv]["nfe"] for b in bs], marker=mk, ls=ls, color=COLS[sv], lw=2, label=sv)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
    ax.set_xlabel("Error Budget (tighter →)"); ax.set_ylabel("Total Measured NFE")
    ax.set_title(f"{skey.upper()}: Error Budget vs. NFE"); ax.legend(frameon=True)
plt.tight_layout(); plt.savefig(PLOTS_DIR / "budget_vs_nfe.png"); plt.close(fig)

# 3. work_precision_curves_p2c.png
fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3))
for ax, skey in ((axes[0], "lv"), (axes[1], "fhn")):
    for sv, mk in (("rk4", "o"), ("dopri5", "s"), ("dopri8", "^")):
        pts = sorted([r for r in data["records"] if r["system_key"] == skey and r["solver_name"] == sv and r["workload_group"] == "primary_method_b"], key=lambda r: r["runtime_ms_median"])
        ax.plot([p["runtime_ms_median"] for p in pts], [p["num_rel_l2"] for p in pts], marker=mk, color=COLS[sv], lw=2, label=sv)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Final Median Runtime (ms)"); ax.set_ylabel("Numerical Rel-L2")
    ax.set_title(f"{skey.upper()}: Method B Work-Precision"); ax.legend(frameon=True)
plt.tight_layout(); plt.savefig(PLOTS_DIR / "work_precision_curves_p2c.png"); plt.close(fig)

# 4. prelim_vs_final_runtime.png
fig, ax = plt.subplots(figsize=(6.8, 5.2))
prim30 = [r for r in data["records"] if r["workload_group"] == "primary_method_b"]
for sv, mk in (("rk4", "o"), ("dopri5", "s"), ("dopri8", "^")):
    pts = [r for r in prim30 if r["solver_name"] == sv]
    ax.scatter([p["prelim_median_ms"] for p in pts], [p["runtime_ms_median"] for p in pts], color=COLS[sv], marker=mk, s=55, label=sv)
lim = [25, 290]; ax.plot(lim, lim, "k:", lw=1.2, label="y = x")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Phase 2B Preliminary Median (ms)"); ax.set_ylabel("Phase 2C Final Median (ms)")
ax.set_title("Preliminary vs. Independent Final Runtime"); ax.legend(frameon=True)
plt.tight_layout(); plt.savefig(PLOTS_DIR / "prelim_vs_final_runtime.png"); plt.close(fig)

# 5. prelim_vs_final_winners.png
fig, ax = plt.subplots(figsize=(8.8, 4.5))
for i, b in enumerate(budget_summaries):
    ax.text(0.05, i, f"{b['system_key'].upper()} B{b['budget_idx']} ({b['error_budget']:.1e})", va="center", fontsize=8.5, fontweight="bold")
    ax.text(0.38, i, f"Prelim: {b['prelim_winner']}", va="center", fontsize=8.6, color="#1f77b4")
    ax.text(0.62, i, f"Final: {b['fastest_solver']}", va="center", fontsize=8.6, color="#2f855a" if b["prelim_final_agree"] else "#d62728", fontweight="bold")
    ax.text(0.86, i, "MATCH" if b["prelim_final_agree"] else "FLIP", va="center", fontsize=8.2, color="#2f855a" if b["prelim_final_agree"] else "#d62728", fontweight="bold")
ax.set_ylim(-0.7, len(budget_summaries) - 0.1); ax.set_xlim(0, 1.0); ax.axis("off")
ax.set_title(f"Phase 2B Preliminary vs. Phase 2C Final Winners ({prelim_final_win_agree}/10 Agree)")
plt.tight_layout(); plt.savefig(PLOTS_DIR / "prelim_vs_final_winners.png"); plt.close(fig)

# 6. nfe_vs_runtime_ranking_p2c.png
fig, ax = plt.subplots(figsize=(9.2, 4.7))
for i, b in enumerate(budget_summaries):
    ax.text(0.03, i, f"{b['system_key'].upper()} B{b['budget_idx']}", va="center", fontsize=8.5, fontweight="bold")
    ax.text(0.22, i, " < ".join(b["nfe_rank"]), va="center", fontsize=8.4, color="#1f77b4")
    ax.text(0.56, i, " < ".join(b["rt_rank"]), va="center", fontsize=8.4, color="#2f855a" if b["agree"] else "#d62728", fontweight="bold")
    ax.text(0.88, i, "AGREE" if b["agree"] else "INVERT", va="center", fontsize=8.0, color="#2f855a" if b["agree"] else "#d62728", fontweight="bold")
ax.set_ylim(-0.7, len(budget_summaries) - 0.1); ax.set_xlim(0, 1.02); ax.axis("off")
ax.set_title(f"Method B Final: NFE Ranking vs. Runtime Ranking ({full_agree}/10 Full Agree)")
plt.tight_layout(); plt.savefig(PLOTS_DIR / "nfe_vs_runtime_ranking_p2c.png"); plt.close(fig)

# 7. pairwise_inversions_p2c.png
fig, ax = plt.subplots(figsize=(7.6, 4.3))
prs = [("rk4", "dopri5"), ("rk4", "dopri8"), ("dopri5", "dopri8")]
ic = [sum(1 for p in pairwise if (p["s1"], p["s2"]) == pr and p["raw_inversion"]) for pr in prs]
ac = [10 - c for c in ic]
x = np.arange(3)
ax.bar(x, ac, color="#2f855a", width=0.52, label="Agreement")
ax.bar(x, ic, bottom=ac, color="#d62728", width=0.52, label="Inversion")
for i, (a, iv) in enumerate(zip(ac, ic)):
    ax.text(i, a + iv + 0.18, f"{iv}/10 inv", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels([f"{a} vs {b}" for a, b in prs]); ax.set_ylim(0, 11.6)
ax.set_ylabel("Budget Groups (out of 10)"); ax.set_title("Method B Final: Pairwise Ranking Inversions"); ax.legend(frameon=True)
plt.tight_layout(); plt.savefig(PLOTS_DIR / "pairwise_inversions_p2c.png"); plt.close(fig)

# 8. selection_penalties_p2c.png
fig, ax = plt.subplots(figsize=(9.0, 4.3))
x = np.arange(len(penalties))
ax.bar(x, penalties, color=["#2f855a" if p == 0 else "#d62728" for p in penalties], width=0.62)
for i, p in enumerate(penalties):
    ax.text(i, p + 0.5, f"{p:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels([f"{b['system_key'].upper()}\nB{b['budget_idx']}" for b in budget_summaries], fontsize=8.0)
ax.set_ylabel("Runtime Penalty (%) of min-NFE Selected Solver")
ax.set_title("Method B Final: Min-NFE Selection Penalty")
plt.tight_layout(); plt.savefig(PLOTS_DIR / "selection_penalties_p2c.png"); plt.close(fig)

# 9. policy_a_vs_b_comparison.png
fig, ax = plt.subplots(figsize=(9.2, 4.3))
x = np.arange(len(policy_out))
vals = [p["a_vs_b_pct"] for p in policy_out]
ax.bar(x, vals, color=["#2f855a" if v < 0 else ("#d62728" if v > 0 else "#888888") for v in vals], width=0.62)
ax.axhline(0, color="black", lw=0.9)
for i, v in enumerate(vals):
    ax.text(i, v + (1.2 if v >= 0 else -1.8), f"{v:+.1f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.6, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels([f"{p['system_key'].upper()}\nB{p['budget_idx']}" for p in policy_out], fontsize=8.0)
ax.set_ylabel("Policy A (min-NFE) vs. Policy B (min-prelim-RT) %")
ax.set_title("Supplementary Policy Comparison (Positive = Min-NFE Slower)")
plt.tight_layout(); plt.savefig(PLOTS_DIR / "policy_a_vs_b_comparison.png"); plt.close(fig)

# 10. budget_compliance.png
fig, ax = plt.subplots(figsize=(8.6, 4.3))
for sv, mk in (("rk4", "o"), ("dopri5", "s"), ("dopri8", "^")):
    bs = budget_summaries
    ax.scatter([b["error_budget"] for b in bs], [b["selected"][sv]["num_rel_l2"] / b["error_budget"] for b in bs],
               color=COLS[sv], marker=mk, s=55, label=sv)
ax.axhline(1.0, color="black", ls="--", lw=1.2, label="Budget limit (1.0)")
ax.set_xscale("log"); ax.set_xlabel("Error Budget"); ax.set_ylabel("Achieved Error / Budget (≤ 1.0 = compliant)")
ax.set_title("Method B Final: Error Budget Compliance"); ax.legend(frameon=True)
plt.tight_layout(); plt.savefig(PLOTS_DIR / "budget_compliance.png"); plt.close(fig)

# 11. runtime_distributions_p2c.png
fig, ax = plt.subplots(figsize=(12.4, 4.8))
bps = [r["raw_runtimes_ms"] for r in data["records"]]
bp = ax.boxplot(bps, patch_artist=True, showfliers=True, medianprops=dict(color="black", lw=1.1))
for i, patch in enumerate(bp["boxes"]):
    patch.set_facecolor(COLS[data["records"][i]["solver_name"]]); patch.set_alpha(0.6)
ax.set_yscale("log"); ax.set_ylabel("Wall-Clock Runtime (ms, log)")
ax.set_xticks(range(1, len(data["records"]) + 1)); ax.set_xticklabels([f"{r['system_key'][:2].upper()}_{r['solver_name'][:2]}{i}" for i, r in enumerate(data["records"])], rotation=60, fontsize=6.5)
ax.set_title("Phase 2C Raw Timing Distributions (32 Unique Candidates × 15 = 480 Solves, 0 High-IQR Flags)")
plt.tight_layout(); plt.savefig(PLOTS_DIR / "runtime_distributions_p2c.png"); plt.close(fig)

# 12. network_vs_residual_p2c.png
fig, ax = plt.subplots(figsize=(7.6, 4.5))
for sv, mk in (("rk4", "o"), ("dopri5", "s"), ("dopri8", "^")):
    pts = [r for r in data["records"] if r["solver_name"] == sv]
    ax.scatter([p["nfe_median"] for p in pts], [p["residual_fraction_est"] * 100.0 for p in pts], color=COLS[sv], marker=mk, s=55, label=sv)
ax.set_xlabel("Total Measured NFE"); ax.set_ylabel("Estimated Non-Network Residual (%)")
ax.set_title("Phase 2C: Derived Non-Network Residual Fraction by Solver"); ax.legend(frameon=True)
plt.tight_layout(); plt.savefig(PLOTS_DIR / "network_vs_residual_p2c.png"); plt.close(fig)

print(f"\nGenerated {len(list(PLOTS_DIR.glob('*.png')))} plots in {PLOTS_DIR}")
