"""Experiment 5A Phase 4 (Part 1–4): OOF Solver Ranking Evaluation.

READ-ONLY evaluation using existing pooled Leave-One-Mu-Out (LOMO) predictions:
  experiments/logs/exp5a/phase4_solver_aware/exp5a_phase4_solver_aware_summary.json
  experiments/logs/exp5a/phase3_full/exp5a_full_168_results.json

Evaluates Models A–E (linear & log-log) plus Minimum Reported NFE baseline
across all 28 (study, tol_tier, mu) groups of 6 solvers using declared
numerical tie tolerance and permutation-invariant tie-compatible metrics.
Executes ZERO new scientific integrations, benchmarks, or training.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P3_JSON = ROOT / "experiments" / "logs" / "exp5a" / "phase3_full" / "exp5a_full_168_results.json"
SA_JSON = ROOT / "experiments" / "logs" / "exp5a" / "phase4_solver_aware" / "exp5a_phase4_solver_aware_summary.json"
OUT_DIR = ROOT / "experiments" / "logs" / "exp5a" / "phase4_ranking"
FIG_DIR = ROOT / "docs" / "figures" / "exp5a_phase4_ranking"

MU_VALUES = (1, 2, 5, 10, 25, 50, 100)
CORE_SPECS = ("A_nfe", "B_nfe_njev_nlu", "C_nfe_plus_fam", "D_nfe_x_fam", "E_nfe_x_fam_plus_njev_nlu")
TIE_ABS_TOL = 1e-9  # Declared numerical tolerance for predicted score ties (ms or NFE)


def is_tie_compatible(items: list[dict[str, Any]], score_key: str = "pred", tol: float = TIE_ABS_TOL) -> bool:
    """True iff sorting by actual runtime yields nondecreasing predicted scores (within tol)."""
    ordered = sorted(items, key=lambda x: x["actual_ms"])
    for a, b in zip(ordered, ordered[1:]):
        if b[score_key] + tol < a[score_key]:
            return False
    return True


def evaluate_score_vector(
    records: list[dict[str, Any]],
    scores: list[float],
    model_id: str,
    model_label: str,
    tie_tol: float = TIE_ABS_TOL,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate ranking metrics across all 28 groups for one score vector."""
    assert len(records) == len(scores) == 168
    by_grp: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for r, sc in zip(records, scores):
        key = (r["study"], r["tol_tier"], int(r["mu"]))
        by_grp.setdefault(key, []).append({
            "config_id": r["config_id"],
            "solver_key": r["solver_key"],
            "actual_ms": float(r["runtime_ms_median"]),
            "pred": float(sc),
        })

    assert len(by_grp) == 28
    unique_correct = 0
    fastest_in_set = 0
    tie_groups = 0
    tie_sizes: list[int] = []
    tie_compat_full = 0
    pw_total = pw_agree = pw_inv = pw_tie = 0
    opt_pens: list[float] = []
    pess_pens: list[float] = []
    exp_pens: list[float] = []
    per_group: list[dict[str, Any]] = []
    by_subset: dict[str, dict[str, Any]] = {}

    for st in ("5A-I", "5A-II"):
        for tr in ("primary", "secondary"):
            sk = f"{st}_{tr}"
            sub_unique = sub_in_set = sub_ties = sub_tc = 0
            sub_exp: list[float] = []
            for mu in MU_VALUES:
                grp = by_grp[(st, tr, mu)]
                assert len(grp) == 6
                min_actual = min(x["actual_ms"] for x in grp)
                fastest_keys = {x["solver_key"] for x in grp if abs(x["actual_ms"] - min_actual) <= 1e-12}
                min_pred = min(x["pred"] for x in grp)
                pred_min_set = [x for x in grp if abs(x["pred"] - min_pred) <= tie_tol]
                pred_min_keys = sorted(x["solver_key"] for x in pred_min_set)

                is_tie = len(pred_min_set) > 1
                in_set = any(x["solver_key"] in fastest_keys for x in pred_min_set)
                is_uniq_ok = (not is_tie) and in_set
                tc_ok = is_tie_compatible(grp, "pred", tie_tol)

                if is_tie:
                    tie_groups += 1
                    sub_ties += 1
                    tie_sizes.append(len(pred_min_set))
                if in_set:
                    fastest_in_set += 1
                    sub_in_set += 1
                if is_uniq_ok:
                    unique_correct += 1
                    sub_unique += 1
                if tc_ok:
                    tie_compat_full += 1
                    sub_tc += 1

                pens = [100.0 * (x["actual_ms"] / min_actual - 1.0) for x in pred_min_set]
                opt_p = min(pens)
                pess_p = max(pens)
                exp_p = float(statistics.mean(pens))
                opt_pens.append(opt_p)
                pess_pens.append(pess_p)
                exp_pens.append(exp_p)
                sub_exp.append(exp_p)

                # Pairwise
                g_inv = g_agree = g_tie = 0
                for i in range(6):
                    for j in range(i + 1, 6):
                        pw_total += 1
                        a, b = grp[i], grp[j]
                        if abs(a["pred"] - b["pred"]) <= tie_tol:
                            pw_tie += 1
                            g_tie += 1
                        elif (a["pred"] < b["pred"] and a["actual_ms"] > b["actual_ms"]) or (
                            b["pred"] < a["pred"] and b["actual_ms"] > a["actual_ms"]
                        ):
                            pw_inv += 1
                            g_inv += 1
                        else:
                            pw_agree += 1
                            g_agree += 1

                per_group.append({
                    "model_id": model_id,
                    "study": st,
                    "tol_tier": tr,
                    "mu": mu,
                    "fastest_solvers": sorted(fastest_keys),
                    "fastest_ms": min_actual,
                    "pred_min_set": pred_min_keys,
                    "pred_min_size": len(pred_min_set),
                    "is_pred_tie": is_tie,
                    "fastest_in_pred_set": in_set,
                    "unique_correct": is_uniq_ok,
                    "tie_compatible_full": tc_ok,
                    "opt_penalty_pct": opt_p,
                    "pess_penalty_pct": pess_p,
                    "exp_penalty_pct": exp_p,
                    "pairwise_agree": g_agree,
                    "pairwise_inv": g_inv,
                    "pairwise_tie": g_tie,
                })

            by_subset[sk] = {
                "groups": 7,
                "unique_correct": sub_unique,
                "fastest_in_set": sub_in_set,
                "pred_ties": sub_ties,
                "tie_compatible_full": sub_tc,
                "mean_exp_penalty_pct": float(statistics.mean(sub_exp)),
                "max_exp_penalty_pct": float(max(sub_exp)),
            }

    summary = {
        "model_id": model_id,
        "model_label": model_label,
        "tie_abs_tol": tie_tol,
        "groups": 28,
        "unique_correct": unique_correct,
        "fastest_in_set": fastest_in_set,
        "pred_tie_groups": tie_groups,
        "pred_tie_sizes": tie_sizes,
        "tie_compatible_full": tie_compat_full,
        "pairwise_total": pw_total,
        "pairwise_agree": pw_agree,
        "pairwise_inversions": pw_inv,
        "pairwise_ties": pw_tie,
        "opt_penalty_median_pct": float(statistics.median(opt_pens)),
        "opt_penalty_max_pct": float(max(opt_pens)),
        "pess_penalty_median_pct": float(statistics.median(pess_pens)),
        "pess_penalty_max_pct": float(max(pess_pens)),
        "exp_penalty_mean_pct": float(statistics.mean(exp_pens)),
        "exp_penalty_median_pct": float(statistics.median(exp_pens)),
        "exp_penalty_max_pct": float(max(exp_pens)),
        "by_subset": by_subset,
    }
    return summary, per_group


def make_plots(fig_dir: Path, summaries: list[dict[str, Any]]) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 180, "font.size": 8.4,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    })
    created: list[str] = []

    def _save(name: str) -> None:
        plt.savefig(fig_dir / name, facecolor="white", bbox_inches="tight")
        plt.close()
        created.append(name)

    labels = [s["model_label"] for s in summaries]
    xs = np.arange(len(summaries))
    w = 0.36

    # 1. Fastest-in-predicted-set vs unique correct selections
    fig, ax = plt.subplots(figsize=(11.2, 4.9))
    ax.bar(xs - w / 2, [s["fastest_in_set"] for s in summaries], w, color="#00786d", label="Fastest inside predicted min set (tie-aware)")
    ax.bar(xs + w / 2, [s["unique_correct"] for s in summaries], w, color="#265ba5", label="Unique correct fastest selection")
    ax.axhline(28, color="#666666", ls="--", lw=0.9, label="Max (28 groups)")
    for i, s in enumerate(summaries):
        ax.text(i - w / 2, s["fastest_in_set"] + 0.4, str(s["fastest_in_set"]), ha="center", fontsize=7.2, fontweight="bold")
        ax.text(i + w / 2, s["unique_correct"] + 0.4, str(s["unique_correct"]), ha="center", fontsize=7.2)
    ax.set_xticks(xs, labels, rotation=32, ha="right")
    ax.set_ylim(0, 31.5)
    ax.set_ylabel("Groups correct (out of 28)")
    ax.set_title("OOF Solver Selection Coverage: Tie-Aware vs Unique Correct\n(Post-Solve Counters Only — Not Pre-Execution Selection)", fontweight="bold")
    ax.legend(frameon=True, fontsize=7.6)
    _save("01_ranking_selection_coverage.png")

    # 2. Expected & pessimistic max runtime penalties (%)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9), sharey=False)
    axes[0].bar(xs, [s["exp_penalty_mean_pct"] for s in summaries], color="#d97706", alpha=0.88)
    axes[0].set_xticks(xs, labels, rotation=32, ha="right")
    axes[0].set_ylabel("Mean expected penalty under uniform tie-break (%)")
    axes[0].set_title("Mean Expected Selection Penalty (%)")
    for i, s in enumerate(summaries):
        axes[0].text(i, s["exp_penalty_mean_pct"] + 1.0, f"{s['exp_penalty_mean_pct']:.1f}%", ha="center", fontsize=6.8)

    axes[1].bar(xs - w / 2, [s["opt_penalty_max_pct"] for s in summaries], w, color="#265ba5", label="Optimistic max")
    axes[1].bar(xs + w / 2, [s["pess_penalty_max_pct"] for s in summaries], w, color="#b54322", label="Pessimistic max")
    axes[1].set_xticks(xs, labels, rotation=32, ha="right")
    axes[1].set_ylabel("Worst-group runtime penalty (%)")
    axes[1].set_title("Worst-Group Optimistic vs Pessimistic Penalty (%)")
    axes[1].legend(frameon=True, fontsize=7.4)
    fig.suptitle("Runtime Penalties of Selecting Minimum-Predicted-Score Solver (28 Groups)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save("02_ranking_penalties.png")

    # 3. Pairwise inversions (out of 420) and full tie-compatible agreement (out of 28)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    axes[0].bar(xs, [s["pairwise_inversions"] for s in summaries], color="#b54322", alpha=0.88)
    axes[0].set_xticks(xs, labels, rotation=32, ha="right")
    axes[0].set_ylabel("Pairwise inversions (out of 420)")
    axes[0].set_title("Pairwise Ranking Inversions")
    for i, s in enumerate(summaries):
        axes[0].text(i, s["pairwise_inversions"] + 1.5, str(s["pairwise_inversions"]), ha="center", fontsize=7.0)

    axes[1].bar(xs, [s["tie_compatible_full"] for s in summaries], color="#00786d", alpha=0.88)
    axes[1].axhline(28, color="#666666", ls="--", lw=0.9)
    axes[1].set_xticks(xs, labels, rotation=32, ha="right")
    axes[1].set_ylim(0, 31)
    axes[1].set_ylabel("Tie-compatible full rankings (out of 28)")
    axes[1].set_title("Full 6-Solver Tie-Compatible Agreement")
    for i, s in enumerate(summaries):
        axes[1].text(i, s["tie_compatible_full"] + 0.5, str(s["tie_compatible_full"]), ha="center", fontsize=7.0)
    fig.tight_layout()
    _save("03_pairwise_and_full_agreement.png")

    return created


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Exp 5A Phase 4 OOF solver ranking evaluation.")
    ap.add_argument("--p3-json", type=Path, default=P3_JSON)
    ap.add_argument("--sa-json", type=Path, default=SA_JSON)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--fig-dir", type=Path, default=FIG_DIR)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)

    p3 = json.loads(args.p3_json.read_text(encoding="utf-8"))
    sa = json.loads(args.sa_json.read_text(encoding="utf-8"))
    records = p3["records"]
    assert len(records) == 168

    lin_by = {m["spec"]: m for m in sa["linear_models"]}
    log_by = {m["spec"]: m for m in sa["log_models"]}

    candidates: list[tuple[str, str, list[float]]] = [
        ("min_reported_nfe", "Min NFE", [float(r["reported_nfev"]) for r in records]),
    ]
    short = {"A_nfe": "A", "B_nfe_njev_nlu": "B", "C_nfe_plus_fam": "C", "D_nfe_x_fam": "D", "E_nfe_x_fam_plus_njev_nlu": "E"}
    for sp in CORE_SPECS:
        candidates.append((f"lin_{sp}", f"Lin {short[sp]}", lin_by[sp]["oof_preds_ms"]))
    for sp in CORE_SPECS:
        candidates.append((f"log_{sp}", f"Log {short[sp]}", log_by[sp]["oof_preds_ms"]))

    summaries: list[dict[str, Any]] = []
    all_groups: list[dict[str, Any]] = []
    for mid, lbl, scs in candidates:
        sm, pg = evaluate_score_vector(records, scs, mid, lbl)
        summaries.append(sm)
        all_groups.extend(pg)

    # Investigate 5A-I primary mu=10 for Log D & Log E explicitly
    diag_mu10 = []
    for sp in ("D_nfe_x_fam", "E_nfe_x_fam_plus_njev_nlu"):
        rows = []
        for r, pred in zip(records, log_by[sp]["oof_preds_ms"]):
            if r["study"] == "5A-I" and r["tol_tier"] == "primary" and int(r["mu"]) == 10:
                rows.append({
                    "solver_key": r["solver_key"],
                    "actual_ms": float(r["runtime_ms_median"]),
                    "oof_pred_ms": float(pred),
                    "reported_nfev": int(r["reported_nfev"]),
                    "njev": int(r["njev"]),
                    "nlu": int(r["nlu"]),
                })
        rows.sort(key=lambda x: x["oof_pred_ms"])
        diag_mu10.append({"model": f"log_{sp}", "rows_sorted_by_pred": rows})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Per-configuration OOF predictions CSV with fold assignments (held-out mu)
    oof_csv = args.out_dir / "exp5a_phase4_oof_predictions.csv"
    oof_cols = ["config_id", "study", "tol_tier", "mu", "fold_held_out_mu", "solver_key", "actual_ms", "reported_nfev"] + [f"oof_{mid}" for mid, _, _ in candidates[1:]]
    with oof_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=oof_cols)
        w.writeheader()
        for i, r in enumerate(records):
            row = {
                "config_id": r["config_id"],
                "study": r["study"],
                "tol_tier": r["tol_tier"],
                "mu": int(r["mu"]),
                "fold_held_out_mu": int(r["mu"]),
                "solver_key": r["solver_key"],
                "actual_ms": float(r["runtime_ms_median"]),
                "reported_nfev": int(r["reported_nfev"]),
            }
            for mid, _, scs in candidates[1:]:
                row[f"oof_{mid}"] = scs[i]
            w.writerow(row)

    # Per-group ranking CSV
    grp_csv = args.out_dir / "exp5a_phase4_ranking_groups.csv"
    grp_fields = [k for k in all_groups[0].keys() if k not in ("fastest_solvers", "pred_min_set")] + ["fastest_solvers", "pred_min_set"]
    with grp_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=grp_fields)
        w.writeheader()
        for g in all_groups:
            out_g = dict(g)
            out_g["fastest_solvers"] = ";".join(g["fastest_solvers"])
            out_g["pred_min_set"] = ";".join(g["pred_min_set"])
            w.writerow(out_g)

    out_json = args.out_dir / "exp5a_phase4_ranking_summary.json"
    out_json.write_text(json.dumps({
        "schema_version": "exp5a_phase4_ranking_v1",
        "tie_abs_tol": TIE_ABS_TOL,
        "summaries": summaries,
        "diag_5ai_primary_mu10_log_D_E": diag_mu10,
        "per_group": all_groups,
    }, indent=2) + "\n", encoding="utf-8")

    figs = [] if args.no_plots else make_plots(args.fig_dir, summaries)
    print(f"Saved ranking summary, OOF predictions ({len(records)} rows), group results ({len(all_groups)} rows), and {len(figs)} PNGs.")
    print(f"{'Model':12s} {'Uniq':>5s} {'InSet':>5s} {'Ties':>5s} {'TC':>4s} {'Inv':>4s} {'OptMax':>8s} {'PessMax':>8s} {'ExpMean':>8s} {'ExpMed':>8s}")
    for s in summaries:
        print(f"{s['model_label']:12s} {s['unique_correct']:2d}/28 {s['fastest_in_set']:2d}/28 {s['pred_tie_groups']:2d}/28 {s['tie_compatible_full']:2d}/28 {s['pairwise_inversions']:4d} {s['opt_penalty_max_pct']:7.2f}% {s['pess_penalty_max_pct']:7.2f}% {s['exp_penalty_mean_pct']:7.2f}% {s['exp_penalty_median_pct']:7.2f}%")
    print("\n=== 5A-I PRIMARY mu=10 DIAGNOSTIC (Log D & Log E) ===")
    for dm in diag_mu10:
        print(f"-- {dm['model']} --")
        for row in dm["rows_sorted_by_pred"]:
            print(f"  {row['solver_key']:10s} pred={row['oof_pred_ms']:6.3f}ms actual={row['actual_ms']:6.3f}ms nfe={row['reported_nfev']:4d} njev={row['njev']:3d} nlu={row['nlu']:3d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
