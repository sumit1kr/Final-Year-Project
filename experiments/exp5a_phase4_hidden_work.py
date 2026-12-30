"""Experiment 5A Phase 4: Hidden Computational Work and Runtime Association Analysis.

READ-ONLY analysis of published Phase 3 evidence:
  experiments/logs/exp5a/phase3_full/exp5a_full_168_results.json

Executes ZERO scientific integrations, benchmarks, training, or calibration sweeps.
All correlations, bootstrap intervals, and exploratory regressions are strictly
descriptive (configs are repeated measures on the same analytical system, not
independent random samples).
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
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSON = ROOT / "experiments" / "logs" / "exp5a" / "phase3_full" / "exp5a_full_168_results.json"
DEFAULT_OUT_DIR = ROOT / "experiments" / "logs" / "exp5a" / "phase4_hidden_work"
DEFAULT_FIG_DIR = ROOT / "docs" / "figures" / "exp5a_phase4_hidden_work"

MU_VALUES = (1, 2, 5, 10, 25, 50, 100)
BOOT_SEED = 42
BOOT_B = 2000


def q_lin(vals: list[float], p: float) -> float:
    s = sorted(vals)
    idx = p * (len(s) - 1)
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    return float(s[lo]) if lo == hi else float(s[lo] + (idx - lo) * (s[hi] - s[lo]))


def paired_bootstrap_ci(diffs: list[float], seed: int = BOOT_SEED, b_reps: int = BOOT_B) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(diffs, dtype=np.float64)
    idx = rng.integers(0, len(arr), size=(b_reps, len(arr)))
    meds = np.median(arr[idx], axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def cliffs_delta_paired(fd_vals: list[float], ana_vals: list[float]) -> float:
    """Simple descriptive sign-based paired dominance in [-1, 1]: P(FD > ana) - P(FD < ana)."""
    n = len(fd_vals)
    gt = sum(1 for a, b in zip(fd_vals, ana_vals) if a > b)
    lt = sum(1 for a, b in zip(fd_vals, ana_vals) if a < b)
    return float((gt - lt) / n) if n else 0.0


def build_pairs(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key = {(r["study"], r["tol_tier"], int(r["mu"]), r["solver_key"]): r for r in records}
    pairs: list[dict[str, Any]] = []
    for study in ("5A-I", "5A-II"):
        for tier in ("primary", "secondary"):
            for mu in MU_VALUES:
                for fam in ("Radau", "BDF"):
                    ana = by_key[(study, tier, mu, f"{fam}_ana")]
                    fd = by_key[(study, tier, mu, f"{fam}_fd")]
                    raw_ana = ana["raw_runtimes_ms"]
                    raw_fd = fd["raw_runtimes_ms"]
                    assert len(raw_ana) == 15 and len(raw_fd) == 15
                    pdiffs = [float(b - a) for a, b in zip(raw_ana, raw_fd)]
                    p_med = float(statistics.median(pdiffs))
                    p_mean = float(statistics.mean(pdiffs))
                    p_iqr = float(q_lin(pdiffs, 0.75) - q_lin(pdiffs, 0.25))
                    ci_lo, ci_hi = paired_bootstrap_ci(pdiffs)
                    # Note: derive deterministic seed offset per pair for full reproducibility
                    rounds_fd_slower = sum(1 for d in pdiffs if d > 0)
                    ci_strictly_pos = bool(ci_lo > 0)
                    ci_strictly_neg = bool(ci_hi < 0)

                    med_ana = float(ana["runtime_ms_median"])
                    med_fd = float(fd["runtime_ms_median"])
                    d_med = med_fd - med_ana
                    rel_rt_pct = 100.0 * d_med / med_ana

                    d_nfe = int(fd["reported_nfev"] - ana["reported_nfev"])
                    d_act = int(fd["actual_state_vectors_evaluated"] - ana["actual_state_vectors_evaluated"])
                    d_njev = int(fd["njev"] - ana["njev"])
                    d_nlu = int(fd["nlu"] - ana["nlu"])
                    d_steps = int(fd["accepted_steps"] - ana["accepted_steps"])
                    hidden_fd = int(fd["hidden_fd_evals"])
                    hidden_ana = int(ana["hidden_fd_evals"])
                    assert hidden_ana == 0, f"Unexpected hidden evals in ana variant: {ana['config_id']}"
                    hidden_pct = 100.0 * hidden_fd / int(fd["actual_state_vectors_evaluated"])

                    equal_all_4 = (d_nfe == 0 and d_njev == 0 and d_nlu == 0 and d_steps == 0)
                    high_iqr_any = bool(ana["high_variability_flag"] or fd["high_variability_flag"])
                    acc_ana = float(ana["num_rel_l2"])
                    acc_fd = float(fd["num_rel_l2"])

                    pairs.append({
                        "pair_id": f"{study}_{tier}_mu{mu}_{fam}",
                        "study": study,
                        "tol_tier": tier,
                        "mu": int(mu),
                        "solver_family": fam,
                        "ana_config_id": ana["config_id"],
                        "fd_config_id": fd["config_id"],
                        "ana_reported_nfev": int(ana["reported_nfev"]),
                        "fd_reported_nfev": int(fd["reported_nfev"]),
                        "delta_reported_nfev": d_nfe,
                        "ana_actual_state_vecs": int(ana["actual_state_vectors_evaluated"]),
                        "fd_actual_state_vecs": int(fd["actual_state_vectors_evaluated"]),
                        "delta_actual_state_vecs": d_act,
                        "hidden_fd_evals": hidden_fd,
                        "hidden_fd_pct": hidden_pct,
                        "ana_njev": int(ana["njev"]),
                        "fd_njev": int(fd["njev"]),
                        "delta_njev": d_njev,
                        "ana_nlu": int(ana["nlu"]),
                        "fd_nlu": int(fd["nlu"]),
                        "delta_nlu": d_nlu,
                        "ana_accepted_steps": int(ana["accepted_steps"]),
                        "fd_accepted_steps": int(fd["accepted_steps"]),
                        "delta_accepted_steps": d_steps,
                        "equal_all_4_counters": equal_all_4,
                        "ana_runtime_ms_median": med_ana,
                        "fd_runtime_ms_median": med_fd,
                        "delta_runtime_ms_median": d_med,
                        "rel_runtime_pct": rel_rt_pct,
                        "paired_diff_ms_median": p_med,
                        "paired_diff_ms_mean": p_mean,
                        "paired_diff_ms_iqr": p_iqr,
                        "boot_ci95_lo_ms": ci_lo,
                        "boot_ci95_hi_ms": ci_hi,
                        "ci_strictly_pos": ci_strictly_pos,
                        "ci_strictly_neg": ci_strictly_neg,
                        "rounds_fd_slower": rounds_fd_slower,
                        "fd_slower_median": bool(med_fd > med_ana),
                        "paired_sign_effect": cliffs_delta_paired(raw_fd, raw_ana),
                        "ana_num_rel_l2": acc_ana,
                        "fd_num_rel_l2": acc_fd,
                        "delta_num_rel_l2": acc_fd - acc_ana,
                        "abs_delta_num_rel_l2": abs(acc_fd - acc_ana),
                        "rel_num_l2_pct_diff": (100.0 * (acc_fd - acc_ana) / acc_ana) if acc_ana > 0 else 0.0,
                        "high_iqr_any": high_iqr_any,
                        "ana_iqr_pct": float(ana["runtime_iqr_pct"]),
                        "fd_iqr_pct": float(fd["runtime_iqr_pct"]),
                    })
    return pairs


def summarize_subset(name: str, sub: list[dict[str, Any]]) -> dict[str, Any]:
    if not sub:
        return {"name": name, "n_pairs": 0}
    d_rts = [p["delta_runtime_ms_median"] for p in sub]
    r_rts = [p["rel_runtime_pct"] for p in sub]
    h_abs = [p["hidden_fd_evals"] for p in sub]
    h_pct = [p["hidden_fd_pct"] for p in sub]
    d_nfe = [p["delta_reported_nfev"] for p in sub]
    n = len(sub)
    out: dict[str, Any] = {
        "name": name,
        "n_pairs": n,
        "fd_slower_count": sum(1 for p in sub if p["fd_slower_median"]),
        "fd_faster_count": sum(1 for p in sub if not p["fd_slower_median"]),
        "equal_all_4_count": sum(1 for p in sub if p["equal_all_4_counters"]),
        "ci_strictly_pos_count": sum(1 for p in sub if p["ci_strictly_pos"]),
        "ci_strictly_neg_count": sum(1 for p in sub if p["ci_strictly_neg"]),
        "ci_includes_zero_count": sum(1 for p in sub if not p["ci_strictly_pos"] and not p["ci_strictly_neg"]),
        "median_delta_rt_ms": float(statistics.median(d_rts)),
        "iqr_delta_rt_ms": float(q_lin(d_rts, 0.75) - q_lin(d_rts, 0.25)),
        "min_delta_rt_ms": float(min(d_rts)),
        "max_delta_rt_ms": float(max(d_rts)),
        "median_rel_rt_pct": float(statistics.median(r_rts)),
        "iqr_rel_rt_pct": float(q_lin(r_rts, 0.75) - q_lin(r_rts, 0.25)),
        "min_rel_rt_pct": float(min(r_rts)),
        "max_rel_rt_pct": float(max(r_rts)),
        "median_hidden_evals": float(statistics.median(h_abs)),
        "max_hidden_evals": int(max(h_abs)),
        "median_hidden_pct": float(statistics.median(h_pct)),
        "max_hidden_pct": float(max(h_pct)),
        "median_delta_nfev": float(statistics.median(d_nfe)),
    }
    if n >= 3 and len(set(h_abs)) > 1 and len(set(d_rts)) > 1:
        def _corr(x: list[float], y: list[float]) -> dict[str, float]:
            pr, pp = pearsonr(x, y)
            sr, sp = spearmanr(x, y)
            return {"pearson_r": float(pr), "pearson_p_descriptive": float(pp), "spearman_rho": float(sr), "spearman_p_descriptive": float(sp)}
        out["corr_hidden_abs_vs_delta_rt_ms"] = _corr(h_abs, d_rts)
        out["corr_hidden_abs_vs_rel_rt_pct"] = _corr(h_abs, r_rts)
        out["corr_hidden_pct_vs_delta_rt_ms"] = _corr(h_pct, d_rts)
        out["corr_hidden_pct_vs_rel_rt_pct"] = _corr(h_pct, r_rts)
    return out


def ols_fit_and_lomo(records: list[dict[str, Any]], label: str, features: list[str], log_space: bool = False) -> dict[str, Any]:
    """Exploratory OLS in-sample fit + descriptive leave-one-mu-out (LOMO) diagnostic."""
    X_raw = np.array([[float(r[f]) for f in features] for r in records], dtype=np.float64)
    y_raw = np.array([float(r["runtime_ms_median"]) for r in records], dtype=np.float64)
    mus = np.array([int(r["mu"]) for r in records], dtype=np.int64)

    X = np.log1p(X_raw) if log_space else X_raw
    y = np.log(y_raw) if log_space else y_raw
    Xd = np.column_stack([np.ones(len(y)), X])

    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    yhat = Xd @ beta
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2_in = 1.0 - ss_res / ss_tot

    if log_space:
        pred_ms = np.exp(yhat)
    else:
        pred_ms = yhat
    mape_in = float(np.mean(np.abs(pred_ms - y_raw) / y_raw) * 100.0)
    medape_in = float(np.median(np.abs(pred_ms - y_raw) / y_raw) * 100.0)
    rmse_in_ms = float(np.sqrt(np.mean((pred_ms - y_raw) ** 2)))

    # Leave-one-mu-out (LOMO) exploratory diagnostic
    lomo_preds = np.zeros_like(y_raw)
    for mu in MU_VALUES:
        tr = mus != mu
        te = mus == mu
        b_tr, *_ = np.linalg.lstsq(Xd[tr], y[tr], rcond=None)
        yh_te = Xd[te] @ b_tr
        lomo_preds[te] = np.exp(yh_te) if log_space else yh_te
    lomo_mape = float(np.mean(np.abs(lomo_preds - y_raw) / y_raw) * 100.0)
    lomo_medape = float(np.median(np.abs(lomo_preds - y_raw) / y_raw) * 100.0)
    lomo_rmse_ms = float(np.sqrt(np.mean((lomo_preds - y_raw) ** 2)))
    lomo_r2_y = 1.0 - float(np.sum((y - (np.log(np.maximum(lomo_preds, 1e-12)) if log_space else lomo_preds)) ** 2)) / ss_tot

    return {
        "label": label,
        "features": features,
        "log_space": log_space,
        "n_configs": len(records),
        "in_sample_r2": r2_in,
        "in_sample_rmse_ms": rmse_in_ms,
        "in_sample_mape_pct": mape_in,
        "in_sample_medape_pct": medape_in,
        "lomo_r2_on_target_scale": lomo_r2_y,
        "lomo_rmse_ms": lomo_rmse_ms,
        "lomo_mape_pct": lomo_mape,
        "lomo_medape_pct": lomo_medape,
        "coefficients": {"intercept": float(beta[0]), **{f: float(c) for f, c in zip(features, beta[1:])}},
        "note": "Exploratory descriptive fit only; repeated measures on one system, not predictive validation.",
    }


def make_plots(fig_dir: Path, pairs: list[dict[str, Any]]) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 180,
        "font.size": 8.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    fam_color = {"Radau": "#265ba5", "BDF": "#00786d"}
    study_marker = {"5A-I": "o", "5A-II": "^"}
    created: list[str] = []

    def _save(name: str) -> None:
        plt.savefig(fig_dir / name, facecolor="white", bbox_inches="tight")
        plt.close()
        created.append(name)

    # 1. Analytical vs FD median runtime (log-log)
    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    lo = min(min(p["ana_runtime_ms_median"], p["fd_runtime_ms_median"]) for p in pairs) * 0.85
    hi = max(max(p["ana_runtime_ms_median"], p["fd_runtime_ms_median"]) for p in pairs) * 1.15
    ax.plot([lo, hi], [lo, hi], "--", color="#555555", lw=1.2, label="Identity (FD = Analytical)")
    for fam in ("Radau", "BDF"):
        for st in ("5A-I", "5A-II"):
            sub = [p for p in pairs if p["solver_family"] == fam and p["study"] == st]
            ax.scatter(
                [p["ana_runtime_ms_median"] for p in sub],
                [p["fd_runtime_ms_median"] for p in sub],
                c=fam_color[fam],
                marker=study_marker[st],
                s=46,
                alpha=0.88,
                edgecolor="white",
                linewidth=0.5,
                label=f"{fam} · {st}",
            )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Analytical Jacobian median runtime (ms)")
    ax.set_ylabel("Finite-difference Jacobian median runtime (ms)")
    ax.set_title("Exp 5A Phase 4: Analytical vs FD Median Runtime (56 Pairs)", fontweight="bold")
    ax.legend(frameon=True, fontsize=7.6)
    _save("01_ana_vs_fd_runtime.png")

    # 2. Hidden evaluations (abs & %) vs stiffness mu
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.2), sharex=True)
    for col, (st, tr) in enumerate([("5A-I", "primary"), ("5A-I", "secondary"), ("5A-II", "primary"), ("5A-II", "secondary")]):
        r, c = divmod(col, 2)
        ax = axes[r, c]
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        for fam in ("Radau", "BDF"):
            sub = sorted([p for p in pairs if p["study"] == st and p["tol_tier"] == tr and p["solver_family"] == fam], key=lambda x: x["mu"])
            xs = [p["mu"] for p in sub]
            ax.plot(xs, [p["hidden_fd_evals"] for p in sub], "o-", color=fam_color[fam], lw=1.6, label=f"{fam} abs")
            ax2.plot(xs, [p["hidden_fd_pct"] for p in sub], "--s", color=fam_color[fam], lw=1.1, alpha=0.65, ms=4, label=f"{fam} %")
        ax.set_xscale("log")
        ax.set_xticks(MU_VALUES, [str(m) for m in MU_VALUES])
        ax.set_title(f"{st} · {tr}")
        if c == 0:
            ax.set_ylabel("Hidden FD evaluations (count)")
        if c == 1:
            ax2.set_ylabel("Hidden FD % of actual vecs")
        if r == 1:
            ax.set_xlabel("Stiffness parameter μ (log scale)")
        if col == 0:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, fontsize=6.8, frameon=True, loc="upper left")
    fig.suptitle("Hidden Finite-Difference Evaluations vs Stiffness μ", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save("02_hidden_evals_vs_stiffness.png")

    # 3. Hidden FD % vs runtime difference (abs ms & relative %)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7))
    for fam in ("Radau", "BDF"):
        sub_eq = [p for p in pairs if p["solver_family"] == fam and p["equal_all_4_counters"]]
        sub_ne = [p for p in pairs if p["solver_family"] == fam and not p["equal_all_4_counters"]]
        axes[0].scatter([p["hidden_fd_pct"] for p in sub_eq], [p["delta_runtime_ms_median"] for p in sub_eq],
                        c=fam_color[fam], marker="o", s=50, edgecolor="black", lw=0.6, label=f"{fam} (equal-4)")
        axes[0].scatter([p["hidden_fd_pct"] for p in sub_ne], [p["delta_runtime_ms_median"] for p in sub_ne],
                        c=fam_color[fam], marker="x", s=46, lw=1.2, label=f"{fam} (diff counters)")
        axes[1].scatter([p["hidden_fd_pct"] for p in sub_eq], [p["rel_runtime_pct"] for p in sub_eq],
                        c=fam_color[fam], marker="o", s=50, edgecolor="black", lw=0.6, label=f"{fam} (equal-4)")
        axes[1].scatter([p["hidden_fd_pct"] for p in sub_ne], [p["rel_runtime_pct"] for p in sub_ne],
                        c=fam_color[fam], marker="x", s=46, lw=1.2, label=f"{fam} (diff counters)")
    for ax in axes:
        ax.axhline(0.0, color="#444444", lw=1.0, ls="--")
        ax.set_xlabel("Hidden FD evaluations (% of actual state vectors)")
        ax.legend(fontsize=7.2, frameon=True)
    axes[0].set_ylabel("Median runtime diff: FD − Analytical (ms)")
    axes[0].set_title("Absolute Runtime Difference vs Hidden FD %")
    axes[1].set_ylabel("Relative runtime diff: (FD − Ana) / Ana (%)")
    axes[1].set_title("Relative Runtime Difference vs Hidden FD %")
    fig.suptitle("Descriptive Association: Hidden FD % vs Runtime Difference (Not Causal)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save("03_hidden_pct_vs_runtime_diff.png")

    # 4. Equal-counter paired comparisons (32 pairs)
    eq_pairs = sorted([p for p in pairs if p["equal_all_4_counters"]], key=lambda x: (x["paired_diff_ms_median"]))
    fig, ax = plt.subplots(figsize=(9.2, 8.2))
    ys = np.arange(len(eq_pairs))
    for i, p in enumerate(eq_pairs):
        col = "#b54322" if p["ci_strictly_pos"] else ("#2b6cb0" if p["ci_strictly_neg"] else "#666666")
        ax.plot([p["boot_ci95_lo_ms"], p["boot_ci95_hi_ms"]], [i, i], color=col, lw=1.8)
        mk = "s" if p["high_iqr_any"] else "o"
        ax.scatter(p["paired_diff_ms_median"], i, color=col, marker=mk, s=30, zorder=3)
    ax.axvline(0.0, color="black", lw=1.0, ls="--")
    ax.set_yticks(ys, [p["pair_id"].replace("_", " ") for p in eq_pairs], fontsize=7.0)
    ax.set_xlabel("Paired runtime diff: FD − Analytical (ms, median & descriptive boot 95% CI)")
    ax.set_title(f"Equal-Counter Pairs ({len(eq_pairs)} Pairs: Identical NFE, njev, nlu & Steps)", fontweight="bold")
    fig.tight_layout()
    _save("04_equal_counter_paired_comparisons.png")

    # 5. All 56 pairs with descriptive bootstrap 95% CIs
    ordered = sorted(pairs, key=lambda x: (x["solver_family"], x["study"], x["tol_tier"], x["mu"]))
    fig, ax = plt.subplots(figsize=(9.6, 11.4))
    ys = np.arange(len(ordered))
    for i, p in enumerate(ordered):
        col = fam_color[p["solver_family"]]
        if p["high_iqr_any"]:
            col = "#d97706"
        ax.plot([p["boot_ci95_lo_ms"], p["boot_ci95_hi_ms"]], [i, i], color=col, lw=1.4, alpha=0.85)
        ax.scatter(p["paired_diff_ms_median"], i, color=col, marker=("s" if p["equal_all_4_counters"] else "o"), s=22, zorder=3)
    ax.axvline(0.0, color="black", lw=1.0, ls="--")
    ax.set_yticks(ys, [p["pair_id"].replace("_", " ") + (" *" if p["high_iqr_any"] else "") for p in ordered], fontsize=6.4)
    ax.set_xlabel("Paired round-by-round diff: FD − Analytical (ms, median & boot 95% CI)")
    ax.set_title("All 56 Matched Pairs: FD − Analytical Runtime Differences\n(Square = equal 4 counters, * = high-IQR pair, amber = high-IQR)", fontweight="bold")
    fig.tight_layout()
    _save("05_runtime_diff_with_uncertainty.png")

    # 6. Accuracy differences between analytical & FD variants
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6))
    for fam in ("Radau", "BDF"):
        sub = [p for p in pairs if p["solver_family"] == fam]
        axes[0].scatter([p["ana_num_rel_l2"] for p in sub], [p["fd_num_rel_l2"] for p in sub],
                        c=fam_color[fam], s=42, alpha=0.85, label=fam)
        axes[1].scatter([p["mu"] for p in sub], [max(p["abs_delta_num_rel_l2"], 1e-16) for p in sub],
                        c=fam_color[fam], s=42, alpha=0.85, label=fam)
    acc_lo = min(min(p["ana_num_rel_l2"], p["fd_num_rel_l2"]) for p in pairs) * 0.5
    acc_hi = max(max(p["ana_num_rel_l2"], p["fd_num_rel_l2"]) for p in pairs) * 2.0
    axes[0].plot([acc_lo, acc_hi], [acc_lo, acc_hi], "--", color="#555555", lw=1.0)
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel("Analytical num_rel_l2"); axes[0].set_ylabel("FD num_rel_l2")
    axes[0].set_title("Analytical vs FD Numerical Relative L2 Error")
    axes[0].legend(frameon=True)

    axes[1].set_xscale("log"); axes[1].set_yscale("log")
    axes[1].set_xticks(MU_VALUES, [str(m) for m in MU_VALUES])
    axes[1].set_xlabel("Stiffness parameter μ (log scale)")
    axes[1].set_ylabel("|FD num_rel_l2 − Ana num_rel_l2| (log scale)")
    axes[1].set_title("Absolute Numerical Error Discrepancy vs μ")
    axes[1].legend(frameon=True)
    fig.suptitle("Numerical Accuracy Comparison: Analytical vs FD Jacobian Variants", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save("06_accuracy_diff_ana_vs_fd.png")

    return created


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Exp 5A Phase 4 read-only hidden computational work analysis.")
    ap.add_argument("--input-json", type=Path, default=DEFAULT_JSON)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)

    data = json.loads(args.input_json.read_text(encoding="utf-8"))
    records = data["records"]
    assert len(records) == 168

    pairs = build_pairs(records)
    assert len(pairs) == 56

    eq_pairs = [p for p in pairs if p["equal_all_4_counters"]]
    ne_pairs = [p for p in pairs if not p["equal_all_4_counters"]]
    no_hi_iqr = [p for p in pairs if not p["high_iqr_any"]]
    eq_no_hi = [p for p in eq_pairs if not p["high_iqr_any"]]

    prelim_check = {
        "total_pairs": len(pairs),
        "fd_slower_all": sum(1 for p in pairs if p["fd_slower_median"]),
        "equal_all_4_pairs": len(eq_pairs),
        "fd_slower_equal_all_4": sum(1 for p in eq_pairs if p["fd_slower_median"]),
        "preliminary_matches": {
            "total_56": len(pairs) == 56,
            "fd_slower_50_of_56": sum(1 for p in pairs if p["fd_slower_median"]) == 50,
            "equal_all_4_32": len(eq_pairs) == 32,
            "fd_slower_equal_all_4_28_of_32": sum(1 for p in eq_pairs if p["fd_slower_median"]) == 28,
        },
        "equal_nfe_only_count": sum(1 for p in pairs if p["delta_reported_nfev"] == 0),
        "equal_nfe_njev_nlu_count": sum(1 for p in pairs if p["delta_reported_nfev"] == 0 and p["delta_njev"] == 0 and p["delta_nlu"] == 0),
        "fd_faster_pairs": [
            {
                "pair_id": p["pair_id"],
                "equal_all_4": p["equal_all_4_counters"],
                "delta_nfev": p["delta_reported_nfev"],
                "delta_njev": p["delta_njev"],
                "delta_nlu": p["delta_nlu"],
                "delta_steps": p["delta_accepted_steps"],
                "delta_rt_ms": round(p["delta_runtime_ms_median"], 4),
                "rel_rt_pct": round(p["rel_runtime_pct"], 2),
                "ci_95": [round(p["boot_ci95_lo_ms"], 4), round(p["boot_ci95_hi_ms"], 4)],
            }
            for p in pairs if not p["fd_slower_median"]
        ],
    }

    stratified = {
        "all_56": summarize_subset("All 56 pairs", pairs),
        "all_excl_high_iqr": summarize_subset("All excl. high-IQR", no_hi_iqr),
        "equal_all_4": summarize_subset("Equal all 4 counters", eq_pairs),
        "equal_all_4_excl_high_iqr": summarize_subset("Equal all 4 excl. high-IQR", eq_no_hi),
        "non_equal_counters": summarize_subset("Differing counters", ne_pairs),
        "Radau": summarize_subset("Radau only", [p for p in pairs if p["solver_family"] == "Radau"]),
        "BDF": summarize_subset("BDF only", [p for p in pairs if p["solver_family"] == "BDF"]),
        "5A-I": summarize_subset("5A-I fixed horizon", [p for p in pairs if p["study"] == "5A-I"]),
        "5A-II": summarize_subset("5A-II two-cycle", [p for p in pairs if p["study"] == "5A-II"]),
        "primary": summarize_subset("Primary tol (1e-5/1e-7)", [p for p in pairs if p["tol_tier"] == "primary"]),
        "secondary": summarize_subset("Secondary tol (1e-7/1e-9)", [p for p in pairs if p["tol_tier"] == "secondary"]),
        "Radau_equal_all_4": summarize_subset("Radau equal-4", [p for p in eq_pairs if p["solver_family"] == "Radau"]),
        "BDF_equal_all_4": summarize_subset("BDF equal-4", [p for p in eq_pairs if p["solver_family"] == "BDF"]),
    }

    implicit_recs = [r for r in records if r["solver_key"] in ("Radau_ana", "Radau_fd", "BDF_ana", "BDF_fd")]
    proxy_models = {
        "implicit_112_linear": [
            ols_fit_and_lomo(implicit_recs, "reported_nfev", ["reported_nfev"], log_space=False),
            ols_fit_and_lomo(implicit_recs, "actual_state_vecs", ["actual_state_vectors_evaluated"], log_space=False),
            ols_fit_and_lomo(implicit_recs, "reported_nfev + njev + nlu", ["reported_nfev", "njev", "nlu"], log_space=False),
        ],
        "implicit_112_log1p": [
            ols_fit_and_lomo(implicit_recs, "log1p(reported_nfev)", ["reported_nfev"], log_space=True),
            ols_fit_and_lomo(implicit_recs, "log1p(actual_state_vecs)", ["actual_state_vectors_evaluated"], log_space=True),
            ols_fit_and_lomo(implicit_recs, "log1p(reported_nfev + njev + nlu)", ["reported_nfev", "njev", "nlu"], log_space=True),
        ],
        "all_168_linear": [
            ols_fit_and_lomo(records, "reported_nfev", ["reported_nfev"], log_space=False),
            ols_fit_and_lomo(records, "actual_state_vecs", ["actual_state_vectors_evaluated"], log_space=False),
            ols_fit_and_lomo(records, "reported_nfev + njev + nlu", ["reported_nfev", "njev", "nlu"], log_space=False),
        ],
        "all_168_log1p": [
            ols_fit_and_lomo(records, "log1p(reported_nfev)", ["reported_nfev"], log_space=True),
            ols_fit_and_lomo(records, "log1p(actual_state_vecs)", ["actual_state_vectors_evaluated"], log_space=True),
            ols_fit_and_lomo(records, "log1p(reported_nfev + njev + nlu)", ["reported_nfev", "njev", "nlu"], log_space=True),
        ],
    }

    # Max accuracy discrepancies
    acc_sorted = sorted(pairs, key=lambda p: p["abs_delta_num_rel_l2"], reverse=True)
    top_acc_diffs = [
        {
            "pair_id": p["pair_id"],
            "ana_num_rel_l2": p["ana_num_rel_l2"],
            "fd_num_rel_l2": p["fd_num_rel_l2"],
            "abs_delta_num_rel_l2": p["abs_delta_num_rel_l2"],
            "rel_num_l2_pct_diff": p["rel_num_l2_pct_diff"],
        }
        for p in acc_sorted[:8]
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "exp5a_phase4_pairs.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0].keys()))
        w.writeheader()
        w.writerows(pairs)

    summary = {
        "schema_version": "exp5a_phase4_hidden_work_v1",
        "source_json": str(args.input_json.relative_to(ROOT).as_posix()) if args.input_json.is_relative_to(ROOT) else str(args.input_json),
        "bootstrap_seed": BOOT_SEED,
        "bootstrap_reps": BOOT_B,
        "preliminary_verification": prelim_check,
        "stratified_analysis": stratified,
        "exploratory_proxy_models": proxy_models,
        "top_accuracy_discrepancies": top_acc_diffs,
        "pairs": pairs,
    }
    json_path = args.out_dir / "exp5a_phase4_analysis.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    figs = [] if args.no_plots else make_plots(args.fig_dir, pairs)
    print(json.dumps({
        "preliminary_verification": prelim_check,
        "all_56_summary": stratified["all_56"],
        "equal_all_4_summary": stratified["equal_all_4"],
        "all_excl_high_iqr": stratified["all_excl_high_iqr"],
        "equal_all_4_excl_high_iqr": stratified["equal_all_4_excl_high_iqr"],
        "figures_generated": figs,
        "csv_path": str(csv_path),
        "json_path": str(json_path),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
