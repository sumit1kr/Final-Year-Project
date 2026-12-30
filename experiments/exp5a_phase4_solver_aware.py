"""Experiment 5A Phase 4 (Extension): Solver-Aware Cost-Proxy Comparison.

READ-ONLY analysis of published Phase 3 evidence:
  experiments/logs/exp5a/phase3_full/exp5a_full_168_results.json

Tests whether njev and nlu add meaningful incremental information AFTER
accounting for solver family identity and solver-specific NFE slopes.
Executes ZERO new integrations, benchmarks, training, or calibration sweeps.
All models are post-hoc exploratory analyses on repeated measures of one
analytical system and one CPU.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSON = ROOT / "experiments" / "logs" / "exp5a" / "phase3_full" / "exp5a_full_168_results.json"
DEFAULT_OUT_DIR = ROOT / "experiments" / "logs" / "exp5a" / "phase4_solver_aware"
DEFAULT_FIG_DIR = ROOT / "docs" / "figures" / "exp5a_phase4_solver_aware"

FAMILIES = ("RK45", "DOP853", "Radau", "BDF")
MU_VALUES = (1, 2, 5, 10, 25, 50, 100)


def solver_family(solver_key: str) -> str:
    if solver_key.startswith("Radau"):
        return "Radau"
    if solver_key.startswith("BDF"):
        return "BDF"
    return solver_key


VALID_JAC_MODES = ("none", "analytical", "finite_diff")


def encode_fd_indicator(records: list[dict[str, Any]]) -> np.ndarray:
    """Encode finite-difference Jacobian indicator with strict category validation."""
    vals: list[float] = []
    for r in records:
        jm = r.get("jac_mode")
        if jm not in VALID_JAC_MODES:
            raise ValueError(f"Unsupported jac_mode {jm!r} for {r.get('config_id')}; expected one of {VALID_JAC_MODES}")
        vals.append(1.0 if jm == "finite_diff" else 0.0)
    return np.array(vals, dtype=np.float64)


def sanitize_json(obj: Any) -> Any:
    """Recursively convert non-finite floats (NaN/Inf/-Inf) to JSON null (None)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(v) for v in obj]
    return obj


def build_design(records: list[dict[str, Any]], spec: str, log_space: bool = False) -> tuple[np.ndarray, list[str]]:
    """Build design matrix X (with explicit intercept column) and feature names.

    Categorical encoding: reference coding with RK45 as reference family
    (intercept + 3 indicators for DOP853, Radau, BDF). For interaction models,
    each family gets its own slope term (no rank deficiency).
    """
    n = len(records)
    fams = [solver_family(r["solver_key"]) for r in records]

    def _x(key: str) -> np.ndarray:
        arr = np.array([float(r[key]) for r in records], dtype=np.float64)
        return np.log1p(arr) if log_space else arr

    nfe = _x("reported_nfev")
    act = _x("actual_state_vectors_evaluated")
    hfd = _x("hidden_fd_evals")
    njev = _x("njev")
    nlu = _x("nlu")
    steps = _x("accepted_steps")
    is_fd = encode_fd_indicator(records)

    cols: list[np.ndarray] = [np.ones(n, dtype=np.float64)]
    names: list[str] = ["intercept"]

    def _add_fam_intercepts() -> None:
        for f in FAMILIES[1:]:
            cols.append(np.array([1.0 if fm == f else 0.0 for fm in fams], dtype=np.float64))
            names.append(f"ind_{f}")

    def _add_fam_slopes(vec: np.ndarray, prefix: str) -> None:
        for f in FAMILIES:
            mask = np.array([1.0 if fm == f else 0.0 for fm in fams], dtype=np.float64)
            cols.append(vec * mask)
            names.append(f"{prefix}_{f}")

    if spec == "A_nfe":
        cols.append(nfe); names.append("nfe")
    elif spec == "B_nfe_njev_nlu":
        cols += [nfe, njev, nlu]; names += ["nfe", "njev", "nlu"]
    elif spec == "C_nfe_plus_fam":
        cols.append(nfe); names.append("nfe")
        _add_fam_intercepts()
    elif spec == "D_nfe_x_fam":
        _add_fam_intercepts()
        _add_fam_slopes(nfe, "nfe")
    elif spec == "E_nfe_x_fam_plus_njev_nlu":
        _add_fam_intercepts()
        _add_fam_slopes(nfe, "nfe")
        cols += [njev, nlu]; names += ["njev", "nlu"]
    elif spec == "F_actual":
        cols.append(act); names.append("actual_vecs")
    elif spec == "G_actual_x_fam":
        _add_fam_intercepts()
        _add_fam_slopes(act, "actual_vecs")
    elif spec == "H_nfe_x_fam_plus_hidden_fd":
        _add_fam_intercepts()
        _add_fam_slopes(nfe, "nfe")
        cols.append(hfd); names.append("hidden_fd")
    elif spec == "I_nfe_x_fam_plus_jac_mode":
        _add_fam_intercepts()
        _add_fam_slopes(nfe, "nfe")
        cols.append(is_fd); names.append("is_fd_jac")
    elif spec == "J_nfe_plus_steps":
        cols += [nfe, steps]; names += ["nfe", "accepted_steps"]
    elif spec == "K_nfe_x_fam_plus_steps":
        _add_fam_intercepts()
        _add_fam_slopes(nfe, "nfe")
        cols.append(steps); names.append("accepted_steps")
    elif spec == "L_nfe_x_fam_plus_njev_nlu_hfd":
        _add_fam_intercepts()
        _add_fam_slopes(nfe, "nfe")
        cols += [njev, nlu, hfd]; names += ["njev", "nlu", "hidden_fd"]
    else:
        raise ValueError(f"Unknown spec: {spec}")

    return np.column_stack(cols), names


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0


def compute_vif(X: np.ndarray, names: list[str]) -> dict[str, float]:
    """Variance Inflation Factor for non-constant columns (diagnostic for multicollinearity)."""
    vifs: dict[str, float] = {}
    for j, name in enumerate(names):
        if name == "intercept":
            continue
        others = [k for k in range(X.shape[1]) if k != j]
        yj = X[:, j]
        Xo = X[:, others]
        if np.std(yj) < 1e-12:
            vifs[name] = float("nan")
            continue
        b, *_ = np.linalg.lstsq(Xo, yj, rcond=None)
        r2 = compute_r2(yj, Xo @ b)
        vifs[name] = float("inf") if r2 >= 1.0 - 1e-12 else float(1.0 / (1.0 - r2))
    return vifs


def evaluate_model(records: list[dict[str, Any]], spec: str, label: str, log_space: bool = False) -> dict[str, Any]:
    """Fit OLS and run Leave-One-Mu-Out (LOMO) validation with pooled OOF metrics.

    For log_space=True: target is log(runtime_ms_median), predictors are log1p(x),
    and inverse transformation is exp(yhat) (naive back-transform, documented explicitly).
    """
    y_ms = np.array([float(r["runtime_ms_median"]) for r in records], dtype=np.float64)
    y_fit = np.log(y_ms) if log_space else y_ms
    mus = np.array([int(r["mu"]) for r in records], dtype=np.int64)
    fams = [solver_family(r["solver_key"]) for r in records]
    X, names = build_design(records, spec, log_space=log_space)
    p = X.shape[1]

    # Full in-sample fit
    beta_full, *_ = np.linalg.lstsq(X, y_fit, rcond=None)
    yhat_in_fit = X @ beta_full
    yhat_in_ms = np.exp(yhat_in_fit) if log_space else yhat_in_fit
    cond_num = float(np.linalg.cond(X))
    rank = int(np.linalg.matrix_rank(X))

    # Leave-One-Mu-Out (LOMO) pooled out-of-fold predictions
    oof_fit = np.zeros_like(y_fit)
    fold_betas: list[np.ndarray] = []
    present_mus = sorted(set(int(m) for m in mus))
    for mu in present_mus:
        tr = mus != mu
        te = mus == mu
        b_tr, *_ = np.linalg.lstsq(X[tr], y_fit[tr], rcond=None)
        oof_fit[te] = X[te] @ b_tr
        fold_betas.append(b_tr)

    oof_ms = np.exp(oof_fit) if log_space else oof_fit
    abs_err = np.abs(oof_ms - y_ms)
    ape = 100.0 * abs_err / y_ms

    # Coefficient stability across LOMO folds
    fb = np.vstack(fold_betas)
    coef_stats = {}
    for j, nm in enumerate(names):
        vals = fb[:, j]
        coef_stats[nm] = {
            "full": float(beta_full[j]),
            "lomo_mean": float(np.mean(vals)),
            "lomo_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "lomo_min": float(np.min(vals)),
            "lomo_max": float(np.max(vals)),
        }

    # Per-mu and per-solver OOF summaries
    per_mu = {}
    for mu in present_mus:
        m = mus == mu
        per_mu[str(mu)] = {
            "n": int(np.sum(m)),
            "mae_ms": float(np.mean(abs_err[m])),
            "rmse_ms": float(np.sqrt(np.mean((oof_ms[m] - y_ms[m]) ** 2))),
            "mape_pct": float(np.mean(ape[m])),
            "medape_pct": float(np.median(ape[m])),
        }

    per_solver = {}
    for fm in FAMILIES:
        idx = np.array([f == fm for f in fams], dtype=bool)
        if not np.any(idx):
            continue
        per_solver[fm] = {
            "n": int(np.sum(idx)),
            "mae_ms": float(np.mean(abs_err[idx])),
            "rmse_ms": float(np.sqrt(np.mean((oof_ms[idx] - y_ms[idx]) ** 2))),
            "mape_pct": float(np.mean(ape[idx])),
            "medape_pct": float(np.median(ape[idx])),
            "mean_bias_ms": float(np.mean(oof_ms[idx] - y_ms[idx])),
        }

    # Check VIFs only on full-rank design matrices
    vifs = compute_vif(X, names)

    return {
        "spec": spec,
        "label": label,
        "log_space": log_space,
        "n_configs": len(records),
        "n_params": p,
        "matrix_rank": rank,
        "condition_number": cond_num,
        "in_sample_r2_runtime_scale": compute_r2(y_ms, yhat_in_ms),
        "in_sample_r2_transformed_scale": compute_r2(y_fit, yhat_in_fit),
        "lomo_r2_runtime_scale": compute_r2(y_ms, oof_ms),
        "lomo_r2_transformed_scale": compute_r2(y_fit, oof_fit),
        "lomo_mae_ms": float(np.mean(abs_err)),
        "lomo_rmse_ms": float(np.sqrt(np.mean((oof_ms - y_ms) ** 2))),
        "lomo_mape_pct": float(np.mean(ape)),
        "lomo_medape_pct": float(np.median(ape)),
        "lomo_max_ape_pct": float(np.max(ape)),
        "negative_pred_count_oof": int(np.sum(oof_ms < 0)),
        "negative_pred_count_in": int(np.sum(yhat_in_ms < 0)),
        "coef_stats": coef_stats,
        "vifs": vifs,
        "per_mu": per_mu,
        "per_solver": per_solver,
        "oof_preds_ms": [float(v) for v in oof_ms],
        "y_true_ms": [float(v) for v in y_ms],
        "residuals_ms": [float(p_ - t_) for p_, t_ in zip(oof_ms, y_ms)],
    }


def make_plots(fig_dir: Path, lin_res: list[dict[str, Any]], log_res: list[dict[str, Any]], records: list[dict[str, Any]]) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 180,
        "font.size": 8.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    fam_color = {"RK45": "#d62728", "DOP853": "#ff7f0e", "Radau": "#265ba5", "BDF": "#00786d"}
    by_spec_lin = {m["spec"]: m for m in lin_res}
    by_spec_log = {m["spec"]: m for m in log_res}
    fams = [solver_family(r["solver_key"]) for r in records]
    mus = [int(r["mu"]) for r in records]
    created: list[str] = []

    def _save(name: str) -> None:
        plt.savefig(fig_dir / name, facecolor="white", bbox_inches="tight")
        plt.close()
        created.append(name)

    core_specs = [
        ("A_nfe", "A: NFE"),
        ("B_nfe_njev_nlu", "B: NFE+njev+nlu"),
        ("C_nfe_plus_fam", "C: NFE+fam"),
        ("D_nfe_x_fam", "D: NFE*fam"),
        ("E_nfe_x_fam_plus_njev_nlu", "E: NFE*fam+njev+nlu"),
        ("F_actual", "F: actual_vecs"),
        ("G_actual_x_fam", "G: actual*fam"),
        ("H_nfe_x_fam_plus_hidden_fd", "H: NFE*fam+hid_fd"),
        ("I_nfe_x_fam_plus_jac_mode", "I: NFE*fam+jac_mode"),
        ("J_nfe_plus_steps", "J: NFE+steps"),
        ("K_nfe_x_fam_plus_steps", "K: NFE*fam+steps"),
    ]

    # 1. Model comparison by OOF R^2 (runtime scale)
    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    ys = np.arange(len(core_specs))
    h = 0.36
    ax.barh(ys + h / 2, [by_spec_lin[s]["lomo_r2_runtime_scale"] for s, _ in core_specs], h, color="#265ba5", label="Linear OLS")
    ax.barh(ys - h / 2, [by_spec_log[s]["lomo_r2_runtime_scale"] for s, _ in core_specs], h, color="#00786d", label="Log-log OLS (exp back-transform)")
    ax.set_yticks(ys, [lbl for _, lbl in core_specs])
    ax.invert_yaxis()
    ax.set_xlabel("Pooled LOMO Out-of-Fold R² (runtime ms scale)")
    ax.set_title("Solver-Aware Cost-Proxy Comparison: Out-of-Fold R² (168 Configs)", fontweight="bold")
    ax.set_xlim(0.4, 1.03)
    ax.legend(frameon=True, loc="lower left")
    _save("01_model_comparison_oof_r2.png")

    # 2. Model comparison by LOMO MAPE (%)
    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    ax.barh(ys + h / 2, [by_spec_lin[s]["lomo_mape_pct"] for s, _ in core_specs], h, color="#b54322", label="Linear OLS")
    ax.barh(ys - h / 2, [by_spec_log[s]["lomo_mape_pct"] for s, _ in core_specs], h, color="#d97706", label="Log-log OLS (exp back-transform)")
    ax.set_yticks(ys, [lbl for _, lbl in core_specs])
    ax.invert_yaxis()
    ax.set_xlabel("Pooled LOMO MAPE (%)")
    ax.set_title("Solver-Aware Cost-Proxy Comparison: LOMO MAPE (%) (168 Configs)", fontweight="bold")
    ax.legend(frameon=True, loc="lower right")
    _save("02_model_comparison_mape.png")

    # 3. Actual vs predicted runtime (Models A, B, D, E linear)
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.8))
    for ax, (sp, title) in zip(axes.flat, [
        ("A_nfe", "A: runtime ~ NFE"),
        ("B_nfe_njev_nlu", "B: runtime ~ NFE + njev + nlu"),
        ("D_nfe_x_fam", "D: runtime ~ NFE * C(family)"),
        ("E_nfe_x_fam_plus_njev_nlu", "E: runtime ~ NFE * C(family) + njev + nlu"),
    ]):
        m = by_spec_lin[sp]
        yt = np.array(m["y_true_ms"])
        yp = np.array(m["oof_preds_ms"])
        lo = min(yt.min(), max(yp.min(), 0.5)) * 0.8
        hi = max(yt.max(), yp.max()) * 1.15
        ax.plot([lo, hi], [lo, hi], "--", color="#555555", lw=1.0)
        for fm in FAMILIES:
            idx = [i for i, f in enumerate(fams) if f == fm]
            ax.scatter(yt[idx], yp[idx], c=fam_color[fm], s=26, alpha=0.85, label=fm)
        ax.set_title(f"{title}\nOOF R²={m['lomo_r2_runtime_scale']:.4f}, MAPE={m['lomo_mape_pct']:.1f}%")
        ax.set_xlabel("Actual median runtime (ms)")
        ax.set_ylabel("LOMO OOF predicted (ms)")
        ax.legend(fontsize=6.8, frameon=True)
    fig.suptitle("Actual vs Pooled LOMO Predicted Runtime (Linear OLS)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save("03_actual_vs_predicted_runtime.png")

    # 4. Prediction residuals by solver family (Models B, D, E linear)
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.4), sharey=True)
    for ax, (sp, title) in zip(axes, [
        ("B_nfe_njev_nlu", "B: NFE+njev+nlu"),
        ("D_nfe_x_fam", "D: NFE*fam"),
        ("E_nfe_x_fam_plus_njev_nlu", "E: NFE*fam+njev+nlu"),
    ]):
        m = by_spec_lin[sp]
        res = np.array(m["residuals_ms"])
        data = [res[[i for i, f in enumerate(fams) if f == fm]] for fm in FAMILIES]
        bp = ax.boxplot(data, tick_labels=FAMILIES, patch_artist=True)
        for patch, fm in zip(bp["boxes"], FAMILIES):
            patch.set_facecolor(fam_color[fm])
            patch.set_alpha(0.65)
        ax.axhline(0.0, color="black", lw=0.9, ls="--")
        ax.set_title(f"{title}\nRMSE={m['lomo_rmse_ms']:.2f} ms")
        ax.set_xlabel("Solver family")
    axes[0].set_ylabel("OOF Residual: Predicted − Actual (ms)")
    fig.suptitle("LOMO Prediction Residuals by Solver Family", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save("04_residuals_by_solver_family.png")

    # 5. Solver-specific NFE slopes (Model D with LOMO fold min/max error bars)
    m_d = by_spec_lin["D_nfe_x_fam"]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    xs = np.arange(len(FAMILIES))
    vals_us = [m_d["coef_stats"][f"nfe_{fm}"]["full"] * 1000.0 for fm in FAMILIES]
    lo_us = [vals_us[i] - m_d["coef_stats"][f"nfe_{fm}"]["lomo_min"] * 1000.0 for i, fm in enumerate(FAMILIES)]
    hi_us = [m_d["coef_stats"][f"nfe_{fm}"]["lomo_max"] * 1000.0 - vals_us[i] for i, fm in enumerate(FAMILIES)]
    bars = ax.bar(xs, vals_us, color=[fam_color[fm] for fm in FAMILIES], alpha=0.88, yerr=[lo_us, hi_us], capsize=5)
    for b, v in zip(bars, vals_us):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.2f} µs/NFE", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(xs, FAMILIES)
    ax.set_ylabel("Estimated NFE slope (µs / reported NFE)")
    ax.set_title("Model D Solver-Specific NFE Slopes (Full Fit & LOMO Range)\nDescriptive Only — Not Causal Overhead", fontweight="bold")
    _save("05_solver_specific_nfe_slopes.png")

    # 6. Prediction error (MAPE) vs held-out mu
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    for sp, lbl, col in [
        ("A_nfe", "A: NFE", "#999999"),
        ("B_nfe_njev_nlu", "B: NFE+njev+nlu", "#b54322"),
        ("C_nfe_plus_fam", "C: NFE+fam", "#d97706"),
        ("D_nfe_x_fam", "D: NFE*fam", "#265ba5"),
        ("E_nfe_x_fam_plus_njev_nlu", "E: NFE*fam+njev+nlu", "#00786d"),
    ]:
        m = by_spec_lin[sp]
        ax.plot(MU_VALUES, [m["per_mu"][str(mu)]["mape_pct"] for mu in MU_VALUES], "o-", lw=1.7, color=col, label=lbl)
    ax.set_xscale("log")
    ax.set_xticks(MU_VALUES, [str(mu) for mu in MU_VALUES])
    ax.set_xlabel("Held-out stiffness μ (log scale)")
    ax.set_ylabel("LOMO MAPE (%)")
    ax.set_title("LOMO Prediction Error (MAPE %) vs Held-Out Stiffness μ", fontweight="bold")
    ax.legend(frameon=True, fontsize=7.6)
    _save("06_prediction_error_vs_mu.png")

    # 7. Incremental contribution of njev + nlu (before vs after solver-specific slopes)
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4))
    pairs_inc = [
        ("No solver slopes\n(A → B)", by_spec_lin["A_nfe"], by_spec_lin["B_nfe_njev_nlu"]),
        ("With solver slopes\n(D → E)", by_spec_lin["D_nfe_x_fam"], by_spec_lin["E_nfe_x_fam_plus_njev_nlu"]),
    ]
    x = np.arange(len(pairs_inc))
    w = 0.34
    axes[0].bar(x - w / 2, [p[1]["lomo_r2_runtime_scale"] for p in pairs_inc], w, color="#94a3b8", label="Without njev+nlu")
    axes[0].bar(x + w / 2, [p[2]["lomo_r2_runtime_scale"] for p in pairs_inc], w, color="#00786d", label="With njev+nlu")
    for i, (_, m0, m1) in enumerate(pairs_inc):
        axes[0].text(i, max(m0["lomo_r2_runtime_scale"], m1["lomo_r2_runtime_scale"]) + 0.015,
                     f"ΔR² = +{m1['lomo_r2_runtime_scale'] - m0['lomo_r2_runtime_scale']:.4f}", ha="center", fontsize=8.0, fontweight="bold")
    axes[0].set_xticks(x, [p[0] for p in pairs_inc])
    axes[0].set_ylim(0.4, 1.07)
    axes[0].set_ylabel("LOMO OOF R² (runtime scale)")
    axes[0].set_title("Incremental ΔR² from njev + nlu")
    axes[0].legend(fontsize=7.2, frameon=True)

    axes[1].bar(x - w / 2, [p[1]["lomo_mape_pct"] for p in pairs_inc], w, color="#94a3b8", label="Without njev+nlu")
    axes[1].bar(x + w / 2, [p[2]["lomo_mape_pct"] for p in pairs_inc], w, color="#b54322", label="With njev+nlu")
    for i, (_, m0, m1) in enumerate(pairs_inc):
        axes[1].text(i, max(m0["lomo_mape_pct"], m1["lomo_mape_pct"]) + 5.0,
                     f"ΔMAPE = {m1['lomo_mape_pct'] - m0['lomo_mape_pct']:+.2f} pp", ha="center", fontsize=8.0, fontweight="bold")
    axes[1].set_xticks(x, [p[0] for p in pairs_inc])
    axes[1].set_ylabel("LOMO MAPE (%)")
    axes[1].set_title("Incremental ΔMAPE from njev + nlu")
    axes[1].legend(fontsize=7.2, frameon=True)
    fig.suptitle("Incremental Value of njev + nlu Before vs After Solver-Specific NFE Slopes", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save("07_incremental_njev_nlu.png")

    # 8. Runtime prediction error distributions (APE %)
    fig, ax = plt.subplots(figsize=(9.6, 4.8))
    show_specs = [("A_nfe", "A: NFE"), ("B_nfe_njev_nlu", "B: NFE+njev+nlu"), ("C_nfe_plus_fam", "C: NFE+fam"),
                  ("D_nfe_x_fam", "D: NFE*fam"), ("E_nfe_x_fam_plus_njev_nlu", "E: NFE*fam+njev+nlu")]
    apes = []
    for sp, _ in show_specs:
        m = by_spec_lin[sp]
        yt = np.array(m["y_true_ms"])
        yp = np.array(m["oof_preds_ms"])
        apes.append(100.0 * np.abs(yp - yt) / yt)
    bp = ax.boxplot(apes, tick_labels=[lbl for _, lbl in show_specs], patch_artist=True, showfliers=True)
    for patch, col in zip(bp["boxes"], ["#999999", "#b54322", "#d97706", "#265ba5", "#00786d"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    ax.set_yscale("log")
    ax.set_ylabel("Absolute Percentage Error (%, log scale)")
    ax.set_title("Pooled LOMO Runtime Prediction Error Distributions (Linear OLS)", fontweight="bold")
    _save("08_prediction_error_distributions.png")

    return created


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Exp 5A Phase 4 solver-aware cost-proxy comparison.")
    ap.add_argument("--input-json", type=Path, default=DEFAULT_JSON)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)

    data = json.loads(args.input_json.read_text(encoding="utf-8"))
    records = data["records"]
    assert len(records) == 168

    model_specs = [
        ("A_nfe", "A: runtime ~ NFE"),
        ("B_nfe_njev_nlu", "B: runtime ~ NFE + njev + nlu"),
        ("C_nfe_plus_fam", "C: runtime ~ NFE + C(family)"),
        ("D_nfe_x_fam", "D: runtime ~ NFE * C(family)"),
        ("E_nfe_x_fam_plus_njev_nlu", "E: runtime ~ NFE * C(family) + njev + nlu"),
        ("F_actual", "F: runtime ~ actual_vecs"),
        ("G_actual_x_fam", "G: runtime ~ actual_vecs * C(family)"),
        ("H_nfe_x_fam_plus_hidden_fd", "H: runtime ~ NFE * C(family) + hidden_fd"),
        ("I_nfe_x_fam_plus_jac_mode", "I: runtime ~ NFE * C(family) + jac_mode"),
        ("J_nfe_plus_steps", "J: runtime ~ NFE + accepted_steps"),
        ("K_nfe_x_fam_plus_steps", "K: runtime ~ NFE * C(family) + accepted_steps"),
    ]

    lin_results = [evaluate_model(records, sp, lbl, log_space=False) for sp, lbl in model_specs]
    log_results = [evaluate_model(records, sp, lbl + " [log]", log_space=True) for sp, lbl in model_specs]

    # Sensitivity & subgroup evaluations for Models A, B, C, D, E
    subgroups = {
        "all_168": records,
        "excl_high_iqr_166": [r for r in records if not r["high_variability_flag"]],
        "5A-I_84": [r for r in records if r["study"] == "5A-I"],
        "5A-II_84": [r for r in records if r["study"] == "5A-II"],
        "primary_84": [r for r in records if r["tol_tier"] == "primary"],
        "secondary_84": [r for r in records if r["tol_tier"] == "secondary"],
        "implicit_112": [r for r in records if solver_family(r["solver_key"]) in ("Radau", "BDF")],
        "explicit_56": [r for r in records if solver_family(r["solver_key"]) in ("RK45", "DOP853")],
    }
    subgroup_eval: dict[str, list[dict[str, Any]]] = {}
    for gname, grecs in subgroups.items():
        if gname in ("implicit_112", "explicit_56"):
            # On single-type subsets, evaluate A, B, D, E
            gspecs = [("A_nfe", "A: NFE"), ("B_nfe_njev_nlu", "B: NFE+njev+nlu"),
                      ("D_nfe_x_fam", "D: NFE*fam"), ("E_nfe_x_fam_plus_njev_nlu", "E: NFE*fam+njev+nlu")]
        else:
            gspecs = model_specs[:5]
        subgroup_eval[gname] = [
            {
                k: m[k]
                for k in ("spec", "label", "n_configs", "n_params", "in_sample_r2_runtime_scale",
                          "lomo_r2_runtime_scale", "lomo_mae_ms", "lomo_rmse_ms", "lomo_mape_pct", "lomo_medape_pct", "lomo_max_ape_pct", "negative_pred_count_oof")
            }
            for sp, lbl in gspecs
            for m in [evaluate_model(grecs, sp, lbl, log_space=False)]
        ]

    # Strip large prediction arrays before writing concise CSV
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_cols = [
        "spec", "label", "log_space", "n_configs", "n_params", "matrix_rank", "condition_number",
        "in_sample_r2_runtime_scale", "in_sample_r2_transformed_scale",
        "lomo_r2_runtime_scale", "lomo_r2_transformed_scale",
        "lomo_mae_ms", "lomo_rmse_ms", "lomo_mape_pct", "lomo_medape_pct", "lomo_max_ape_pct",
        "negative_pred_count_in", "negative_pred_count_oof",
    ]
    csv_path = args.out_dir / "exp5a_phase4_solver_aware_models.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for m in lin_results + log_results:
            w.writerow({k: m[k] for k in csv_cols})

    json_path = args.out_dir / "exp5a_phase4_solver_aware_summary.json"
    summary = {
        "schema_version": "exp5a_phase4_solver_aware_v1",
        "source_json": str(args.input_json.relative_to(ROOT).as_posix()) if args.input_json.is_relative_to(ROOT) else str(args.input_json),
        "transformation_note": "Linear models: runtime_ms ~ X. Log models: log(runtime_ms) ~ log1p(X), inverse exp(yhat) (naive back-transform).",
        "categorical_encoding": "Reference coding with RK45 as reference; interaction models use per-family NFE slopes (full rank). jac_mode validated against ('none', 'analytical', 'finite_diff'); is_fd_jac=1 iff jac_mode=='finite_diff' (56 ones, 112 zeros).",
        "non_finite_stats_note": "Any undefined or non-finite statistics (e.g., VIF for constant columns or Inf condition numbers) are serialized as JSON null with allow_nan=False.",
        "linear_models": lin_results,
        "log_models": log_results,
        "subgroup_sensitivity_linear": subgroup_eval,
    }
    json_path.write_text(json.dumps(sanitize_json(summary), indent=2, allow_nan=False) + "\n", encoding="utf-8")

    figs = [] if args.no_plots else make_plots(args.fig_dir, lin_results, log_results, records)
    print(f"Saved {len(lin_results)} linear + {len(log_results)} log models to {json_path}")
    print(f"Generated {len(figs)} PNGs in {args.fig_dir}")
    print("\n=== PART 1 & 2 LINEAR MODELS (168 CONFIGS) ===")
    for m in lin_results:
        print(f"  {m['label']:40s} p={m['n_params']:2d} R2_in={m['in_sample_r2_runtime_scale']:.4f} R2_oof={m['lomo_r2_runtime_scale']:.4f} MAE={m['lomo_mae_ms']:5.2f} RMSE={m['lomo_rmse_ms']:5.2f} MAPE={m['lomo_mape_pct']:6.2f}% Med={m['lomo_medape_pct']:5.2f}% Max={m['lomo_max_ape_pct']:6.1f}% Neg={m['negative_pred_count_oof']}")
    print("\n=== LOG-LOG MODELS (168 CONFIGS, runtime-scale R² vs log-scale R²) ===")
    for m in log_results:
        print(f"  {m['label']:46s} p={m['n_params']:2d} R2_in_ms={m['in_sample_r2_runtime_scale']:.4f} R2_oof_ms={m['lomo_r2_runtime_scale']:.4f} R2_oof_log={m['lomo_r2_transformed_scale']:.4f} MAPE={m['lomo_mape_pct']:6.2f}% Med={m['lomo_medape_pct']:5.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
