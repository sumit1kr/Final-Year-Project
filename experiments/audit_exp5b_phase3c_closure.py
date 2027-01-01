"""Experiment 5B Phase 3C Final Scientific Closure & Completeness Audit (READ-ONLY).

Zero retraining, zero re-benchmarking, zero estimator refitting.
Computes Parts 1-7 directly from raw Phase 3B evidence and frozen Phase 4 estimators.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.audit_exp5b_phase3c import (
    DEFAULT_EST_PATH,
    DEFAULT_P3B_DIR,
    EXPECTED_EST_SHA,
    _build_features,
    _paired_bootstrap_diff_ms,
    safe_json,
    sha256_file,
)


def _abs_accuracy_metrics(est_vals: list[float], true_vals: list[float]) -> dict[str, Any]:
    e = np.asarray(est_vals, dtype=np.float64)
    t = np.asarray(true_vals, dtype=np.float64)
    res = e - t
    pct = 100.0 * res / t
    ape = np.abs(pct)
    ss_tot = float(np.sum((t - np.mean(t)) ** 2))
    r2_direct = float(1.0 - np.sum(res ** 2) / ss_tot) if ss_tot > 1e-30 else None
    pear = float(np.corrcoef(e, t)[0, 1]) if len(t) > 1 else None
    pear_log = float(np.corrcoef(np.log(e), np.log(t))[0, 1]) if (len(t) > 1 and np.all(e > 0) and np.all(t > 0)) else None
    spear = float(spearmanr(e, t).statistic) if len(t) > 1 else None
    return {
        "n": int(len(t)),
        "r2_direct_ms": r2_direct,
        "pearson_r2_lin": (pear ** 2) if pear is not None else None,
        "pearson_r2_log": (pear_log ** 2) if pear_log is not None else None,
        "spearman": spear,
        "mae_ms": float(np.mean(np.abs(res))),
        "rmse_ms": float(math.sqrt(np.mean(res ** 2))),
        "mape_pct": float(np.mean(ape)),
        "med_ape_pct": float(np.median(ape)),
        "max_ape_pct": float(np.max(ape)),
        "mean_signed_bias_pct": float(np.mean(pct)),
        "median_signed_bias_pct": float(np.median(pct)),
        "med_est_over_actual": float(np.median(e / t)),
        "residual_p5_p50_p95_ms": [float(np.percentile(res, p)) for p in (5, 50, 95)],
        "neg_preds": int(np.sum(e < 0.0)),
    }


def _regret_and_within_tol(rows: list[dict[str, Any]], score_key: str, tie_tol: float = 1e-9) -> dict[str, Any]:
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["mu"], r["system"], r["tier"], r["horizon"]), []).append(r)
    in_set = uniq_ok = ties = 0
    w1 = w2 = w5 = 0
    opt_pens, pes_pens, exp_pens, exp_reg_pct = [], [], [], []
    for gk, grp in groups.items():
        mn = min(r[score_key] for r in grp)
        sel = [r for r in grp if abs(r[score_key] - mn) <= tie_tol]
        fast = min(grp, key=lambda r: r["median_ms"])
        fr = float(fast["median_ms"])
        if len(sel) > 1:
            ties += 1
        elif sel[0]["config_id"] == fast["config_id"]:
            uniq_ok += 1
        if any(r["config_id"] == fast["config_id"] for r in sel):
            in_set += 1
        pens = [float(r["median_ms"]) / fr for r in sel]
        opt_pens.append(min(pens))
        pes_pens.append(max(pens))
        ep = float(np.mean(pens))
        exp_pens.append(ep)
        exp_reg_pct.append(100.0 * (ep - 1.0))
        if ep <= 1.01: w1 += 1
        if ep <= 1.02: w2 += 1
        if ep <= 1.05: w5 += 1
    return {
        "groups": len(groups),
        "unique_correct": uniq_ok,
        "fastest_in_set": in_set,
        "min_ties": ties,
        "within_1pct": w1, "within_2pct": w2, "within_5pct": w5,
        "opt_pen_mean": float(np.mean(opt_pens)),
        "pes_pen_mean": float(np.mean(pes_pens)),
        "rand_pen_mean": float(np.mean(exp_pens)),
        "regret_mean_pct": float(np.mean(exp_reg_pct)),
        "regret_med_pct": float(np.median(exp_reg_pct)),
        "regret_max_pct": float(np.max(exp_reg_pct)),
    }


def main() -> int:
    est_sha = sha256_file(DEFAULT_EST_PATH)
    if est_sha != EXPECTED_EST_SHA:
        raise AssertionError("Estimator SHA mismatch")
    est_doc = json.loads(DEFAULT_EST_PATH.read_text(encoding="utf-8"))
    s = json.loads((DEFAULT_P3B_DIR / "phase3b_full_summary.json").read_text(encoding="utf-8"))
    rows = s["rows"]

    # PART 1: Hidden FD / njev ratio across ALL 48 FD configs (Radau vs BDF separately!)
    print("=== PART 1: HIDDEN FD / njev RATIO (ALL 48 FD CONFIGS) ===")
    fd_ratios: dict[str, list[float]] = {"Radau": [], "BDF": []}
    for r in rows:
        if r["jac_mode"] == "finite_diff":
            fd_ratios[r["method"]].append(r["hidden_fd_evals"] / max(r["njev"], 1))
    fd_summary = {}
    for meth in ("Radau", "BDF"):
        vals = fd_ratios[meth]
        fd_summary[meth] = {
            "count": len(vals), "min": float(min(vals)),
            "median": float(np.median(vals)), "max": float(max(vals)),
        }
        print(f"  {meth:5s}_FD (n={len(vals)}): hidden_FD/njev min={min(vals):.3f}, med={np.median(vals):.3f}, max={max(vals):.3f}")

    # PART 2: Absolute accuracy of P3, P4, P5 (direct prediction R^2 vs log^2 corr!)
    print("\n=== PART 2: ABSOLUTE ACCURACY OF P3, P4, P5 ===")
    p_acc = {}
    for pk in ("P3_nfev_x_rhs_ms", "P4_actual_rhs_x_rhs_ms", "P5_nonoverlap_ms"):
        p_acc[pk] = {}
        for sys_n in ("analytical", "E3"):
            rs = [r for r in rows if r["system"] == sys_n]
            m = _abs_accuracy_metrics([r[pk] for r in rs], [r["median_ms"] for r in rs])
            p_acc[pk][sys_n] = m
            print(f"  {pk:22s} | {sys_n:10s} | R2_dir={m['r2_direct_ms']:7.4f} logR2={m['pearson_r2_log']:.4f} MAE={m['mae_ms']:7.2f}ms MAPE={m['mape_pct']:5.1f}% bias={m['mean_signed_bias_pct']:+6.1f}% med_ratio={m['med_est_over_actual']:.3f}")

    # PART 3: Runtime regret & within 1%/2%/5% for P1-P5 and all 10 frozen estimators
    print("\n=== PART 3: RUNTIME REGRET & WITHIN 1%/2%/5% (P1-P5 + lin_B + log_D) ===")
    regret_table = {}
    for pk in ("P1_nfev", "P2_actual_rhs", "P3_nfev_x_rhs_ms", "P4_actual_rhs_x_rhs_ms", "P5_nonoverlap_ms"):
        regret_table[pk] = {}
        for sys_n in ("analytical", "E3"):
            rs = [r for r in rows if r["system"] == sys_n]
            rg = _regret_and_within_tol(rs, pk)
            regret_table[pk][sys_n] = rg
            print(f"  {pk:22s} | {sys_n:10s} | in_set={rg['fastest_in_set']:2d}/12 ties={rg['min_ties']:2d} | <=1%={rg['within_1pct']:2d} <=2%={rg['within_2pct']:2d} <=5%={rg['within_5pct']:2d} | regret mean/med/max={rg['regret_mean_pct']:.2f}%/{rg['regret_med_pct']:.2f}%/{rg['regret_max_pct']:.2f}%")

    for est in est_doc["estimators"]:
        eid = est["estimator_id"]
        coefs = np.asarray(est["coefficients_ordered"], dtype=np.float64)
        is_log = bool(est["log_space"])
        scored = []
        for r in rows:
            rc = dict(r)
            yhat = float(np.dot(_build_features(r, est), coefs))
            rc["_pred"] = math.exp(yhat) if is_log else yhat
            scored.append(rc)
        regret_table[eid] = {}
        for sys_n in ("analytical", "E3"):
            rs = [r for r in scored if r["system"] == sys_n]
            rg = _regret_and_within_tol(rs, "_pred")
            regret_table[eid][sys_n] = rg
            if eid in ("lin_B_nfe_njev_nlu", "log_D_nfe_x_fam", "lin_A_nfe", "log_B_nfe_njev_nlu"):
                print(f"  {eid:22s} | {sys_n:10s} | in_set={rg['fastest_in_set']:2d}/12 ties={rg['min_ties']:2d} | <=1%={rg['within_1pct']:2d} <=2%={rg['within_2pct']:2d} <=5%={rg['within_5pct']:2d} | regret mean/med/max={rg['regret_mean_pct']:.2f}%/{rg['regret_med_pct']:.2f}%/{rg['regret_max_pct']:.2f}%")

    # PART 6: Paired bootstrap split by Radau vs BDF on E3
    print("\n=== PART 6: E3 AD vs FD BOOTSTRAP SPLIT BY SOLVER (5,000 resamples, seed=20270104) ===")
    rng = np.random.default_rng(20270104)
    ad_fd_split = {"Radau": {"above_zero": 0, "below_zero": 0, "spans_zero": 0}, "BDF": {"above_zero": 0, "below_zero": 0, "spans_zero": 0}}
    for r in rows:
        if r["system"] == "E3" and r["jac_mode"] == "ad":
            fd_lbl = r["solver_label"].replace("_jac", "_FD")
            m = [x for x in rows if x["mu"] == r["mu"] and x["system"] == "E3" and x["tier"] == r["tier"] and x["horizon"] == r["horizon"] and x["solver_label"] == fd_lbl][0]
            bs = _paired_bootstrap_diff_ms(m["raw_ms"], r["raw_ms"], rng, n_boot=5000)
            ad_fd_split[r["method"]][bs["direction"]] += 1
    print(f"  {ad_fd_split}")

    # PART 7: Within-solver-family Spearman & log-R^2 (testing workload-range inflation!)
    print("\n=== PART 7: WITHIN-SOLVER NFE vs RUNTIME CORRELATION ===")
    within_solver = {}
    for sys_n in ("analytical", "E3"):
        within_solver[sys_n] = {}
        for fam in ("RK45", "DOP853", "Radau", "BDF"):
            rs = [r for r in rows if r["system"] == sys_n and r["method"] == fam]
            nf = np.array([float(r["reported_nfev"]) for r in rs])
            rt = np.array([float(r["median_ms"]) for r in rs])
            pl = float(np.corrcoef(np.log(nf), np.log(rt))[0, 1]) ** 2
            sp = float(spearmanr(nf, rt).statistic)
            within_solver[sys_n][fam] = {"n": len(rs), "r2_log": pl, "spearman": sp, "nfe_ratio_max_min": float(nf.max() / nf.min())}
            print(f"  {sys_n:10s} | {fam:6s} (n={len(rs):2d}) | r2_log={pl:.4f} | spear={sp:.4f} | nfe_span={nf.max()/nf.min():.1f}x")

    out_dir = ROOT / "runs" / "exp5b_phase3c_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = {
        "schema_version": "exp5b_phase3c_closure_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "part1_fd_ratio_by_solver": fd_summary,
        "part2_proxy_absolute_accuracy": p_acc,
        "part3_regret_and_within_tol": regret_table,
        "part5_accuracy_integrity_status": "PROVISIONAL — Phase 3B numerical errors were computed on the 300-point uniform t_eval grid (dense_output=False), NOT transition-resolved quadrature.",
        "part6_e3_ad_vs_fd_by_solver": ad_fd_split,
        "part7_within_solver_associations": within_solver,
    }
    sp_out = out_dir / "phase3c_closure_summary.json"
    sp_out.write_text(json.dumps(safe_json(rep), indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[SAVED] {sp_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
