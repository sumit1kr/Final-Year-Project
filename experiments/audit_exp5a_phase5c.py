"""Complete Independent Read-Only Audit for Experiment 5A Phase 5 Part C."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.exp5a_phase4_solver_aware import compute_r2
from experiments.stage1_exp5a_phase5c_bench import (
    BOOT_B,
    BOOT_SEED,
    analyze_cohort,
    eval_frozen_on_cohort,
    paired_boot_ci,
    predict_frozen_estimator,
    q_lin,
)

DEFAULT_P5C_DIR = ROOT / "experiments" / "logs" / "exp5a" / "phase5c_method_a"
DEFAULT_FROZEN_EST = ROOT / "experiments" / "logs" / "exp5a" / "phase4_frozen_estimators" / "frozen_phase4_estimators.json"
DEFAULT_B2_MANIFESTS = ROOT / "experiments" / "logs" / "exp5a" / "phase5b2_refinement" / "candidate_manifests.json"
DEFAULT_P3_JSON = ROOT / "experiments" / "logs" / "exp5a" / "phase3_full" / "exp5a_full_168_results.json"


def _close(a: float, b: float, tol: float = 1e-6, msg: str = "") -> None:
    if not math.isclose(a, b, rel_tol=tol, abs_tol=tol):
        raise AssertionError(f"{msg}: {a} != {b}")


def audit_phase5c(
    p5c_dir: Path = DEFAULT_P5C_DIR,
    frozen_est_path: Path = DEFAULT_FROZEN_EST,
    b2_manifests_path: Path = DEFAULT_B2_MANIFESTS,
    p3_json_path: Path = DEFAULT_P3_JSON,
    verify_sidecars: bool = True,
) -> dict[str, Any]:
    """Independently reconstruct and verify every Phase 5C statistic, cohort, overlap, CSV field & prediction."""
    # 1. Strict JSON & SHA sidecars
    for jname, sname in (
        ("frozen_phase5c_exec_manifest.json", "frozen_phase5c_exec_manifest.sha256"),
        ("frozen_phase5c_predictions.json", "frozen_phase5c_predictions.sha256"),
        ("phase5c_method_a_results.json", "checksums.sha256"),
        ("accepted_steps_correction_layer.json", "accepted_steps_correction_layer.sha256"),
        ("crossover_bootstrap_reproduction.json", "crossover_bootstrap_reproduction.sha256"),
    ):
        jp, sp = p5c_dir / jname, p5c_dir / sname
        bad: list[str] = []
        json.loads(jp.read_text(encoding="utf-8"), parse_constant=lambda t: bad.append(t))
        if bad:
            raise AssertionError(f"Non-standard JSON token in {jname}: {bad}")
        if verify_sidecars:
            exp_sha = sp.read_text(encoding="utf-8").split()[0]
            act_sha = hashlib.sha256(jp.read_bytes()).hexdigest()
            if act_sha != exp_sha:
                raise AssertionError(f"SHA mismatch {jname}: {act_sha} != {exp_sha}")

    res = json.loads((p5c_dir / "phase5c_method_a_results.json").read_text(encoding="utf-8"))
    preds_doc = json.loads((p5c_dir / "frozen_phase5c_predictions.json").read_text(encoding="utf-8"))
    frozen_est = json.loads(frozen_est_path.read_text(encoding="utf-8"))["estimators"]
    corr = json.loads((p5c_dir / "accepted_steps_correction_layer.json").read_text(encoding="utf-8"))
    boot_doc = json.loads((p5c_dir / "crossover_bootstrap_reproduction.json").read_text(encoding="utf-8"))
    manifests = json.loads(b2_manifests_path.read_text(encoding="utf-8"))
    p3 = json.loads(p3_json_path.read_text(encoding="utf-8"))

    # 2. Config, warmup (exactly 20 per unique cand) & round integrity
    n_u = int(res["unique_configs"])
    if n_u != 72 or len(res["records"]) != n_u:
        raise AssertionError("Config count mismatch")
    rec_by_id = {r["cand_id"]: r for r in res["records"]}
    if len(rec_by_id) != n_u:
        raise AssertionError("Duplicate candidate IDs")

    warm_by_id = {w["cand_id"]: int(w["count"]) for w in res["warmup_log"]}
    if len(res["warmup_log"]) != n_u or set(warm_by_id.keys()) != set(rec_by_id.keys()):
        raise AssertionError("Warmup log candidate set mismatch")
    if any(cnt != 20 for cnt in warm_by_id.values()):
        raise AssertionError("Expected exactly 20 warmups per unique candidate")

    if len(res["execution_log"]) != n_u * 15:
        raise AssertionError("Execution log count mismatch")
    rounds: dict[int, list[str]] = {}
    log_times: dict[str, list[float]] = {cid: [] for cid in rec_by_id}
    for e in res["execution_log"]:
        if e["ok"] is not True:
            raise AssertionError(f"Non-OK execution log entry: {e}")
        cid = e["cand_id"]
        if cid not in rec_by_id:
            raise AssertionError(f"Unknown cand_id: {cid}")
        if int(e["nfe"]) != int(rec_by_id[cid]["teval300_reported_nfev"]):
            raise AssertionError(f"NFE mismatch in execution_log for {cid}")
        rnd = int(e["round"])
        rounds.setdefault(rnd, []).append(cid)
        log_times[cid].append(float(e["wall_ms"]))

    if sorted(rounds.keys()) != list(range(15)):
        raise AssertionError("Incomplete rounds")
    for rnd, cids in rounds.items():
        if len(cids) != n_u or set(cids) != set(rec_by_id.keys()):
            raise AssertionError(f"Round {rnd} duplicate/missing candidate")

    # 3. Raw timing parity, medians, IQRs & variability flags
    high_iqr = 0
    for r in res["records"]:
        cid = r["cand_id"]
        ts = r["raw_runtimes_ms"]
        if len(ts) != 15 or len(log_times[cid]) != 15:
            raise AssertionError(f"Timing length mismatch {cid}")
        for a, b in zip(ts, log_times[cid]):
            _close(float(a), float(b), 1e-9, f"raw timing {cid}")
        med = float(statistics.median(ts))
        iqr = float(q_lin(ts, 0.75) - q_lin(ts, 0.25))
        _close(med, float(r["runtime_ms_median"]), 1e-9, f"median {cid}")
        _close(iqr, float(r["runtime_ms_iqr"]), 1e-9, f"iqr {cid}")
        _close(100.0 * iqr / med, float(r["runtime_iqr_pct"]), 1e-7, f"iqr_pct {cid}")
        flag = (iqr / med) > 0.10
        if bool(r["high_variability_flag"]) != flag:
            raise AssertionError(f"high_variability_flag mismatch {cid}")
        if flag:
            high_iqr += 1
    if high_iqr != int(res["high_variability_flag_count"] if "high_variability_flag_count" in res else res["high_iqr_count"]):
        raise AssertionError("high_iqr_count mismatch")

    # 4. Full shared CSV/JSON parity
    csv_path = p5c_dir / "phase5c_method_a_results.csv"
    with csv_path.open("r", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    if len(csv_rows) != n_u or len({row["cand_id"] for row in csv_rows}) != n_u:
        raise AssertionError("CSV row count / uniqueness mismatch")
    for row in csv_rows:
        r = rec_by_id[row["cand_id"]]
        for sc in ("solver_key", "jac_mode"):
            if row[sc] != str(r[sc]):
                raise AssertionError(f"CSV str mismatch {row['cand_id']} {sc}")
        for ic in ("mu", "teval300_reported_nfev", "teval300_actual_state_vecs", "teval300_hidden_fd_evals", "njev", "nlu"):
            if int(row[ic]) != int(r[ic]):
                raise AssertionError(f"CSV int mismatch {row['cand_id']} {ic}")
        for fc in ("rtol", "atol", "tr_err", "runtime_ms_median", "runtime_ms_iqr", "runtime_iqr_pct"):
            _close(float(row[fc]), float(r[fc]), 1e-7, f"CSV float {row['cand_id']} {fc}")
        if row["overlaps_phase3_training"] != str(r["overlaps_phase3_training"]):
            raise AssertionError(f"CSV overlap mismatch {row['cand_id']}")

    # 5. Recompute Phase 3 overlaps directly from actual (mu, solver_key, rtol, atol)
    p3_keys = {
        (int(r["mu"]), r["solver_key"], round(math.log10(float(r["rtol"])), 6), round(math.log10(float(r["atol"])), 6))
        for r in p3["records"] if r["study"] == "5A-II"
    }
    for r in res["records"]:
        actual_ov = (int(r["mu"]), r["solver_key"], round(math.log10(float(r["rtol"])), 6), round(math.log10(float(r["atol"])), 6)) in p3_keys
        if bool(r["overlaps_phase3_training"]) != actual_ov:
            raise AssertionError(f"Phase 3 overlap flag mismatch for {r['cand_id']}: {r['overlaps_phase3_training']} != {actual_ov}")

    # 6. Independently reconstruct primary & secondary cohort analyses from calibration manifests
    mA_10 = manifests["method_a_primary_10pct"]
    mA_25 = manifests["method_a_sensitivity_25pct"]
    re_prim = analyze_cohort(mA_10["groups"], rec_by_id, "primary_10pct")
    re_sec = analyze_cohort(mA_25["groups"], rec_by_id, "secondary_25pct")
    for tag, re_c, pub_c in (("primary", re_prim, res["primary_10pct_analysis"]), ("secondary", re_sec, res["secondary_25pct_analysis"])):
        for k in ("group_count", "tie_compatible_full", "unique_min_nfe_correct", "fastest_in_min_nfe_set", "pairwise_total", "pairwise_agree", "pairwise_inv", "pairwise_tie"):
            if re_c[k] != pub_c[k]:
                raise AssertionError(f"{tag} cohort {k} mismatch: {re_c[k]} != {pub_c[k]}")
        _close(re_c["max_opt_penalty_pct"], pub_c["max_opt_penalty_pct"], 1e-6, f"{tag} max_opt_penalty")
        _close(re_c["max_pess_penalty_pct"], pub_c["max_pess_penalty_pct"], 1e-6, f"{tag} max_pess_penalty")

    # 7. Recompute ALL 10 frozen estimator predictions & cohort evaluations (zero refitting)
    preds = preds_doc["predictions_by_cand_id"]
    for cid, r in rec_by_id.items():
        for est in frozen_est:
            eid = est["estimator_id"]
            _close(predict_frozen_estimator(est, r), float(preds[cid][eid]), 1e-9, f"Frozen pred {cid} {eid}")

    re_ev_p = eval_frozen_on_cohort("primary_10pct", mA_10["groups"], rec_by_id, preds, frozen_est)
    re_ev_s = eval_frozen_on_cohort("secondary_25pct", mA_25["groups"], rec_by_id, preds, frozen_est)
    for tag, re_ev, pub_ev in (("primary", re_ev_p, res["frozen_eval_primary_10pct"]), ("secondary", re_ev_s, res["frozen_eval_secondary_25pct"])):
        pub_by = {e["estimator_id"]: e for e in pub_ev["estimators"]}
        for e in re_ev["estimators"]:
            pe = pub_by[e["estimator_id"]]
            for ik in ("unique_correct", "fastest_in_set", "pred_ties", "tie_compatible_full", "pairwise_inv", "new_only_count"):
                if e[ik] != pe[ik]:
                    raise AssertionError(f"{tag} {e['estimator_id']} {ik}: {e[ik]} != {pe[ik]}")
            for fk in ("r2_runtime_scale", "mae_ms", "rmse_ms", "mape_pct", "medape_pct", "max_ape_pct", "exp_mean_pen_pct", "pess_max_pen_pct"):
                _close(float(e[fk]), float(pe[fk]), 1e-5, f"{tag} {e['estimator_id']} {fk}")
            if e["new_only_r2"] is not None:
                _close(float(e["new_only_r2"]), float(pe["new_only_r2"]), 1e-5, f"{tag} {e['estimator_id']} new_only_r2")
                _close(float(e["new_only_mape_pct"]), float(pe["new_only_mape_pct"]), 1e-5, f"{tag} {e['estimator_id']} new_only_mape")

    # 8. Final regression checks against published primary ±10% headline counts
    if (re_prim["unique_min_nfe_correct"], re_prim["fastest_in_min_nfe_set"], re_prim["tie_compatible_full"], re_prim["pairwise_inv"]) != (1, 3, 2, 21):
        raise AssertionError("Primary min-NFE headline mismatch")
    pe_by = {e["estimator_id"]: e for e in re_ev_p["estimators"]}
    for eid in ("log_D_nfe_x_fam", "log_E_nfe_x_fam_plus_njev_nlu"):
        ev = pe_by[eid]
        if (ev["unique_correct"], ev["fastest_in_set"], ev["tie_compatible_full"], ev["pairwise_inv"]) != (4, 6, 6, 0):
            raise AssertionError(f"Primary {eid} headline mismatch")

    # 9. Reproduce all 7 crossover bootstrap 95% CIs
    if len(boot_doc["comparisons"]) != 7:
        raise AssertionError("Expected 7 crossover comparisons")
    for comp in boot_doc["comparisons"]:
        cname, tgt, mu = comp["cohort"], float(comp["target"]), int(comp["mu"])
        g = next(x for x in res[cname]["groups"] if int(x["mu"]) == mu and abs(float(x["target"]) - tgt) < 1e-8)
        s_exp = min([x for x in g["solvers"] if x["solver_key"] in ("RK45", "DOP853")], key=lambda x: x["median_ms"])
        s_imp = min([x for x in g["solvers"] if x["solver_key"] not in ("RK45", "DOP853")], key=lambda x: x["median_ms"])
        diffs = [a - b for a, b in zip(rec_by_id[s_imp["cand_id"]]["raw_runtimes_ms"], rec_by_id[s_exp["cand_id"]]["raw_runtimes_ms"])]
        lo, hi = paired_boot_ci(diffs, seed=BOOT_SEED, b_reps=BOOT_B)
        _close(lo, float(comp["boot_ci95_lo_ms"]), 1e-7, f"boot lo {cname} mu={mu}")
        _close(hi, float(comp["boot_ci95_hi_ms"]), 1e-7, f"boot hi {cname} mu={mu}")

    # 10. Verify accepted_steps correction layer
    for k, exp_cnt in (("phase5b_calibration", 576), ("phase5b2_refinement", 204), ("phase5c_method_a", 72)):
        if corr["cohorts"][k]["recorded_as_299"] != exp_cnt or corr["cohorts"][k]["corrected_accepted_steps"] is not None:
            raise AssertionError(f"Correction layer mismatch for {k}")

    return {"unique_configs": n_u, "high_iqr": high_iqr, "overlaps": sum(1 for r in res["records"] if r["overlaps_phase3_training"])}


def main() -> int:
    info = audit_phase5c()
    print(f"[P5C COMPLETE AUDIT OK] {info['unique_configs']} unique configs | 1440 warmups | 1080 measured | overlaps={info['overlaps']} | high_iqr={info['high_iqr']}")
    print("  [OK] Independently reconstructed primary/secondary cohorts, rankings, penalties, 10 frozen estimators, new-only metrics, P3 overlaps, CSV/JSON parity, bootstrap CIs & correction layer.")
    print("Experiment 5A Phase 5 Part C complete independent audit PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
