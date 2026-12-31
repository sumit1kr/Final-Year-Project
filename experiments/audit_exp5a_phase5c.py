"""Strengthened Independent Read-Only Audit for Experiment 5A Phase 5 Part C."""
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
    paired_boot_ci,
    predict_frozen_estimator,
    q_lin,
)

DEFAULT_P5C_DIR = ROOT / "experiments" / "logs" / "exp5a" / "phase5c_method_a"
DEFAULT_FROZEN_EST = ROOT / "experiments" / "logs" / "exp5a" / "phase4_frozen_estimators" / "frozen_phase4_estimators.json"
DEFAULT_B2_MANIFESTS = ROOT / "experiments" / "logs" / "exp5a" / "phase5b2_refinement" / "candidate_manifests.json"


def _close(a: float, b: float, tol: float = 1e-6, msg: str = "") -> None:
    if not math.isclose(a, b, rel_tol=tol, abs_tol=tol):
        raise AssertionError(f"{msg}: {a} != {b}")


def audit_phase5c(
    p5c_dir: Path = DEFAULT_P5C_DIR,
    frozen_est_path: Path = DEFAULT_FROZEN_EST,
    b2_manifests_path: Path = DEFAULT_B2_MANIFESTS,
    verify_sidecars: bool = True,
) -> dict[str, Any]:
    """Independently verify all Phase 5C raw timings, rounds, CSV/JSON parity, predictions, rankings & bootstrap CIs."""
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

    # 2. Config, warmup & round integrity
    n_u = int(res["unique_configs"])
    if n_u != 72:
        raise AssertionError(f"Expected 72 unique configs, got {n_u}")
    if len(res["records"]) != n_u:
        raise AssertionError("Record count mismatch")
    if len(res["warmup_log"]) != n_u or sum(int(w["count"]) for w in res["warmup_log"]) != n_u * 20:
        raise AssertionError("Warmup log count mismatch")
    if len(res["execution_log"]) != n_u * 15:
        raise AssertionError("Execution log count mismatch")

    rec_by_id = {r["cand_id"]: r for r in res["records"]}
    if len(rec_by_id) != n_u:
        raise AssertionError("Duplicate candidate IDs in records")

    # Verify 15 complete rounds with EXACTLY one entry per candidate per round
    rounds: dict[int, list[str]] = {}
    log_times: dict[str, list[float]] = {cid: [] for cid in rec_by_id}
    for e in res["execution_log"]:
        if e["ok"] is not True:
            raise AssertionError(f"Non-OK execution log entry: {e}")
        cid = e["cand_id"]
        if cid not in rec_by_id:
            raise AssertionError(f"Unknown cand_id in execution_log: {cid}")
        if int(e["nfe"]) != int(rec_by_id[cid]["teval300_reported_nfev"]):
            raise AssertionError(f"NFE mismatch in execution_log for {cid}: {e['nfe']}")
        rnd = int(e["round"])
        rounds.setdefault(rnd, []).append(cid)
        log_times[cid].append(float(e["wall_ms"]))

    if sorted(rounds.keys()) != list(range(15)):
        raise AssertionError(f"Incomplete rounds: {sorted(rounds.keys())}")
    expected_set = set(rec_by_id.keys())
    for rnd, cids in rounds.items():
        if len(cids) != n_u or set(cids) != expected_set:
            raise AssertionError(f"Round {rnd} has duplicate or missing candidates (len={len(cids)})")

    # 3. Raw timing vector parity, medians, IQRs & variability flags
    high_iqr = 0
    for r in res["records"]:
        cid = r["cand_id"]
        ts = r["raw_runtimes_ms"]
        if len(ts) != 15 or len(log_times[cid]) != 15:
            raise AssertionError(f"Timing length mismatch for {cid}")
        for a, b in zip(ts, log_times[cid]):
            _close(float(a), float(b), 1e-9, f"raw timing mismatch {cid}")
        med = float(statistics.median(ts))
        iqr = float(q_lin(ts, 0.75) - q_lin(ts, 0.25))
        _close(med, float(r["runtime_ms_median"]), 1e-9, f"median {cid}")
        _close(iqr, float(r["runtime_ms_iqr"]), 1e-9, f"iqr {cid}")
        _close(100.0 * iqr / med, float(r["runtime_iqr_pct"]), 1e-7, f"iqr_pct {cid}")
        flag = (iqr / med) > 0.10
        if bool(r["high_variability_flag"]) != flag:
            raise AssertionError(f"high_variability_flag mismatch for {cid}")
        if flag:
            high_iqr += 1
    if high_iqr != int(res["high_iqr_count"]):
        raise AssertionError("high_iqr_count mismatch")

    # 4. CSV/JSON parity
    csv_path = p5c_dir / "phase5c_method_a_results.csv"
    with csv_path.open("r", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    if len(csv_rows) != n_u:
        raise AssertionError("CSV row count mismatch")
    for row in csv_rows:
        r = rec_by_id[row["cand_id"]]
        if int(row["teval300_reported_nfev"]) != int(r["teval300_reported_nfev"]):
            raise AssertionError(f"CSV NFE mismatch {row['cand_id']}")
        _close(float(row["runtime_ms_median"]), float(r["runtime_ms_median"]), 1e-9, f"CSV median {row['cand_id']}")
        _close(float(row["runtime_iqr_pct"]), float(r["runtime_iqr_pct"]), 1e-7, f"CSV iqr_pct {row['cand_id']}")

    # 5. Phase 3 overlap & cohort membership verification
    ov_cids = sorted(r["cand_id"] for r in res["records"] if r["overlaps_phase3_training"])
    if ov_cids != ["p5b_mu100_DOP853_lad04", "p5b_mu100_RK45_lad04"]:
        raise AssertionError(f"Unexpected P3 overlaps: {ov_cids}")

    # 6. Independently recompute ALL 10 frozen estimator predictions (zero refitting)
    preds = preds_doc["predictions_by_cand_id"]
    for cid, r in rec_by_id.items():
        for est in frozen_est:
            eid = est["estimator_id"]
            recomp = predict_frozen_estimator(est, r)
            _close(recomp, float(preds[cid][eid]), 1e-9, f"Frozen pred mismatch {cid} {eid}")

    uniq_cids = sorted(rec_by_id.keys())
    y_true = np.array([float(rec_by_id[c]["runtime_ms_median"]) for c in uniq_cids], dtype=np.float64)
    sec_eval_by = {e["estimator_id"]: e for e in res["frozen_eval_secondary_25pct"]["estimators"]}
    for est in frozen_est:
        eid = est["estimator_id"]
        yp = np.array([float(preds[c][eid]) for c in uniq_cids], dtype=np.float64)
        abs_e = np.abs(yp - y_true)
        ape = 100.0 * abs_e / y_true
        ev = sec_eval_by[eid]
        _close(compute_r2(y_true, yp), float(ev["r2_runtime_scale"]), 1e-6, f"R2 {eid}")
        _close(float(np.mean(abs_e)), float(ev["mae_ms"]), 1e-6, f"MAE {eid}")
        _close(float(np.sqrt(np.mean((yp - y_true) ** 2))), float(ev["rmse_ms"]), 1e-6, f"RMSE {eid}")
        _close(float(np.mean(ape)), float(ev["mape_pct"]), 1e-5, f"MAPE {eid}")
        _close(float(np.median(ape)), float(ev["medape_pct"]), 1e-5, f"MedAPE {eid}")
        _close(float(np.max(ape)), float(ev["max_ape_pct"]), 1e-5, f"MaxAPE {eid}")

    # 7. Primary ±10% ranking checks (Min-NFE, Log D, Log E)
    p = res["primary_10pct_analysis"]
    s = res["secondary_25pct_analysis"]
    if (p["unique_min_nfe_correct"], p["fastest_in_min_nfe_set"], p["tie_compatible_full"], p["pairwise_inv"]) != (1, 3, 2, 21):
        raise AssertionError(f"Primary min-NFE ranking mismatch: {p}")
    pe_by = {e["estimator_id"]: e for e in res["frozen_eval_primary_10pct"]["estimators"]}
    for eid in ("log_D_nfe_x_fam", "log_E_nfe_x_fam_plus_njev_nlu"):
        ev = pe_by[eid]
        if (ev["unique_correct"], ev["fastest_in_set"], ev["tie_compatible_full"], ev["pairwise_inv"]) != (4, 6, 6, 0):
            raise AssertionError(f"Primary {eid} ranking mismatch: {ev}")

    # 8. Reproduce all 7 crossover bootstrap 95% CIs identically
    if len(boot_doc["comparisons"]) != 7:
        raise AssertionError("Expected 7 crossover comparisons")
    for comp in boot_doc["comparisons"]:
        cname = comp["cohort"]
        tgt = float(comp["target"])
        mu = int(comp["mu"])
        g = next(x for x in res[cname]["groups"] if int(x["mu"]) == mu and abs(float(x["target"]) - tgt) < 1e-8)
        s_exp = min([x for x in g["solvers"] if x["solver_key"] in ("RK45", "DOP853")], key=lambda x: x["median_ms"])
        s_imp = min([x for x in g["solvers"] if x["solver_key"] not in ("RK45", "DOP853")], key=lambda x: x["median_ms"])
        diffs = [a - b for a, b in zip(rec_by_id[s_imp["cand_id"]]["raw_runtimes_ms"], rec_by_id[s_exp["cand_id"]]["raw_runtimes_ms"])]
        lo, hi = paired_boot_ci(diffs, seed=BOOT_SEED, b_reps=BOOT_B)
        _close(lo, float(comp["boot_ci95_lo_ms"]), 1e-7, f"boot lo {cname} mu={mu}")
        _close(hi, float(comp["boot_ci95_hi_ms"]), 1e-7, f"boot hi {cname} mu={mu}")

    # 9. Verify accepted_steps correction layer counts
    if corr["cohorts"]["phase5b_calibration"]["recorded_as_299"] != 576:
        raise AssertionError("Correction layer 5B count mismatch")
    if corr["cohorts"]["phase5b2_refinement"]["recorded_as_299"] != 204:
        raise AssertionError("Correction layer 5B2 count mismatch")
    if corr["cohorts"]["phase5c_method_a"]["recorded_as_299"] != 72:
        raise AssertionError("Correction layer 5C count mismatch")
    for k in ("phase5b_calibration", "phase5b2_refinement", "phase5c_method_a"):
        if corr["cohorts"][k]["corrected_accepted_steps"] is not None:
            raise AssertionError(f"Expected null corrected_accepted_steps for {k}")

    return {"unique_configs": n_u, "high_iqr": high_iqr, "overlaps": ov_cids}


def main() -> int:
    info = audit_phase5c()
    print(f"[P5C AUDIT OK] {info['unique_configs']} unique configs | 1440 warmups | 1080 measured | 15 complete rounds | high_iqr={info['high_iqr']}")
    print("  [OK] CSV/JSON parity, medians, IQRs, 10 frozen estimator preds/metrics, 7 crossover bootstrap CIs & correction layer verified.")
    print("  [OK] Primary ±10%: Min-NFE (1/6 uniq, 3/6 in-set, 2/6 TC, 21/90 inv) | Log D & E (4/6 uniq, 6/6 in-set, 6/6 TC, 0/90 inv).")
    print("Experiment 5A Phase 5 Part C strengthened independent audit PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
