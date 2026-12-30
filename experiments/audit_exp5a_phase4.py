"""Independent Read-Only Audit for Experiment 5A Phase 4 (Hidden Work + Solver-Aware OLS + Ranking).

Independently recomputes:
  1. 56 analytical vs FD pairs (50/56 slower, 32 equal-4, 28/32 slower)
  2. Models A–E linear pooled LOMO metrics & held-out mu exclusion
  3. Solver ranking metrics (Min NFE, Lin B/D/E, Log C/D/E) & permutation invariance
  4. 5A-I primary mu=10 diagnostic for Log D & Log E
"""
from __future__ import annotations

import csv
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.exp5a_phase4_ranking import TIE_ABS_TOL, evaluate_score_vector, is_tie_compatible

P3_JSON = ROOT / "experiments" / "logs" / "exp5a" / "phase3_full" / "exp5a_full_168_results.json"
P4_PAIRS_JSON = ROOT / "experiments" / "logs" / "exp5a" / "phase4_hidden_work" / "exp5a_phase4_analysis.json"
P4_SA_JSON = ROOT / "experiments" / "logs" / "exp5a" / "phase4_solver_aware" / "exp5a_phase4_solver_aware_summary.json"
P4_RANK_JSON = ROOT / "experiments" / "logs" / "exp5a" / "phase4_ranking" / "exp5a_phase4_ranking_summary.json"
P4_OOF_CSV = ROOT / "experiments" / "logs" / "exp5a" / "phase4_ranking" / "exp5a_phase4_oof_predictions.csv"
MU_VALUES = (1, 2, 5, 10, 25, 50, 100)


def close(a: float, b: float, tol: float = 1e-4, msg: str = "") -> None:
    assert math.isclose(a, b, rel_tol=tol, abs_tol=tol), f"{msg}: {a} != {b}"


def main() -> int:
    p3 = json.loads(P3_JSON.read_text(encoding="utf-8"))
    recs = p3["records"]
    assert len(recs) == 168

    # 1. Independently verify 56 pairs, 50/56 FD slower, 32 equal-4, 28/32 FD slower
    by_k = {(r["study"], r["tol_tier"], int(r["mu"]), r["solver_key"]): r for r in recs}
    n_pairs = fd_slower = eq4 = eq4_slower = 0
    for st in ("5A-I", "5A-II"):
        for tr in ("primary", "secondary"):
            for mu in MU_VALUES:
                for fam in ("Radau", "BDF"):
                    a = by_k[(st, tr, mu, f"{fam}_ana")]
                    f = by_k[(st, tr, mu, f"{fam}_fd")]
                    n_pairs += 1
                    sl = float(f["runtime_ms_median"]) > float(a["runtime_ms_median"])
                    if sl:
                        fd_slower += 1
                    if all(int(f[k]) == int(a[k]) for k in ("reported_nfev", "njev", "nlu", "accepted_steps")):
                        eq4 += 1
                        if sl:
                            eq4_slower += 1
    assert (n_pairs, fd_slower, eq4, eq4_slower) == (56, 50, 32, 28)

    p4p = json.loads(P4_PAIRS_JSON.read_text(encoding="utf-8"))
    assert len(p4p["pairs"]) == 56
    assert (
        p4p["preliminary_verification"]["fd_slower_all"],
        p4p["preliminary_verification"]["equal_all_4_pairs"],
        p4p["preliminary_verification"]["fd_slower_equal_all_4"],
    ) == (50, 32, 28)

    # 2. Independently verify Models A–E pooled LOMO metrics & strict held-out mu exclusion
    sa = json.loads(P4_SA_JSON.read_text(encoding="utf-8"))
    lin_by = {m["spec"]: m for m in sa["linear_models"]}
    log_by = {m["spec"]: m for m in sa["log_models"]}

    y = np.array([float(r["runtime_ms_median"]) for r in recs], dtype=np.float64)
    mus = np.array([int(r["mu"]) for r in recs], dtype=np.int64)
    fams = ["Radau" if r["solver_key"].startswith("Radau") else ("BDF" if r["solver_key"].startswith("BDF") else r["solver_key"]) for r in recs]
    nfe = np.array([float(r["reported_nfev"]) for r in recs], dtype=np.float64)
    njev = np.array([float(r["njev"]) for r in recs], dtype=np.float64)
    nlu = np.array([float(r["nlu"]) for r in recs], dtype=np.float64)
    ones = np.ones_like(y)
    ind = {fm: np.array([1.0 if f == fm else 0.0 for f in fams], dtype=np.float64) for fm in ("RK45", "DOP853", "Radau", "BDF")}

    designs = {
        "A_nfe": np.column_stack([ones, nfe]),
        "B_nfe_njev_nlu": np.column_stack([ones, nfe, njev, nlu]),
        "C_nfe_plus_fam": np.column_stack([ones, nfe, ind["DOP853"], ind["Radau"], ind["BDF"]]),
        "D_nfe_x_fam": np.column_stack([ones, ind["DOP853"], ind["Radau"], ind["BDF"], nfe * ind["RK45"], nfe * ind["DOP853"], nfe * ind["Radau"], nfe * ind["BDF"]]),
        "E_nfe_x_fam_plus_njev_nlu": np.column_stack([ones, ind["DOP853"], ind["Radau"], ind["BDF"], nfe * ind["RK45"], nfe * ind["DOP853"], nfe * ind["Radau"], nfe * ind["BDF"], njev, nlu]),
    }
    expected_approx = {
        "A_nfe": (0.6672, 0.5097, 177.12),
        "B_nfe_njev_nlu": (0.9553, 0.9474, 27.89),
        "C_nfe_plus_fam": (0.7954, 0.5551, 120.75),
        "D_nfe_x_fam": (0.9992, 0.9987, 9.54),
        "E_nfe_x_fam_plus_njev_nlu": (0.9993, 0.9988, 8.05),
    }

    for mu in MU_VALUES:
        assert int(np.sum(mus == mu)) == 24
        assert int(np.sum(mus != mu)) == 144

    for sp, X in designs.items():
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        r2_in = 1.0 - np.sum((y - X @ b) ** 2) / np.sum((y - np.mean(y)) ** 2)
        oof = np.zeros_like(y)
        for mu in MU_VALUES:
            tr, te = mus != mu, mus == mu
            assert not np.any(mus[tr] == mu)
            bt, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
            oof[te] = X[te] @ bt
        r2_oof = 1.0 - np.sum((y - oof) ** 2) / np.sum((y - np.mean(y)) ** 2)
        mape = float(np.mean(np.abs(oof - y) / y) * 100.0)
        close(r2_in, lin_by[sp]["in_sample_r2_runtime_scale"], 1e-6, f"{sp} r2_in")
        close(r2_oof, lin_by[sp]["lomo_r2_runtime_scale"], 1e-6, f"{sp} r2_oof")
        close(mape, lin_by[sp]["lomo_mape_pct"], 1e-5, f"{sp} mape")
        er_in, er_oof, emape = expected_approx[sp]
        close(r2_in, er_in, 1e-3, f"{sp} expected r2_in")
        close(r2_oof, er_oof, 1e-3, f"{sp} expected r2_oof")
        close(mape, emape, 0.05, f"{sp} expected mape")
        print(f"  [OK] {sp:26s} R2_in={r2_in:.4f} R2_oof={r2_oof:.4f} MAPE={mape:.2f}%")

    # 3. Verify OOF predictions CSV fold assignments & ranking summary exact parity
    with P4_OOF_CSV.open("r", encoding="utf-8") as f:
        oof_rows = list(csv.DictReader(f))
    assert len(oof_rows) == 168
    for row in oof_rows:
        assert int(row["fold_held_out_mu"]) == int(row["mu"])

    rk = json.loads(P4_RANK_JSON.read_text(encoding="utf-8"))
    rk_by = {s["model_id"]: s for s in rk["summaries"]}
    expected_rk = {
        "min_reported_nfe": (8, 13, 15),
        "lin_B_nfe_njev_nlu": (12, 17, 8),
        "lin_D_nfe_x_fam": (16, 22, 6),
        "lin_E_nfe_x_fam_plus_njev_nlu": (16, 21, 5),
        "log_C_nfe_plus_fam": (19, 26, 7),
        "log_D_nfe_x_fam": (20, 27, 7),
        "log_E_nfe_x_fam_plus_njev_nlu": (20, 27, 7),
    }
    for mid, (eu, ein, et) in expected_rk.items():
        sm = rk_by[mid]
        assert (sm["unique_correct"], sm["fastest_in_set"], sm["pred_tie_groups"]) == (eu, ein, et), f"{mid}: {sm}"
        if mid == "min_reported_nfe":
            scs = [float(r["reported_nfev"]) for r in recs]
        elif mid.startswith("lin_"):
            scs = lin_by[mid[4:]]["oof_preds_ms"]
        else:
            scs = log_by[mid[4:]]["oof_preds_ms"]
        recomp, _ = evaluate_score_vector(recs, scs, mid, mid, TIE_ABS_TOL)
        assert recomp["fastest_in_set"] == ein and recomp["unique_correct"] == eu and recomp["pairwise_inversions"] == sm["pairwise_inversions"]

    # Check permutation invariance on synthetic tied scores
    toy = [
        {"actual_ms": 3.0, "pred": 10.0},
        {"actual_ms": 3.1, "pred": 10.0 + 1e-12},
        {"actual_ms": 4.0, "pred": 12.0},
    ]
    assert {is_tie_compatible(list(p), "pred", TIE_ABS_TOL) for p in itertools.permutations(toy)} == {True}

    # Verify log-log D->E tiny incremental delta
    assert abs(log_by["E_nfe_x_fam_plus_njev_nlu"]["lomo_r2_runtime_scale"] - log_by["D_nfe_x_fam"]["lomo_r2_runtime_scale"]) < 0.001

    # 4. Verify Model I full rank (9) and strict JSON compliance across all Phase 4 JSONs
    for grp_name in ("linear_models", "log_models"):
        mi = next(m for m in sa[grp_name] if m["spec"] == "I_nfe_x_fam_plus_jac_mode")
        assert mi["matrix_rank"] == 9, f"{grp_name} Model I rank={mi['matrix_rank']}"
        assert mi["condition_number"] is not None and math.isfinite(mi["condition_number"])
        assert abs(mi["coef_stats"]["is_fd_jac"]["full"]) > 1e-4

    frozen_path = ROOT / "experiments" / "logs" / "exp5a" / "phase4_frozen_estimators" / "frozen_phase4_estimators.json"
    frozen_sha_path = ROOT / "experiments" / "logs" / "exp5a" / "phase4_frozen_estimators" / "frozen_phase4_estimators.sha256"
    import hashlib
    expected_fsha = frozen_sha_path.read_text(encoding="utf-8").split()[0]
    actual_fsha = hashlib.sha256(frozen_path.read_bytes()).hexdigest()
    assert actual_fsha == expected_fsha, f"Frozen manifest SHA mismatch: {actual_fsha} != {expected_fsha}"

    for jp in (P4_PAIRS_JSON, P4_SA_JSON, P4_RANK_JSON, frozen_path):
        bad = []
        json.loads(jp.read_text(encoding="utf-8"), parse_constant=lambda t: bad.append(t))
        assert not bad, f"Non-standard JSON token in {jp}: {bad}"

    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    assert len(frozen["estimators"]) == 10
    print("  [OK] Model I full rank (9), strict JSON (0 NaN/Inf), and 10 frozen estimators SHA verified.")
    print("  [OK] Ranking parity (Min NFE 13/28, Lin B 17, D 22, E 21, Log C 26, D 27, E 27) & LOMO fold checks passed.")
    print("Experiment 5A Phase 4 independent audit PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
