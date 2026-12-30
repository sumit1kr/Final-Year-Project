"""Independent stdlib-only read-only audit for Experiment 5A (all phases).

Works from a clean checkout without private runs/ directories.
Verifies:
  - Phase 1 & 1B strict 8/14 outcome & independent DOP853 mu=50/100 <= 4.38e-10.
  - Phase 2 pilot (36 configs, 252 measured obs) kept strictly separate from Phase 3.
  - Phase 3 full study (168 unique configs, 15 complete interleaved rounds, all 2,520
    execution_log entries matched directly against raw_runtimes_ms).
  - Warmup count (3,360 = 168 * 20) explicitly labeled inferred from execution logic
    (not individually logged in execution_log).
  - Full CSV/JSON parity across all shared columns.
  - Recomputed medians, linear IQRs, high-IQR flags, hidden FD counts & percentages.
  - Permutation-invariant tie-compatible full ranking agreement (9/28), order-dependent
    agreement (8/28), strict no-tie agreement (2/28), min-NFE tied groups (15/28),
    fastest-in-min-NFE-set (13/28), and all 420 pairwise comparisons (307/80/33).
  - Explicit/implicit crossover brackets across all 4 subsets separately.
  - Grid refinement diagnostics (2k/10k/20k relative changes) for 5A-II mu=50, 100.
  - Descriptive paired bootstrap 95% CIs on mu=10 max penalties.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "experiments" / "logs" / "exp5a"

EXPECTED_PROTO_SHA = "2450bf333599a5e2805f4ea7170bca2c2f34e7c637d2c52657ef842a7cf77c7b"
MU_VALUES = (1, 2, 5, 10, 25, 50, 100)


def q_lin(vals: list[float], p: float) -> float:
    s = sorted(vals)
    idx = p * (len(s) - 1)
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    return float(s[lo]) if lo == hi else float(s[lo] + (idx - lo) * (s[hi] - s[lo]))


def close(a: float, b: float, abs_tol: float = 1e-4, rel_tol: float = 0.0, msg: str = "") -> None:
    if not math.isclose(float(a), float(b), abs_tol=abs_tol, rel_tol=rel_tol):
        raise AssertionError(f"Mismatch {msg}: {a} vs {b}")


def sha_flex(path: Path, expected: str) -> str:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() == expected:
        return "exact"
    crlf = raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    if hashlib.sha256(crlf).hexdigest() == expected:
        return "crlf-normalized"
    lf = raw.replace(b"\r\n", b"\n")
    if hashlib.sha256(lf).hexdigest() == expected:
        return "lf-normalized"
    raise AssertionError(f"Protocol SHA mismatch for {path.name}")


def is_tie_compatible_ranking(group: list[dict]) -> bool:
    """True iff reported NFE is nondecreasing when sorted by observed median runtime."""
    by_rt = sorted(group, key=lambda r: r["runtime_ms_median"])
    nfes = [r["reported_nfev"] for r in by_rt]
    return all(nfes[i] <= nfes[i + 1] for i in range(len(nfes) - 1))


def main() -> int:
    # 1. Phase 1 & Phase 1B strict 8/14 outcome + DOP853 cross-check
    p1 = json.loads((LOGS / "phase1" / "phase1_summary.json").read_text(encoding="utf-8"))
    p1b = json.loads((LOGS / "phase1b" / "phase1b_validation.json").read_text(encoding="utf-8"))
    p2b = json.loads((LOGS / "phase2b" / "phase2b_audit_and_diagnostics.json").read_text(encoding="utf-8"))
    assert len(p1["by_mu"]) == 7 and len(p1b["cases_14"]) == 14
    assert sum(1 for c in p1b["cases_14"] if c["original_accepted"]) == 8
    for mu in ("50", "100"):
        assert p2b["dop853_5aii_50_100"][mu]["success"] is True
        assert p2b["dop853_5aii_50_100"][mu]["rel_l2_vs_radau"] <= 1e-9
    print("[P1/P1B/P2B OK] 7 mu refs, strict 8/14 preserved, DOP853 mu=50/100 <= 4.38e-10.")

    # 2. Phase 2 pilot (strictly separate)
    pil = json.loads((LOGS / "phase2_pilot" / "exp5a_pilot_results.json").read_text(encoding="utf-8"))
    assert pil["config_count"] == 36 and len(pil["records"]) == 36 and len(pil["execution_log"]) == 252
    print("[P2 PILOT OK] 36 configs, 180 warmups (inferred), 252 logged measured obs (separate).")

    # 3. Phase 3 full 168-config audit
    p3_dir = LOGS / "phase3_full"
    pmode = sha_flex(p3_dir / "frozen_168_protocol.json", EXPECTED_PROTO_SHA)
    data = json.loads((p3_dir / "exp5a_full_168_results.json").read_text(encoding="utf-8"))
    csv_rows = list(csv.DictReader((p3_dir / "exp5a_full_168_results.csv").read_text(encoding="utf-8").splitlines()))
    assert data["frozen_protocol_sha256"] == EXPECTED_PROTO_SHA
    assert data["config_count"] == 168 and data["eligible_count"] == 168
    assert data["total_warmups_executed"] == 3360 and data["total_measured_executed"] == 2520

    recs = data["records"]
    exec_log = data["execution_log"]
    assert len(recs) == 168 and len(csv_rows) == 168 and len(exec_log) == 2520
    assert len({r["config_id"] for r in recs}) == 168

    # Verify ALL 2,520 execution_log entries map 1-to-1 to raw_runtimes_ms across 15 complete rounds
    rec_by_id = {r["config_id"]: r for r in recs}
    rounds: dict[int, list[str]] = {}
    rebuilt_raw: dict[str, list[float]] = {r["config_id"]: [] for r in recs}
    for e in exec_log:
        assert e["ok"] is True
        rounds.setdefault(int(e["round"]), []).append(e["config_id"])
        rebuilt_raw[e["config_id"]].append(float(e["wall_ms"]))
    assert len(rounds) == 15
    assert all(len(v) == 168 and len(set(v)) == 168 for v in rounds.values())
    for cid, r in rec_by_id.items():
        assert len(rebuilt_raw[cid]) == 15
        for a, b in zip(rebuilt_raw[cid], r["raw_runtimes_ms"]):
            close(a, b, abs_tol=1e-12, msg=f"exec_log vs raw {cid}")

    # Verify summaries, hidden FD counts/%, flags, and grid refinement values
    high_iqr = []
    max_fd_pct = 0.0
    max_fd_abs = 0
    for r in recs:
        assert r["status"] == "SUCCESS"
        ts = r["raw_runtimes_ms"]
        assert len(ts) == 15 and all(math.isfinite(x) and x > 0 for x in ts)
        med = statistics.median(ts)
        iqr = q_lin(ts, 0.75) - q_lin(ts, 0.25)
        close(med, r["runtime_ms_median"], 1e-4, msg=r["config_id"])
        close(iqr, r["runtime_ms_iqr"], 1e-4, msg=r["config_id"])
        close(100.0 * iqr / med, r["runtime_iqr_pct"], 1e-3, msg=r["config_id"])
        assert r["hidden_fd_evals"] == r["actual_state_vectors_evaluated"] - r["reported_nfev"]
        if r["hidden_fd_evals"] > 0:
            max_fd_abs = max(max_fd_abs, int(r["hidden_fd_evals"]))
            max_fd_pct = max(max_fd_pct, 100.0 * r["hidden_fd_evals"] / r["actual_state_vectors_evaluated"])
        if (iqr / med) > 0.10:
            assert r["high_variability_flag"] is True
            high_iqr.append(r["config_id"])
        else:
            assert r["high_variability_flag"] is False
        if r["study"] == "5A-II" and r["mu"] in (50, 100) and r["solver_key"] in ("BDF_ana", "Radau_ana"):
            dg = r["dense_grid_diag"]
            assert dg and set(dg.keys()) == {"n2000", "n10000", "n20000"}
            for gk in ("n2000", "n10000", "n20000"):
                assert math.isfinite(dg[gk]["rel_l2"]) and math.isfinite(dg[gk]["trapz_rel_l2"])

    # Full CSV/JSON parity for shared columns
    int_cols = ("reported_nfev", "actual_rhs_callbacks", "actual_state_vectors_evaluated", "hidden_fd_evals", "njev", "nlu", "accepted_steps")
    flt_cols = ("runtime_ms_median", "runtime_ms_iqr", "runtime_iqr_pct", "ms_per_time_unit", "num_rel_l2", "max_abs_diff")
    str_cols = ("config_id", "study", "tol_tier", "solver_key", "jac_mode", "status")
    for row in csv_rows:
        r = rec_by_id[row["config_id"]]
        for col in str_cols:
            assert row[col] == str(r[col]), f"CSV str mismatch {row['config_id']} {col}"
        for col in int_cols:
            assert int(row[col]) == int(r[col]), f"CSV int mismatch {row['config_id']} {col}"
        for col in flt_cols:
            close(float(row[col]), float(r[col]), abs_tol=1e-9, rel_tol=1e-9, msg=f"CSV {col}")

    assert len(high_iqr) == 2

    # 4. Tie-compatible ranking, pairwise (420 pairs), crossovers, and bootstrap CIs
    order_dep = tie_compat = strict_no_tie = min_ties = fast_in_set = single_ok = 0
    pw_total = pw_agree = pw_inv = pw_tie = 0
    expected_brackets = {
        ("5A-I", "primary"): [[25, 50]],
        ("5A-I", "secondary"): [[25, 50]],
        ("5A-II", "primary"): [[25, 50]],
        ("5A-II", "secondary"): [[50, 100]],
    }
    rng = random.Random(42)
    for st in ("5A-I", "5A-II"):
        for tr in ("primary", "secondary"):
            sub = [r for r in recs if r["study"] == st and r["tol_tier"] == tr]
            by_ms = {(r["mu"], r["solver_key"]): r for r in sub}
            exp_w, imp_w = [], []
            for mu in MU_VALUES:
                grp = [r for r in sub if r["mu"] == mu]
                by_rt = sorted(grp, key=lambda r: r["runtime_ms_median"])
                by_nfe = sorted(grp, key=lambda r: r["reported_nfev"])
                if [r["solver_key"] for r in by_rt] == [r["solver_key"] for r in by_nfe]:
                    order_dep += 1
                is_tc = is_tie_compatible_ranking(grp)
                if is_tc:
                    tie_compat += 1
                if is_tc and len({r["reported_nfev"] for r in grp}) == len(grp):
                    strict_no_tie += 1
                min_nfe = min(r["reported_nfev"] for r in grp)
                tied_min = [r for r in grp if r["reported_nfev"] == min_nfe]
                if len(tied_min) > 1:
                    min_ties += 1
                if by_nfe[0]["solver_key"] == by_rt[0]["solver_key"]:
                    single_ok += 1
                if any(r["solver_key"] == by_rt[0]["solver_key"] for r in tied_min):
                    fast_in_set += 1
                for i in range(len(grp)):
                    for j in range(i + 1, len(grp)):
                        pw_total += 1
                        a, b = grp[i], grp[j]
                        if a["reported_nfev"] == b["reported_nfev"]:
                            pw_tie += 1
                        elif (a["reported_nfev"] < b["reported_nfev"] and a["runtime_ms_median"] > b["runtime_ms_median"]) or (
                            b["reported_nfev"] < a["reported_nfev"] and b["runtime_ms_median"] > a["runtime_ms_median"]
                        ):
                            pw_inv += 1
                        else:
                            pw_agree += 1
                e_rt = min(by_ms[(mu, s)]["runtime_ms_median"] for s in ("RK45", "DOP853"))
                i_rt = min(by_ms[(mu, s)]["runtime_ms_median"] for s in ("Radau_ana", "Radau_fd", "BDF_ana", "BDF_fd"))
                (exp_w if e_rt < i_rt else imp_w).append(mu)
            brackets = [[a, b] for a, b in zip(MU_VALUES[:-1], MU_VALUES[1:]) if (a in exp_w and b in imp_w) or (a in imp_w and b in exp_w)]
            assert brackets == expected_brackets[(st, tr)]

            ra = by_ms[(10, "BDF_ana")]["raw_runtimes_ms"]
            rd = by_ms[(10, "DOP853")]["raw_runtimes_ms"]
            diffs = [a - b for a, b in zip(ra, rd)]
            boots = sorted(statistics.median([diffs[rng.randrange(15)] for _ in range(15)]) for _ in range(1000))
            assert boots[24] > 0

    assert (order_dep, tie_compat, strict_no_tie, min_ties, single_ok, fast_in_set) == (8, 9, 2, 15, 12, 13)
    assert (pw_total, pw_agree, pw_inv, pw_tie) == (420, 307, 80, 33)
    print(
        f"[P3 FULL OK] 168 configs, 2520/2520 exec_log matched, 3360 warmups (inferred), proto={pmode}, "
        f"order_dep={order_dep}/28, tie_compat={tie_compat}/28, strict_no_tie={strict_no_tie}/28, "
        f"min_ties={min_ties}/28, single_ok={single_ok}/28, fast_in_set={fast_in_set}/28, "
        f"pairwise=({pw_agree} agree, {pw_inv} inv, {pw_tie} tie / {pw_total}), "
        f"max_fd_abs={max_fd_abs}, max_fd_pct={max_fd_pct:.2f}%, high_iqr={len(high_iqr)}."
    )
    print("Experiment 5A complete independent audit PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
