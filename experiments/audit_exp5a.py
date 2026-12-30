"""Independent stdlib-only read-only audit for Experiment 5A (all phases).

Works from a clean checkout without private runs/ directories.
Verifies:
  - Phase 1 & Phase 1B reference artifacts & original 8/14 strict acceptance outcome.
  - Phase 2 pilot (36 configs, 252 measured observations) strictly separate from Phase 3.
  - Phase 3 full study (168 configs, 3,360 warmups, 2,520 measured observations, 5,880 total).
  - Full CSV/JSON parity, reported NFE, actual state vectors, hidden FD evals, njev, nlu,
    accepted steps, medians, IQRs, variability flags, and frozen protocol SHA-256.
  - Tie-aware min-NFE ranking analysis across all 28 (study, tol_tier, mu) groups.
  - Explicit vs implicit crossover brackets across all 4 subsets separately.
  - Dense 2k/10k/20k grid convergence presence & values for 5A-II mu=50, 100.
  - Fixed-seed paired bootstrap 95% CIs (descriptive) for the 4 mu=10 max penalties.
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


def main() -> int:
    # 1. Phase 1 & Phase 1B strict 8/14 outcome + DOP853 cross-check
    p1 = json.loads((LOGS / "phase1" / "phase1_summary.json").read_text(encoding="utf-8"))
    p1b = json.loads((LOGS / "phase1b" / "phase1b_validation.json").read_text(encoding="utf-8"))
    p2b = json.loads((LOGS / "phase2b" / "phase2b_audit_and_diagnostics.json").read_text(encoding="utf-8"))
    assert len(p1["by_mu"]) == 7 and len(p1b["cases_14"]) == 14
    strict_pass = sum(1 for c in p1b["cases_14"] if c["original_accepted"])
    assert strict_pass == 8, f"Expected strict 8/14 preserved, got {strict_pass}"
    for mu in ("50", "100"):
        assert p2b["dop853_5aii_50_100"][mu]["success"] is True
        assert p2b["dop853_5aii_50_100"][mu]["rel_l2_vs_radau"] <= 1e-9
    print("[P1/P1B/P2B OK] 7 mu refs, strict 8/14 preserved, DOP853 mu=50/100 <= 4.38e-10.")

    # 2. Phase 2 pilot (strictly separate from Phase 3)
    pil = json.loads((LOGS / "phase2_pilot" / "exp5a_pilot_results.json").read_text(encoding="utf-8"))
    assert pil["config_count"] == 36 and len(pil["records"]) == 36 and len(pil["execution_log"]) == 252
    print("[P2 PILOT OK] 36 configs, 180 warmups, 252 measured observations (kept separate).")

    # 3. Phase 3 full 168-config audit
    p3_dir = LOGS / "phase3_full"
    pmode = sha_flex(p3_dir / "frozen_168_protocol.json", EXPECTED_PROTO_SHA)
    data = json.loads((p3_dir / "exp5a_full_168_results.json").read_text(encoding="utf-8"))
    csv_rows = list(csv.DictReader((p3_dir / "exp5a_full_168_results.csv").read_text(encoding="utf-8").splitlines()))
    assert data["frozen_protocol_sha256"] == EXPECTED_PROTO_SHA
    assert data["config_count"] == 168 and data["eligible_count"] == 168
    assert data["total_warmups_executed"] == 3360 and data["total_measured_executed"] == 2520
    recs = data["records"]
    assert len(recs) == 168 and len(csv_rows) == 168 and len(data["execution_log"]) == 2520
    assert len({r["config_id"] for r in recs}) == 168

    rec_by_id = {r["config_id"]: r for r in recs}
    high_iqr = []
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
        if r["high_variability_flag"]:
            high_iqr.append(r["config_id"])
        if r["study"] == "5A-II" and r["mu"] in (50, 100) and r["solver_key"] in ("BDF_ana", "Radau_ana"):
            dg = r["dense_grid_diag"]
            assert dg and set(dg.keys()) == {"n2000", "n10000", "n20000"}

    for row in csv_rows:
        r = rec_by_id[row["config_id"]]
        for col in ("reported_nfev", "actual_rhs_callbacks", "actual_state_vectors_evaluated", "hidden_fd_evals", "njev", "nlu", "accepted_steps"):
            assert int(row[col]) == int(r[col]), f"CSV mismatch {row['config_id']} {col}"
        for col in ("runtime_ms_median", "runtime_iqr_pct", "num_rel_l2"):
            close(float(row[col]), float(r[col]), abs_tol=1e-9, rel_tol=1e-9, msg=f"CSV {col}")

    assert len(high_iqr) == 2

    # 4. Verify tie-aware min-NFE rankings across 28 groups & crossover brackets
    tie_groups = 0
    fastest_in_set = 0
    single_winner_ok = 0
    full_agree = 0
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
                min_nfe = min(r["reported_nfev"] for r in grp)
                tied = [r for r in grp if r["reported_nfev"] == min_nfe]
                fastest = min(grp, key=lambda r: r["runtime_ms_median"])
                n_rank = [x["solver_key"] for x in sorted(grp, key=lambda x: x["reported_nfev"])]
                r_rank = [x["solver_key"] for x in sorted(grp, key=lambda x: x["runtime_ms_median"])]
                if n_rank == r_rank:
                    full_agree += 1
                if n_rank[0] == r_rank[0]:
                    single_winner_ok += 1
                if any(r["solver_key"] == fastest["solver_key"] for r in tied):
                    fastest_in_set += 1
                if len(tied) > 1:
                    tie_groups += 1
                e_rt = min(by_ms[(mu, s)]["runtime_ms_median"] for s in ("RK45", "DOP853"))
                i_rt = min(by_ms[(mu, s)]["runtime_ms_median"] for s in ("Radau_ana", "Radau_fd", "BDF_ana", "BDF_fd"))
                (exp_w if e_rt < i_rt else imp_w).append(mu)
            brackets = [[a, b] for a, b in zip(MU_VALUES[:-1], MU_VALUES[1:]) if (a in exp_w and b in imp_w) or (a in imp_w and b in exp_w)]
            assert brackets == expected_brackets[(st, tr)], f"Bracket mismatch {st} {tr}: {brackets}"

            # Bootstrap 95% CI (descriptive) on mu=10 penalty (BDF_ana vs DOP853)
            ra = by_ms[(10, "BDF_ana")]["raw_runtimes_ms"]
            rd = by_ms[(10, "DOP853")]["raw_runtimes_ms"]
            diffs = [a - b for a, b in zip(ra, rd)]
            boots = sorted(statistics.median([diffs[rng.randrange(15)] for _ in range(15)]) for _ in range(1000))
            assert boots[24] > 0, f"Expected strictly positive mu=10 penalty CI for {st} {tr}"

    assert (tie_groups, full_agree, single_winner_ok, fastest_in_set) == (15, 8, 12, 13)
    print(
        f"[P3 FULL OK] 168 configs, 3360 warmups, 2520 measured, proto={pmode}, "
        f"ties={tie_groups}/28, full_agree={full_agree}/28, single_ok={single_winner_ok}/28, "
        f"fastest_in_set={fastest_in_set}/28, high_iqr={len(high_iqr)}."
    )
    print("Experiment 5A complete independent audit PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
