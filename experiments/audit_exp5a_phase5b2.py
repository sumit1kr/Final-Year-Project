"""Independent Read-Only Audit for Experiment 5A Phase 5 Part B2 Refinement & Manifests."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B2_DIR = ROOT / "experiments" / "logs" / "exp5a" / "phase5b2_refinement"
ORIG_B_JSON = ROOT / "experiments" / "logs" / "exp5a" / "phase5b_calibration" / "phase5b_calibration_results.json"
FROZEN_EST = ROOT / "experiments" / "logs" / "exp5a" / "phase4_frozen_estimators" / "frozen_phase4_estimators.json"
FROZEN_EST_SHA = ROOT / "experiments" / "logs" / "exp5a" / "phase4_frozen_estimators" / "frozen_phase4_estimators.sha256"


def main() -> int:
    # 1. Verify strict JSON & SHA sidecars
    for jname, sname in (
        ("frozen_phase5b2_protocol.json", "frozen_phase5b2_protocol.sha256"),
        ("phase5b2_refinement_results.json", "checksums.sha256"),
        ("candidate_manifests.json", "candidate_manifests.sha256"),
    ):
        jp, sp = B2_DIR / jname, B2_DIR / sname
        bad = []
        json.loads(jp.read_text(encoding="utf-8"), parse_constant=lambda t: bad.append(t))
        assert not bad, f"Non-standard JSON token in {jname}: {bad}"
        exp_sha = sp.read_text(encoding="utf-8").split()[0]
        act_sha = hashlib.sha256(jp.read_bytes()).hexdigest()
        assert act_sha == exp_sha, f"SHA mismatch {jname}: {act_sha} != {exp_sha}"

    # 2. Verify frozen Phase 4 estimator untouched
    exp_f = FROZEN_EST_SHA.read_text(encoding="utf-8").split()[0]
    assert hashlib.sha256(FROZEN_EST.read_bytes()).hexdigest() == exp_f

    # 3. Verify original 576 candidates preserved untouched
    orig = json.loads(ORIG_B_JSON.read_text(encoding="utf-8"))
    b2 = json.loads((B2_DIR / "phase5b2_refinement_results.json").read_text(encoding="utf-8"))
    assert orig["total_candidate_count"] == 576
    assert b2["orig_candidates_preserved"] == 576
    assert b2["total_pool_candidates"] == 576 + b2["b2_new_candidates"]

    # 4. Verify every selected candidate in ±10% and ±25% satisfies convergence & band strictly
    pool = {c["cand_id"]: c for c in orig["candidates"] + b2["b2_candidates"]}
    for band, key in ((0.10, "after_matches_10pct"), (0.25, "after_matches_25pct")):
        for grp in b2[key]:
            tgt = float(grp["target"])
            assert len(grp["selected"]) == grp["matched_count"]
            for sk, sel in grp["selected"].items():
                c = pool[sel["cand_id"]]
                assert c["status"] == "SUCCESS" and c["converged_2_doublings"] is True
                assert abs(c["tr_err"] - tgt) / tgt <= band + 1e-12
                assert math.isclose(c["tr_err"], sel["tr_err"], rel_tol=1e-12)

    print(f"[B2 OK] orig=576 preserved, new={b2['b2_new_candidates']}, pool={b2['total_pool_candidates']}")
    print(f"[COVERAGE] before ±10%={b2['before_complete_6_10pct']}/20 -> after ±10%={b2['after_complete_6_10pct']}/20 | ±25%={b2['after_complete_6_25pct']}/20 | budget={b2['after_complete_6_budget']}/20")
    ba = b2["bdf_mu100_global_alignment_refinement"]
    print(f"[BDF ALIGN] 4x={100*ba['by_mult']['4x']['opt_global_shift']:.2f}% 8x={100*ba['by_mult']['8x']['opt_global_shift']:.2f}% rc48={ba['rc_4x_to_8x_pct']:.2f}% -> {ba['status']}")
    print("Experiment 5A Phase 5 Part B2 independent audit PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
