"""Independent Read-Only Audit for Experiment 5A Phase 5 Part B Calibration."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTO_JSON = ROOT / "experiments" / "logs" / "exp5a" / "phase5b_calibration" / "frozen_phase5b_protocol.json"
PROTO_SHA = ROOT / "experiments" / "logs" / "exp5a" / "phase5b_calibration" / "frozen_phase5b_protocol.sha256"
RES_JSON = ROOT / "experiments" / "logs" / "exp5a" / "phase5b_calibration" / "phase5b_calibration_results.json"
RES_SHA = ROOT / "experiments" / "logs" / "exp5a" / "phase5b_calibration" / "checksums.sha256"


def main() -> int:
    # 1. Strict JSON parsing & checksums
    for jp, sp in ((PROTO_JSON, PROTO_SHA), (RES_JSON, RES_SHA)):
        bad = []
        json.loads(jp.read_text(encoding="utf-8"), parse_constant=lambda t: bad.append(t))
        assert not bad, f"Non-standard JSON token in {jp}: {bad}"
        exp_sha = sp.read_text(encoding="utf-8").split()[0]
        act_sha = hashlib.sha256(jp.read_bytes()).hexdigest()
        assert act_sha == exp_sha, f"SHA mismatch for {jp}: {act_sha} != {exp_sha}"

    res = json.loads(RES_JSON.read_text(encoding="utf-8"))
    assert res["initial_ladder_count"] == 288
    assert res["total_candidate_count"] == res["initial_ladder_count"] + res["bisection_count"]

    # 2. Verify every selected candidate in ±10% and ±25% satisfies convergence & band strictly
    cands_by_id = {c["cand_id"]: c for c in res["candidates"]}
    for band, key in ((0.10, "matches_primary_10pct"), (0.25, "matches_secondary_25pct")):
        for grp in res[key]:
            tgt = float(grp["target"])
            assert len(grp["selected"]) == grp["matched_count"]
            for sk, sel in grp["selected"].items():
                c = cands_by_id[sel["cand_id"]]
                assert c["status"] == "SUCCESS" and c["converged_2_doublings"] is True
                assert abs(c["tr_err"] - tgt) / tgt <= band + 1e-12
                assert math.isclose(c["tr_err"], sel["tr_err"], rel_tol=1e-12)

    print(f"[PROTO & SHA OK] ladder={res['initial_ladder_count']}, bisect={res['bisection_count']}, total={res['total_candidate_count']}")
    print(f"[MATCH OK] ±10% complete={res['complete_6_primary_10pct']}/20 | ±25% complete={res['complete_6_secondary_25pct']}/20 | budget(err<=T)={res['complete_6_budget_eligible']}/20")
    print("Experiment 5A Phase 5 Part B independent audit PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
