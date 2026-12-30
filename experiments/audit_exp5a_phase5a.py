"""Independent Read-Only Audit for Experiment 5A Phase 5 Part A (Original + Nested 1x/2x/4x/8x Refinement)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORIG_JSON = ROOT / "experiments" / "logs" / "exp5a" / "phase5a_accuracy_validation" / "phase5a_accuracy_results.json"
REF_JSON = ROOT / "experiments" / "logs" / "exp5a" / "phase5a_refinement_4x" / "phase5a_refinement_4x_results.json"
REF_SHA = ROOT / "experiments" / "logs" / "exp5a" / "phase5a_refinement_4x" / "checksums.sha256"


def main() -> int:
    # 1. Strict JSON check on both outputs
    for jp in (ORIG_JSON, REF_JSON):
        bad = []
        json.loads(jp.read_text(encoding="utf-8"), parse_constant=lambda t: bad.append(t))
        assert not bad, f"Non-standard JSON token in {jp}: {bad}"

    # 2. Checksum verification for refinement JSON
    expected_sha = REF_SHA.read_text(encoding="utf-8").split()[0]
    actual_sha = hashlib.sha256(REF_JSON.read_bytes()).hexdigest()
    assert actual_sha == expected_sha, f"SHA mismatch: {actual_sha} != {expected_sha}"

    # 3. Verify original Phase 5A outputs
    orig = json.loads(ORIG_JSON.read_text(encoding="utf-8"))
    assert orig["config_count"] == 48
    for mu_s, rr in orig["reference_validation"].items():
        assert rr["status"] == "VALIDATED", f"Ref mu={mu_s} not validated"
        assert rr["uniform_128k_trapz_rel_l2"] < 1e-9 and rr["trans_trapz_rel_l2"] < 1e-9
    assert sum(1 for r in orig["records"] if r["trapz_converged"]) == 34

    # 4. Verify nested 1x/2x/4x/(8x) refinement outputs
    ref = json.loads(REF_JSON.read_text(encoding="utf-8"))
    assert ref["config_count"] == 48
    assert ref["converged_2_doublings_count"] == 48
    assert ref["used_8x_count"] == 12
    for r in ref["records"]:
        assert r["converged_2_doublings"] is True
        assert r["pts_2x"] > r["pts_1x"] and r["pts_4x"] > r["pts_2x"]
        if r["pts_8x"] is not None:
            assert r["pts_8x"] > r["pts_4x"]
            assert r["rc_2x_to_4x_pct"] < 1.0 and r["rc_4x_to_8x_pct"] < 1.0
        else:
            assert r["rc_1x_to_2x_pct"] < 1.0 and r["rc_2x_to_4x_pct"] < 1.0

    # 5. Verify BDF mu=100 phase decomposition finite & clean (no extrapolation blow-up)
    bd = ref["bdf_mu100_phase_diagnostics"]
    assert math.isfinite(bd["optimal_global_shift_40k_err"]) and bd["optimal_global_shift_40k_err"] < 0.10
    assert math.isfinite(bd["per_jump_locally_aligned_mean_err"]) and bd["per_jump_locally_aligned_mean_err"] < 0.30

    # 6. Verify mu=100 primary DOP853 < RK45 inversion exceeds refinement uncertainty
    rk100 = next(x for x in ref["rankings_8_groups"] if x["mu"] == 100 and x["tol_tier"] == "primary")
    assert rk100["order"].index("DOP853") < rk100["order"].index("RK45")
    g = next(x for x in rk100["adjacent_gaps"] if x["pair"] == "DOP853 < RK45")
    assert g["gap_exceeds_uncertainty"] is True and g["gap_pct"] > 5.0

    print("[ORIG OK] 4/4 refs VALIDATED (<1e-9), 34/48 uniform 128k trapz converged.")
    print("[4X/8X OK] 48/48 converged across 2 consecutive exact doublings (12 used 8x).")
    print(f"[BDF μ=100 OK] opt_global_shift_err={100*bd['optimal_global_shift_40k_err']:.2f}%, mean_zc_err={100*bd['mean_zc_aligned_40k_err']:.2f}%.")
    print(f"[RANKING OK] μ=100 primary DOP853 < RK45 gap={g['gap_pct']:.2f}% >> unc={g['combined_refinement_unc_pct']:.4f}%.")
    print("Experiment 5A Phase 5 Part A independent audit PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
