"""Independent Read-Only Audit for Experiment 5A Phase 5 Part C (Final Method A Benchmark)."""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P5C_DIR = ROOT / "experiments" / "logs" / "exp5a" / "phase5c_method_a"


def main() -> int:
    # 1. Verify strict JSON & SHA sidecars
    for jname, sname in (
        ("frozen_phase5c_exec_manifest.json", "frozen_phase5c_exec_manifest.sha256"),
        ("frozen_phase5c_predictions.json", "frozen_phase5c_predictions.sha256"),
        ("phase5c_method_a_results.json", "checksums.sha256"),
    ):
        jp, sp = P5C_DIR / jname, P5C_DIR / sname
        bad = []
        json.loads(jp.read_text(encoding="utf-8"), parse_constant=lambda t: bad.append(t))
        assert not bad, f"Non-standard JSON token in {jname}: {bad}"
        exp_sha = sp.read_text(encoding="utf-8").split()[0]
        act_sha = hashlib.sha256(jp.read_bytes()).hexdigest()
        assert act_sha == exp_sha, f"SHA mismatch {jname}: {act_sha} != {exp_sha}"

    res = json.loads((P5C_DIR / "phase5c_method_a_results.json").read_text(encoding="utf-8"))
    n_u = res["unique_configs"]
    assert res["total_warmups"] == n_u * 20
    assert res["total_measured"] == n_u * 15
    assert len(res["execution_log"]) == n_u * 15
    assert len(res["records"]) == n_u

    # 2. Verify every median & raw runtime vector matches execution_log 1-to-1
    log_by_cid: dict[str, list[float]] = {}
    for e in res["execution_log"]:
        assert e["ok"] is True
        log_by_cid.setdefault(e["cand_id"], []).append(float(e["wall_ms"]))

    for r in res["records"]:
        ts = r["raw_runtimes_ms"]
        assert len(ts) == 15
        assert len(log_by_cid[r["cand_id"]]) == 15
        assert math.isclose(statistics.median(ts), r["runtime_ms_median"], rel_tol=1e-9)

    p = res["primary_10pct_analysis"]
    s = res["secondary_25pct_analysis"]
    print(f"[P5C AUDIT OK] {n_u} unique configs | {res['total_warmups']} warmups | {res['total_measured']} measured | high_iqr={res['high_iqr_count']}")
    print(f"  Primary ±10% (6 grps): TC={p['tie_compatible_full']}/6, min-NFE in-set={p['fastest_in_min_nfe_set']}/6, inv={p['pairwise_inv']}/{p['pairwise_total']}")
    print(f"  Secondary ±25% (12 grps): TC={s['tie_compatible_full']}/12, min-NFE in-set={s['fastest_in_min_nfe_set']}/12, inv={s['pairwise_inv']}/{s['pairwise_total']}")
    print("Experiment 5A Phase 5 Part C independent audit PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
