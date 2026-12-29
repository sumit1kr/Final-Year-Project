"""Independent read-only audit for all five phases of Experiment 4B.

Covers Phases 1A, 1B, 2A, 2B, and 2C using only sanitized repository-relative
evidence under experiments/logs/exp4b/ and models/checkpoints/. Uses stdlib plus
optional numpy for direct .npz trajectory error recomputation.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "experiments" / "logs" / "exp4b"

EXPECTED_CHECKPOINTS = {
    "lv": "45beee209a40699ad196103d35396f3913154b8902b3954194d3048d147d5bcf",
    "fhn": "da8e631dae4bcccb1b681a446df20977b4504969e35c8a11a240e662397e51ac",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_manifest_flex(path: Path, expected: str) -> str:
    """Verify exact SHA-256; also tolerate CRLF<->LF checkout conversion."""
    raw = path.read_bytes()
    direct = hashlib.sha256(raw).hexdigest()
    if direct == expected:
        return "exact"
    crlf = raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    if hashlib.sha256(crlf).hexdigest() == expected:
        return "crlf-normalized"
    lf = raw.replace(b"\r\n", b"\n")
    if hashlib.sha256(lf).hexdigest() == expected:
        return "lf-normalized"
    raise AssertionError(f"Manifest hash mismatch for {path.name}: got {direct}, expected {expected}")


def quantile_linear(vals: list[float], p: float) -> float:
    s = sorted(vals)
    n = len(s)
    idx = p * (n - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (idx - lo) * (s[hi] - s[lo]))


def close(a: float, b: float, abs_tol: float = 1e-4, rel_tol: float = 0.0, msg: str = "") -> None:
    if not math.isclose(float(a), float(b), abs_tol=abs_tol, rel_tol=rel_tol):
        raise AssertionError(f"Mismatch {msg}: {a} vs {b} (abs_tol={abs_tol}, rel_tol={rel_tol})")


def check_nfe_identity(rec: dict, label: str) -> None:
    solver = rec["solver_name"]
    interp = rec.get("interp")
    total = int(rec["total_measured_nfe"])
    if solver == "rk4":
        steps = int(rec["actual_internal_steps"])
        pts = int(rec["output_grid_length"])
        integ = int(rec["integration_nfe"])
        inter = int(rec["interpolation_nfe"])
        assert integ == 4 * steps, f"{label}: rk4 integration_nfe {integ} != 4*{steps}"
        if interp == "linear":
            assert inter == 0, f"{label}: rk4 linear interp_nfe {inter} != 0"
            assert total == 4 * steps, f"{label}: rk4 linear total_nfe {total} != 4*{steps}"
        elif interp == "cubic":
            assert inter == pts - 1, f"{label}: rk4 cubic interp_nfe {inter} != {pts - 1}"
            assert total == 4 * steps + (pts - 1), f"{label}: rk4 cubic total_nfe {total} != {4*steps+pts-1}"
        else:
            raise AssertionError(f"{label}: unexpected rk4 interp={interp}")
    elif solver == "dopri5":
        acc, rej = int(rec["accepted_steps"]), int(rec["rejected_steps"])
        exp = 2 + 6 * (acc + rej)
        assert total == exp, f"{label}: dopri5 total_nfe {total} != {exp}"
    elif solver == "dopri8":
        acc, rej = int(rec["accepted_steps"]), int(rec["rejected_steps"])
        exp = 2 + 13 * (acc + rej)
        assert total == exp, f"{label}: dopri8 total_nfe {total} != {exp}"
    else:
        raise AssertionError(f"{label}: unexpected solver {solver}")


def recompute_npz_errors(traj_dir: Path, recs: list[dict], refs: dict[str, dict], label: str) -> int:
    if np is None:
        return 0
    checked = 0
    for r in recs:
        cid = r["candidate_id"]
        sys_key = r["system_key"]
        cand_path = traj_dir / f"{cid}.npz"
        assert cand_path.exists(), f"{label}: missing trajectory {cand_path}"
        with np.load(cand_path) as d:
            y = np.asarray(d["y"], dtype=np.float64)
        assert np.all(np.isfinite(y)), f"{label}: non-finite values in {cid}"
        with np.load(refs[sys_key]["num"]) as dn:
            y_num = np.asarray(dn["y"], dtype=np.float64)
        with np.load(refs[sys_key]["phys"]) as dp:
            y_phys = np.asarray(dp["y"], dtype=np.float64)

        diff_n = y - y_num
        num_mse = float(np.mean(diff_n ** 2))
        num_l2 = float(np.linalg.norm(diff_n) / np.linalg.norm(y_num))
        num_linf = float(np.max(np.abs(diff_n)))
        close(num_mse, r["num_mse"], abs_tol=1e-18, rel_tol=1e-9, msg=f"{cid} num_mse")
        close(num_l2, r["num_rel_l2"], abs_tol=1e-14, rel_tol=1e-9, msg=f"{cid} num_rel_l2")
        close(num_linf, r["num_linf"], abs_tol=1e-14, rel_tol=1e-9, msg=f"{cid} num_linf")

        diff_p = y - y_phys
        phys_mse = float(np.mean(diff_p ** 2))
        phys_l2 = float(np.linalg.norm(diff_p) / np.linalg.norm(y_phys))
        phys_linf = float(np.max(np.abs(diff_p)))
        close(phys_mse, r["phys_mse"], abs_tol=1e-18, rel_tol=1e-9, msg=f"{cid} phys_mse")
        close(phys_l2, r["phys_rel_l2"], abs_tol=1e-14, rel_tol=1e-9, msg=f"{cid} phys_rel_l2")
        close(phys_linf, r["phys_linf"], abs_tol=1e-14, rel_tol=1e-9, msg=f"{cid} phys_linf")
        checked += 1
    return checked


def audit_p1a() -> tuple[list[dict], dict[str, dict[str, Path]]]:
    p1a_dir = LOGS / "p1a"
    data = json.loads((p1a_dir / "exp4b_calibration_results.json").read_text(encoding="utf-8"))
    recs = data["records"]
    assert len(recs) == 72, f"Expected 72 P1A records, got {len(recs)}"
    primary = [r for r in recs if r["group"] == "primary"]
    diag = [r for r in recs if r["group"] != "primary"]
    assert len(primary) == 52, f"Expected 52 P1A primary, got {len(primary)}"
    assert len(diag) == 20, f"Expected 20 P1A diagnostic, got {len(diag)}"
    assert all(r["status"] == "SUCCESS" and r["all_finite"] and not r["numerical_blowup_flag"] for r in recs)
    for r in recs:
        assert r["checkpoint_sha256"] == EXPECTED_CHECKPOINTS[r["system_key"]]
        check_nfe_identity(r, f"P1A:{r['candidate_id']}")

    traj_dir = p1a_dir / "trajectories"
    # Verify saved reference files
    refs = {}
    for sk in ("lv", "fhn"):
        rp = traj_dir / f"ref_{sk}_float64.npz"
        assert rp.exists(), f"Missing P1A reference {rp}"
        refs[sk] = {"num": rp, "phys": rp}

    # Check exact keys inside ref npz if numpy is available
    checked_npz = 0
    if np is not None:
        for r in recs:
            cid = r["candidate_id"]
            sk = r["system_key"]
            with np.load(traj_dir / f"{cid}.npz") as d:
                y = np.asarray(d["y_pred"], dtype=np.float64)
            with np.load(traj_dir / f"ref_{sk}_float64.npz") as dr:
                y_num = np.asarray(dr["y_neural"], dtype=np.float64)
                y_phys = np.asarray(dr["y_phys"], dtype=np.float64)
            diff_n = y - y_num
            close(float(np.linalg.norm(diff_n) / np.linalg.norm(y_num)), r["num_rel_l2"], 1e-14, 1e-9, f"P1A {cid} num_rel_l2")
            diff_p = y - y_phys
            close(float(np.linalg.norm(diff_p) / np.linalg.norm(y_phys)), r["phys_rel_l2"], 1e-14, 1e-9, f"P1A {cid} phys_rel_l2")
            checked_npz += 1
    print(f"[P1A OK] 72 configs (52 primary + 20 RK4-linear diag), 72/72 NFE identities OK, {checked_npz} .npz errors recomputed.")
    return recs, refs


def audit_p1b(p1a_recs: list[dict]) -> list[dict]:
    p1b_dir = LOGS / "p1b"
    data = json.loads((p1b_dir / "exp4b_p1b_results.json").read_text(encoding="utf-8"))
    new_recs = data["new_records"]
    assert len(new_recs) == 63, f"Expected 63 P1B new records, got {len(new_recs)}"
    assert data["total_primary_pool"] == 115
    assert data["total_all_preserved"] == 135
    p1a_ids = {r["candidate_id"] for r in p1a_recs}
    new_ids = [r["candidate_id"] for r in new_recs]
    assert len(set(new_ids)) == 63 and not (p1a_ids & set(new_ids))

    for r in new_recs:
        assert r["status"] == "SUCCESS" and r["all_finite"] and not r["numerical_blowup_flag"]
        assert r["checkpoint_sha256"] == EXPECTED_CHECKPOINTS[r["system_key"]]
        check_nfe_identity(r, f"P1B:{r['candidate_id']}")

    # Verify attempt counts respect cap (<=12 per pair)
    for k, cnt in data["attempt_counts_per_pair"].items():
        assert int(cnt) <= 12, f"P1B attempt cap exceeded for {k}: {cnt}"

    # Verify combined primary pool matches CSV count
    csv_rows = list(csv.DictReader((p1b_dir / "exp4b_p1b_combined_primary.csv").read_text(encoding="utf-8").splitlines()))
    assert len(csv_rows) == 115, f"Expected 115 combined primary CSV rows, got {len(csv_rows)}"

    # Verify +-10% / +-25% / +-50% Method A group counts independently
    combined_primary = [r for r in p1a_recs if r["group"] == "primary"] + list(new_recs)
    assert len(combined_primary) == 115
    targets = data["locked_targets_unrounded"]
    counts = {}
    unmatched_10 = []
    for tol in (0.10, 0.25, 0.50):
        matched_groups = 0
        for sk in ("lv", "fhn"):
            for ti, tgt in enumerate(targets[sk]):
                ok = True
                for s in ("rk4", "dopri5", "dopri8"):
                    cands = [r for r in combined_primary if r["system_key"] == sk and r["solver_name"] == s]
                    best = min(cands, key=lambda r: abs(r["num_rel_l2"] - tgt) / tgt)
                    if abs(best["num_rel_l2"] - tgt) / tgt > tol:
                        ok = False
                if ok:
                    matched_groups += 1
                elif tol == 0.10:
                    unmatched_10.append(f"{sk}_T{ti}")
        counts[f"{int(tol*100)}pct"] = matched_groups
    assert counts["10pct"] == 9, f"Expected 9 +-10% matches, got {counts['10pct']}"
    assert counts["25pct"] == 10, f"Expected 10 +-25% matches, got {counts['25pct']}"
    assert counts["50pct"] == 10, f"Expected 10 +-50% matches, got {counts['50pct']}"
    assert unmatched_10 == ["lv_T3"], f"Unexpected unmatched +-10% target(s): {unmatched_10}"

    checked_npz = 0
    if np is not None:
        p1a_traj = LOGS / "p1a" / "trajectories"
        p1b_traj = p1b_dir / "trajectories"
        for r in new_recs:
            cid = r["candidate_id"]
            sk = r["system_key"]
            with np.load(p1b_traj / f"{cid}.npz") as d:
                y = np.asarray(d["y_pred"], dtype=np.float64)
            with np.load(p1a_traj / f"ref_{sk}_float64.npz") as dr:
                y_num = np.asarray(dr["y_neural"], dtype=np.float64)
                y_phys = np.asarray(dr["y_phys"], dtype=np.float64)
            diff_n = y - y_num
            close(float(np.linalg.norm(diff_n) / np.linalg.norm(y_num)), r["num_rel_l2"], 1e-14, 1e-9, f"P1B {cid} num_rel_l2")
            diff_p = y - y_phys
            close(float(np.linalg.norm(diff_p) / np.linalg.norm(y_phys)), r["phys_rel_l2"], 1e-14, 1e-9, f"P1B {cid} phys_rel_l2")
            checked_npz += 1
    print(f"[P1B OK] 63 new unique configs (115 primary, 135 total), 63/63 NFE identities OK, matches={counts}, unmatched_10%={unmatched_10}, {checked_npz} .npz errors recomputed.")
    return combined_primary


def audit_p2a() -> tuple[int, int]:
    p2a_dir = LOGS / "p2a"
    mpath = p2a_dir / "locked_method_a_manifest.json"
    data = json.loads((p2a_dir / "exp4b_p2a_results.json").read_text(encoding="utf-8"))
    csv_rows = list(csv.DictReader((p2a_dir / "exp4b_p2a_results.csv").read_text(encoding="utf-8").splitlines()))
    m_mode = sha256_manifest_flex(mpath, data["manifest_sha256"])

    recs = data["records"]
    exec_log = data["execution_log"]
    assert len(recs) == 27 and len(csv_rows) == 27 and len(exec_log) == 405
    assert int(data["warmup_runs_per_config"]) == 20
    assert int(data["measured_runs_per_config"]) == 15
    warmups = 27 * 20
    measured = len(exec_log)

    rounds: dict[int, list[str]] = {}
    for e in exec_log:
        rounds.setdefault(e["round_idx"], []).append(e["config_id"])
    assert len(rounds) == 15 and all(len(v) == 27 and len(set(v)) == 27 for v in rounds.values())

    rec_by_id = {r["config_id"]: r for r in recs}
    by_gs = {(r["group_id"], r["solver_name"]): r for r in recs}
    for r in recs:
        assert r["status"] == "SUCCESS"
        assert sha256_file(ROOT / r["checkpoint_path"]) == r["checkpoint_sha256"]
        times, nfes = r["raw_runtimes_ms"], r["raw_nfes"]
        assert len(times) == 15 and len(nfes) == 15 and len(set(nfes)) == 1
        med = statistics.median(times)
        iqr = quantile_linear(times, 0.75) - quantile_linear(times, 0.25)
        close(med, r["runtime_ms_median"], 1e-4, msg=f"P2A {r['config_id']} med")
        close(iqr, r["runtime_ms_iqr"], 1e-4, msg=f"P2A {r['config_id']} iqr")
        close(iqr / med, r["runtime_iqr_ratio"], 1e-5, msg=f"P2A {r['config_id']} iqr_ratio")
        assert not r["high_variability_flag"]
        t_net = (r["nfe_median"] * r["tf_median_us"]) / 1000.0
        t_res = r["runtime_ms_median"] - t_net
        close(t_net, r["t_net_hat_ms"], 1e-3, msg=f"P2A {r['config_id']} t_net")
        close(t_res, r["t_residual_raw_ms_est"], 1e-3, msg=f"P2A {r['config_id']} t_res")
        assert abs(r["num_rel_l2"] - r["target_rel_l2"]) / r["target_rel_l2"] <= 0.10

    num_cols = (
        "nfe_median", "runtime_ms_median", "runtime_ms_iqr", "runtime_iqr_ratio",
        "tf_median_us", "us_per_nfe", "t_net_hat_ms", "t_residual_raw_ms_est",
        "residual_fraction_est", "num_rel_l2", "phys_rel_l2",
    )
    for row in csv_rows:
        r = rec_by_id[row["config_id"]]
        for col in num_cols:
            close(float(row[col]), float(r[col]), abs_tol=1e-9, rel_tol=1e-9, msg=f"P2A CSV {col}")

    groups = sorted({r["group_id"] for r in recs}, key=lambda g: (0 if g.startswith("lv") else 1, int(g.split("T")[1])))
    assert len(groups) == 9
    full_agree = 0
    fastest_ok = 0
    invs = 0
    penalties = []
    for gid in groups:
        srecs = [by_gs[(gid, s)] for s in ("rk4", "dopri5", "dopri8")]
        nr = [r["solver_name"] for r in sorted(srecs, key=lambda r: r["nfe_median"])]
        rr = [r["solver_name"] for r in sorted(srecs, key=lambda r: r["runtime_ms_median"])]
        if nr == rr:
            full_agree += 1
        if nr[0] == rr[0]:
            fastest_ok += 1
        penalties.append(100.0 * (by_gs[(gid, nr[0])]["runtime_ms_median"] / by_gs[(gid, rr[0])]["runtime_ms_median"] - 1.0))
        for s1, s2 in (("rk4", "dopri5"), ("rk4", "dopri8"), ("dopri5", "dopri8")):
            r1, r2 = by_gs[(gid, s1)], by_gs[(gid, s2)]
            if (r1["nfe_median"] < r2["nfe_median"] and r1["runtime_ms_median"] > r2["runtime_ms_median"]) or (
                r2["nfe_median"] < r1["nfe_median"] and r2["runtime_ms_median"] > r1["runtime_ms_median"]
            ):
                invs += 1

    assert full_agree == 2 and fastest_ok == 6 and invs == 11
    close(max(penalties), 19.96, 0.05, msg="P2A max penalty")
    close(statistics.mean(penalties), 4.55, 0.05, msg="P2A mean penalty all 9")
    close(statistics.mean([p for p in penalties if p > 0]), 13.64, 0.05, msg="P2A mean penalty inc 3")

    # Verify saved Phase 2A pairwise & bootstrap summary consistency (27 pairs)
    p2a_unc = json.loads((p2a_dir / "p2a_independent_audit_and_uncertainty.json").read_text(encoding="utf-8"))
    assert len(p2a_unc["pairwise_comparisons"]) == 27
    assert int(p2a_unc["bootstrap_seed"]) == 42 and int(p2a_unc["bootstrap_b"]) == 2000
    assert int(p2a_unc["pairwise_inversions_raw"]) == invs
    for pr in p2a_unc["pairwise_comparisons"]:
        lo, hi = pr["bootstrap_95_ci_ms"]
        assert lo <= hi and math.isfinite(lo) and math.isfinite(hi)
        r1 = by_gs[(pr["group_id"], pr["s1"])]
        r2 = by_gs[(pr["group_id"], pr["s2"])]
        close(r2["runtime_ms_median"] - r1["runtime_ms_median"], pr["diff_of_medians_ms"], 1e-3, msg=f"P2A pair {pr['group_id']}")

    print(
        f"[P2A OK] 27 configs, {warmups} warmups, {measured} measured solves, 15 rounds, manifest={m_mode}, "
        f"full_agree={full_agree}/9, fastest_ok={fastest_ok}/9, inv={invs}/27, 27/27 bootstrap CIs checked, max_pen={max(penalties):.2f}%."
    )
    return warmups, measured


def audit_p2b() -> tuple[int, int, dict[str, dict], dict]:
    p2b_dir = LOGS / "p2b"
    data = json.loads((p2b_dir / "exp4b_p2b_prelim_results.json").read_text(encoding="utf-8"))
    locked = json.loads((p2b_dir / "locked_phase2c_manifest.json").read_text(encoding="utf-8"))
    sha256_manifest_flex(p2b_dir / "locked_phase2c_manifest.json", "38e26e9117ff3a8750a71773f6d0845ce26e34352e232425b8eb3634885fe417")

    recs = data["records"]
    assert len(recs) == 105
    lv_cnt = sum(1 for r in recs if r["system_key"] == "lv")
    fhn_cnt = sum(1 for r in recs if r["system_key"] == "fhn")
    assert lv_cnt == 55 and fhn_cnt == 50
    assert int(data["warmup_runs"]) == 10 and int(data["measured_runs"]) == 7
    warmups = 105 * 10
    measured = 105 * 7

    by_id = {}
    for r in recs:
        assert r["status"] == "SUCCESS"
        assert len(r["raw_runtimes_ms"]) == 7 and len(r["raw_nfes"]) == 7
        assert all(math.isfinite(x) for x in r["raw_runtimes_ms"])
        med = statistics.median(r["raw_runtimes_ms"])
        close(med, r["prelim_runtime_ms_median"], 1e-4, msg=f"P2B {r['candidate_id']} med")
        by_id[r["candidate_id"]] = r

    # Re-verify locked_phase2c_manifest selections (min prelim median RT per system-budget-solver)
    assert len(locked["configs"]) == 30 and locked["unique_selected_candidates"] == 30
    for sk in ("lv", "fhn"):
        for bentry in locked["selections"][sk]:
            b_idx = int(bentry["budget_idx"])
            budget = float(bentry["error_budget"])
            for solver, info in bentry["selected"].items():
                chosen_id = info["candidate_id"]
                pool = [
                    r for r in recs
                    if r["system_key"] == sk
                    and r["solver_name"] == solver
                    and any(int(e["budget_idx"]) == b_idx for e in r["eligible_budgets"])
                ]
                assert pool, f"Empty pool for {sk} B{b_idx} {solver}"
                best = min(pool, key=lambda r: (r["prelim_runtime_ms_median"], r["calib_total_nfe"], r["candidate_id"]))
                assert best["candidate_id"] == chosen_id, (
                    f"P2B selection mismatch {sk} B{b_idx} {solver}: {best['candidate_id']} != {chosen_id}"
                )
                assert best["calib_num_rel_l2"] <= budget * (1.0 + 1e-12), f"Budget violation {sk} B{b_idx} {chosen_id}"

    print(f"[P2B OK] 105 eligible (LV=55, FHN=50), {warmups} warmups, {measured} measured solves, 30/30 locked selections reproduced.")
    return warmups, measured, by_id, locked


def audit_p2c(p2b_by_id: dict[str, dict], locked: dict) -> tuple[int, int]:
    p2c_dir = LOGS / "p2c"
    data = json.loads((p2c_dir / "exp4b_p2c_results.json").read_text(encoding="utf-8"))
    csv_rows = list(csv.DictReader((p2c_dir / "exp4b_p2c_results.csv").read_text(encoding="utf-8").splitlines()))
    supp = json.loads((p2c_dir / "supplementary_min_nfe_manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((p2c_dir / "p2c_analysis_summary.json").read_text(encoding="utf-8"))

    m_orig_mode = sha256_manifest_flex(LOGS / "p2b" / "locked_phase2c_manifest.json", data["manifest_hashes"]["orig_p2c"])
    m_supp_mode = sha256_manifest_flex(p2c_dir / "supplementary_min_nfe_manifest.json", data["manifest_hashes"]["supp"])

    recs = data["records"]
    exec_log = data["execution_log"]
    assert len(recs) == 32 and len(csv_rows) == 32 and len(exec_log) == 480
    assert int(supp["additional_unique_candidate_count"]) == 2
    assert int(data["warmup_runs"]) == 20 and int(data["measured_runs"]) == 15
    warmups = 32 * 20
    measured = len(exec_log)

    rounds: dict[int, list[str]] = {}
    for e in exec_log:
        rounds.setdefault(e["round_idx"], []).append(e["candidate_id"])
    assert len(rounds) == 15 and all(len(v) == 32 and len(set(v)) == 32 for v in rounds.values())

    rec_by_id = {r["candidate_id"]: r for r in recs}
    for r in recs:
        assert r["status"] == "SUCCESS"
        assert sha256_file(ROOT / r["checkpoint_path"]) == r["checkpoint_sha256"]
        times, nfes = r["raw_runtimes_ms"], r["raw_nfes"]
        assert len(times) == 15 and len(nfes) == 15 and len(set(nfes)) == 1
        med = statistics.median(times)
        iqr = quantile_linear(times, 0.75) - quantile_linear(times, 0.25)
        close(med, r["runtime_ms_median"], 1e-4, msg=f"P2C {r['candidate_id']} med")
        close(iqr, r["runtime_ms_iqr"], 1e-4, msg=f"P2C {r['candidate_id']} iqr")
        close(iqr / med, r["runtime_iqr_ratio"], 1e-5, msg=f"P2C {r['candidate_id']} iqr_ratio")
        assert not r["high_variability_flag"]
        t_net = (r["nfe_median"] * r["tf_median_us"]) / 1000.0
        t_res = r["runtime_ms_median"] - t_net
        close(t_net, r["t_net_hat_ms"], 1e-3, msg=f"P2C {r['candidate_id']} t_net")
        close(t_res, r["t_residual_raw_ms_est"], 1e-3, msg=f"P2C {r['candidate_id']} t_res")

    for row in csv_rows:
        r = rec_by_id[row["candidate_id"]]
        for col in ("nfe_median", "runtime_ms_median", "runtime_ms_iqr", "tf_median_us", "num_rel_l2", "phys_rel_l2"):
            close(float(row[col]), float(r[col]), abs_tol=1e-9, rel_tol=1e-9, msg=f"P2C CSV {col}")

    # Independently recompute Method B rankings, penalties, prelim->final winner agreement & pairwise inversions
    full_agree = 0
    fastest_ok = 0
    pf_win_agree = 0
    invs = 0
    penalties = []
    budget_count = 0
    for sk in ("lv", "fhn"):
        for bentry in locked["selections"][sk]:
            budget_count += 1
            budget = float(bentry["error_budget"])
            srecs = [(s, rec_by_id[bentry["selected"][s]["candidate_id"]]) for s in ("rk4", "dopri5", "dopri8")]
            for _, r in srecs:
                assert r["num_rel_l2"] <= budget * (1.0 + 1e-12), f"Final budget violation {sk} B{bentry['budget_idx']} {r['candidate_id']}"
            nr = [s for s, r in sorted(srecs, key=lambda x: x[1]["nfe_median"])]
            rr = [s for s, r in sorted(srecs, key=lambda x: x[1]["runtime_ms_median"])]
            pr = [s for s, r in sorted(srecs, key=lambda x: p2b_by_id[x[1]["candidate_id"]]["prelim_runtime_ms_median"])]
            if nr == rr:
                full_agree += 1
            if nr[0] == rr[0]:
                fastest_ok += 1
            if pr[0] == rr[0]:
                pf_win_agree += 1
            d = {s: r for s, r in srecs}
            penalties.append(100.0 * (d[nr[0]]["runtime_ms_median"] / d[rr[0]]["runtime_ms_median"] - 1.0))
            for s1, s2 in (("rk4", "dopri5"), ("rk4", "dopri8"), ("dopri5", "dopri8")):
                r1, r2 = d[s1], d[s2]
                if (r1["nfe_median"] < r2["nfe_median"] and r1["runtime_ms_median"] > r2["runtime_ms_median"]) or (
                    r2["nfe_median"] < r1["nfe_median"] and r2["runtime_ms_median"] > r1["runtime_ms_median"]
                ):
                    invs += 1

    assert budget_count == 10
    assert full_agree == 5 and fastest_ok == 5 and pf_win_agree == 10 and invs == 9
    close(max(penalties), 66.73, 0.05, msg="P2C max penalty")
    close(statistics.mean(penalties), 10.39, 0.05, msg="P2C mean penalty all 10")
    close(statistics.mean([p for p in penalties if p > 0]), 20.78, 0.05, msg="P2C mean penalty inc 5")
    close(statistics.median(penalties), 2.69, 0.05, msg="P2C median penalty")

    # Verify preliminary vs final timing separation (independent sessions)
    p2b_meta = json.loads((LOGS / "p2b" / "exp4b_p2b_prelim_results.json").read_text(encoding="utf-8"))
    assert p2b_meta["run_id"] != data["run_id"], "P2B and P2C must be distinct run_ids"
    assert int(p2b_meta["order_seed"]) != int(data["order_seed"]), "P2B and P2C must use distinct order seeds"
    assert int(p2b_meta["warmup_runs"]) == 10 and int(data["warmup_runs"]) == 20
    assert int(p2b_meta["measured_runs"]) == 7 and int(data["measured_runs"]) == 15
    for cid, r_final in rec_by_id.items():
        r_prelim = p2b_by_id[cid]
        assert r_final["raw_runtimes_ms"] != r_prelim["raw_runtimes_ms"]
        close(r_final["prelim_median_ms"], r_prelim["prelim_runtime_ms_median"], 1e-4, msg=f"P2C prelim ref {cid}")

    # Verify saved Phase 2C pairwise & bootstrap summary consistency (30 pairs)
    assert len(summary["pairwise"]) == 30
    assert int(summary["pairwise_inversions"]) == invs
    for pr in summary["pairwise"]:
        ci = pr.get("boot_ci_95_ms") or pr.get("bootstrap_95_ci_ms")
        if ci is not None:
            assert ci[0] <= ci[1] and math.isfinite(ci[0]) and math.isfinite(ci[1])

    # Independently reconstruct Policy A (min-NFE) & Policy B (min-prelim-RT) from full eligible pool
    p2b_all = list(p2b_by_id.values())
    lv_b3_ties = 0
    rec_agree = rec_a_fast = rec_b_fast = 0
    for sk in ("lv", "fhn"):
        for b_idx in range(5):
            pool = [r for r in p2b_all if r["system_key"] == sk and any(int(e["budget_idx"]) == b_idx for e in r["eligible_budgets"])]
            assert pool, f"Empty eligible pool for {sk} B{b_idx}"
            # Frozen tie-breakers from supplementary_min_nfe_manifest.json
            pol_a = min(pool, key=lambda r: (r["calib_total_nfe"], r["calib_num_rel_l2"], r["candidate_id"]))
            pol_b = min(pool, key=lambda r: (r["prelim_runtime_ms_median"], r["calib_num_rel_l2"], r["candidate_id"]))
            if sk == "lv" and b_idx == 3:
                min_nfe = min(r["calib_total_nfe"] for r in pool)
                lv_b3_ties = sum(1 for r in pool if r["calib_total_nfe"] == min_nfe)
                assert lv_b3_ties > 1, f"Expected multiple LV B3 min-NFE candidates, got {lv_b3_ties}"
                assert pol_a["candidate_id"] == "exp4b_lv_dopri5_rtol7.859119e-06_atol7.859119e-08"
            saved_sel = supp["policy_selections"][sk][b_idx]
            assert pol_a["candidate_id"] == saved_sel["policy_a_min_nfe"]["candidate_id"], f"Policy A mismatch {sk} B{b_idx}"
            assert pol_b["candidate_id"] == saved_sel["policy_b_min_prelim_rt"]["candidate_id"], f"Policy B mismatch {sk} B{b_idx}"
            if pol_a["candidate_id"] == pol_b["candidate_id"]:
                rec_agree += 1
            else:
                fa = rec_by_id[pol_a["candidate_id"]]["runtime_ms_median"]
                fb = rec_by_id[pol_b["candidate_id"]]["runtime_ms_median"]
                if fa < fb:
                    rec_a_fast += 1
                elif fb < fa:
                    rec_b_fast += 1

    assert (rec_agree, rec_a_fast, rec_b_fast) == (4, 1, 5), f"Reconstructed policy mismatch: {(rec_agree, rec_a_fast, rec_b_fast)}"

    # Verify saved summary labels match independent reconstruction
    pol_cmp = summary["policy_comparison"]
    assert len(pol_cmp) == 10
    agree = sum(1 for r in pol_cmp if r["agree"])
    a_fast = sum(1 for r in pol_cmp if not r["agree"] and r["a_minus_b_ms"] < 0)
    b_fast = sum(1 for r in pol_cmp if not r["agree"] and r["a_minus_b_ms"] > 0)
    assert (agree, a_fast, b_fast) == (rec_agree, rec_a_fast, rec_b_fast)

    # Verify frozen Phase 2C protocol lists predefined 1%, 2%, 5% thresholds
    p2c_proto = json.loads((p2c_dir / "frozen_phase2c_analysis_protocol.json").read_text(encoding="utf-8"))
    assert p2c_proto["practical_sensitivity_thresholds_pct"] == [1.0, 2.0, 5.0]
    assert int(p2c_proto["phase2b_order_seed"]) == int(p2b_meta["order_seed"])
    assert int(p2c_proto["phase2c_order_seed"]) == int(data["order_seed"])

    print(
        f"[P2C OK] 32 unique configs (30 primary + 2 supp), {warmups} warmups, {measured} measured solves, 15 rounds, "
        f"manifests=({m_orig_mode}, {m_supp_mode}), full_agree={full_agree}/10, fastest_ok={fastest_ok}/10, "
        f"pf_win_agree={pf_win_agree}/10, inv={invs}/30, 30/30 pairs checked, max_pen={max(penalties):.2f}%, "
        f"policy_reconstructed=({rec_agree},{rec_a_fast},{rec_b_fast}), LV_B3_minNFE_ties={lv_b3_ties}, P2B!=P2C_separation=OK."
    )
    return warmups, measured


def main() -> int:
    p1a_recs, _ = audit_p1a()
    audit_p1b(p1a_recs)
    w2a, m2a = audit_p2a()
    w2b, m2b, p2b_by_id, locked = audit_p2b()
    w2c, m2c = audit_p2c(p2b_by_id, locked)

    total_w = w2a + w2b + w2c
    total_m = m2a + m2b + m2c
    total_all = total_w + total_m
    assert total_w == 2230, f"Expected 2230 warmups, got {total_w}"
    assert total_m == 1620, f"Expected 1620 measured, got {total_m}"
    assert total_all == 3850, f"Expected 3850 total timed solves, got {total_all}"
    print(f"[TOTALS OK] Timed-study solves: {total_w} warmups + {total_m} measured = {total_all} total (calibration separate: 135 configs).")
    print("Experiment 4B complete independent audit PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
