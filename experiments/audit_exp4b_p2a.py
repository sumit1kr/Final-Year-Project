"""Independent stdlib-only read-only audit for Experiment 4B Phase 2A (Method A).

Verifies from published public Phase 2A evidence
(experiments/logs/exp4b/p2a/):
  - 27 locked configurations, 405 raw timing obs, 405 raw NFE obs, 15 complete rounds.
  - Full CSV/JSON parity, manifest SHA-256, checkpoint SHA-256s.
  - Medians, linear IQRs, high-variability flags, T_f stability, derived residuals.
  - All 9 approximately matched (+-10%) groups & all 27 pairwise comparisons.
  - Fixed-seed paired bootstrap 95% CIs (post-hoc descriptive, seed=42, B=2000).
  - Post-hoc practical-equivalence sensitivity at 1%, 2%, and 5% relative diff.
  - Explicitly distinguishes 3-solver ranking agreement (2/9), min-NFE fastest
    selection agreement (6/9), and pairwise inversions (11/27).

By default this audit is strictly read-only and never overwrites published
evidence. Pass --output-dir <dir> to write a regenerated JSON summary.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_P2A_DIR = ROOT / "experiments" / "logs" / "exp4b" / "p2a"

BOOTSTRAP_SEED = 42
BOOTSTRAP_B = 2000


def sha256_manifest_flex(path: Path, expected: str) -> str:
    """Verify exact SHA-256; tolerate CRLF<->LF only when raw bytes match either."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() == expected:
        return "exact"
    crlf = raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    if hashlib.sha256(crlf).hexdigest() == expected:
        return "crlf-normalized"
    lf = raw.replace(b"\r\n", b"\n")
    if hashlib.sha256(lf).hexdigest() == expected:
        return "lf-normalized"
    raise AssertionError(f"Manifest SHA-256 mismatch for {path.name}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def quantile_linear(vals, p: float) -> float:
    s = sorted(vals)
    n = len(s)
    idx = p * (n - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (idx - lo) * (s[hi] - s[lo]))


def close(a: float, b: float, tol: float = 1e-4, msg: str = "") -> None:
    if not math.isclose(float(a), float(b), abs_tol=tol, rel_tol=0.0):
        raise AssertionError(f"Mismatch {msg}: {a} vs {b} (tol={tol})")


def paired_bootstrap_ci(diffs: list[float], seed: int = BOOTSTRAP_SEED, b: int = BOOTSTRAP_B) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    boots = []
    for _ in range(b):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boots.append(statistics.median(sample))
    return quantile_linear(boots, 0.025), quantile_linear(boots, 0.975)


def main() -> int:
    ap = argparse.ArgumentParser(description="Read-only independent audit for Exp 4B Phase 2A (Method A).")
    ap.add_argument("--evidence-dir", type=Path, default=DEFAULT_P2A_DIR, help="Directory with published P2A JSON/CSV.")
    ap.add_argument("--output-dir", type=Path, default=None, help="Optional directory to write regenerated summary JSON.")
    args = ap.parse_args()

    p2a_dir = args.evidence_dir.resolve()
    manifest_path = p2a_dir / "locked_method_a_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    data = json.loads((p2a_dir / "exp4b_p2a_results.json").read_text(encoding="utf-8"))
    csv_rows = list(csv.DictReader((p2a_dir / "exp4b_p2a_results.csv").read_text(encoding="utf-8").splitlines()))

    # 1. Manifest hash & counts
    m_mode = sha256_manifest_flex(manifest_path, data["manifest_sha256"])
    records = data["records"]
    exec_log = data["execution_log"]
    assert len(records) == 27 and len(csv_rows) == 27 and len(exec_log) == 405
    assert manifest["config_count"] == 27

    # 2. Complete 15 interleaved rounds
    rounds: dict[int, list[str]] = {}
    for e in exec_log:
        rounds.setdefault(e["round_idx"], []).append(e["config_id"])
    assert len(rounds) == 15
    assert all(len(v) == 27 and len(set(v)) == 27 for v in rounds.values())

    # 3. Verify every config record & CSV parity
    rec_by_id = {r["config_id"]: r for r in records}
    by_gs = {(r["group_id"], r["solver_name"]): r for r in records}
    for r in records:
        assert r["status"] == "SUCCESS"
        assert sha256_file(ROOT / r["checkpoint_path"]) == r["checkpoint_sha256"]
        times, nfes = r["raw_runtimes_ms"], r["raw_nfes"]
        assert len(times) == 15 and len(nfes) == 15 and len(set(nfes)) == 1
        close(statistics.median(nfes), r["nfe_median"], 1e-9, f"{r['config_id']} nfe_med")
        med = statistics.median(times)
        iqr = quantile_linear(times, 0.75) - quantile_linear(times, 0.25)
        close(med, r["runtime_ms_median"], 1e-4, f"{r['config_id']} med")
        close(iqr, r["runtime_ms_iqr"], 1e-4, f"{r['config_id']} iqr")
        close(iqr / med, r["runtime_iqr_ratio"], 1e-5, f"{r['config_id']} iqr_ratio")
        assert not r["high_variability_flag"] and r["tf_stable_le_5pct"]
        t_net = (r["nfe_median"] * r["tf_median_us"]) / 1000.0
        t_res = r["runtime_ms_median"] - t_net
        close(t_net, r["t_net_hat_ms"], 1e-3, f"{r['config_id']} t_net")
        close(t_res, r["t_residual_raw_ms_est"], 1e-3, f"{r['config_id']} t_res")
        close(t_res / r["runtime_ms_median"], r["residual_fraction_est"], 1e-4, f"{r['config_id']} res_frac")
        assert t_res > 0
        # Verify within +-10% of target
        dev = abs(r["num_rel_l2"] - r["target_rel_l2"]) / r["target_rel_l2"]
        assert dev <= 0.10, f"{r['config_id']} outside +-10%: {dev}"

    num_cols = (
        "nfe_median", "runtime_ms_median", "runtime_ms_iqr", "runtime_iqr_ratio",
        "tf_median_us", "us_per_nfe", "t_net_hat_ms", "t_residual_raw_ms_est",
        "residual_fraction_est", "num_rel_l2", "phys_rel_l2",
    )
    for row in csv_rows:
        r = rec_by_id[row["config_id"]]
        for col in ("config_id", "group_id", "system_key", "solver_name", "status"):
            assert row[col] == str(r[col])
        for col in num_cols:
            assert math.isclose(float(row[col]), float(r[col]), rel_tol=1e-9, abs_tol=1e-9)

    # 4. Group & selection metrics
    groups = sorted({r["group_id"] for r in records}, key=lambda g: (0 if g.startswith("lv") else 1, int(g.split("T")[1])))
    assert len(groups) == 9
    full_agree = 0
    fastest_correct = 0
    penalties = []
    for gid in groups:
        srecs = [by_gs[(gid, s)] for s in ("rk4", "dopri5", "dopri8")]
        nfe_rank = [r["solver_name"] for r in sorted(srecs, key=lambda r: r["nfe_median"])]
        rt_rank = [r["solver_name"] for r in sorted(srecs, key=lambda r: r["runtime_ms_median"])]
        if nfe_rank == rt_rank:
            full_agree += 1
        if nfe_rank[0] == rt_rank[0]:
            fastest_correct += 1
        penalties.append(100.0 * (by_gs[(gid, nfe_rank[0])]["runtime_ms_median"] / by_gs[(gid, rt_rank[0])]["runtime_ms_median"] - 1.0))

    assert full_agree == 2, f"Expected 2/9 full agreements, got {full_agree}"
    assert fastest_correct == 6, f"Expected 6/9 fastest-solver correct, got {fastest_correct}"
    incorrect_penalties = [p for p in penalties if p > 0]
    close(max(penalties), 19.96, 0.05, "max penalty")
    close(statistics.mean(penalties), 4.55, 0.05, "mean penalty all 9")
    close(statistics.mean(incorrect_penalties), 13.64, 0.05, "mean penalty incorrect 3")
    close(statistics.median(penalties), 0.0, 1e-9, "median penalty")

    # 5. All 27 pairwise comparisons with paired bootstrap CIs & post-hoc equiv thresholds
    pairwise_out = []
    inversions = 0
    equiv_inversions = {"1pct": 0, "2pct": 0, "5pct": 0}
    print("=== ALL 27 PAIRED COMPARISONS (with descriptive bootstrap 95% CI, seed=42, B=2000) ===")
    for gid in groups:
        for s1, s2 in (("rk4", "dopri5"), ("rk4", "dopri8"), ("dopri5", "dopri8")):
            r1, r2 = by_gs[(gid, s1)], by_gs[(gid, s2)]
            med1, med2 = r1["runtime_ms_median"], r2["runtime_ms_median"]
            diff_of_meds = med2 - med1
            diffs = [b - a for a, b in zip(r1["raw_runtimes_ms"], r2["raw_runtimes_ms"])]
            med_diff = statistics.median(diffs)
            iqr_diff = quantile_linear(diffs, 0.75) - quantile_linear(diffs, 0.25)
            rel_diff_pct = abs(med2 - med1) / min(med1, med2) * 100.0
            ci_lo, ci_hi = paired_bootstrap_ci(diffs, seed=BOOTSTRAP_SEED, b=BOOTSTRAP_B)
            pos = sum(1 for d in diffs if d > 0)
            neg = sum(1 for d in diffs if d < 0)
            inv = (r1["nfe_median"] < r2["nfe_median"] and med1 > med2) or (r2["nfe_median"] < r1["nfe_median"] and med2 > med1)
            if inv:
                inversions += 1
                if rel_diff_pct > 1.0:
                    equiv_inversions["1pct"] += 1
                if rel_diff_pct > 2.0:
                    equiv_inversions["2pct"] += 1
                if rel_diff_pct > 5.0:
                    equiv_inversions["5pct"] += 1
            row = {
                "group_id": gid, "s1": s1, "s2": s2,
                "nfe1": int(r1["nfe_median"]), "nfe2": int(r2["nfe_median"]),
                "diff_of_medians_ms": round(diff_of_meds, 4),
                "median_paired_diff_ms": round(med_diff, 4),
                "iqr_paired_diff_ms": round(iqr_diff, 4),
                "rel_diff_pct": round(rel_diff_pct, 2),
                "bootstrap_95_ci_ms": [round(ci_lo, 4), round(ci_hi, 4)],
                "pos_rounds": pos, "neg_rounds": neg,
                "raw_inversion": inv,
            }
            pairwise_out.append(row)
            if gid in ("fhn_T1", "fhn_T4", "lv_T4", "lv_T2") or inv:
                print(
                    f"  {gid:<6} {s1:<6} vs {s2:<6}: dMed={diff_of_meds:+7.3f} | pMed={med_diff:+7.3f} "
                    f"(95%CI [{ci_lo:+.2f}, {ci_hi:+.2f}]) | IQR={iqr_diff:.2f} | rel={rel_diff_pct:5.2f}% | +{pos}/-{neg} | INV={inv}"
                )

    assert inversions == 11
    print(f"\n[AUDIT SUMMARY]")
    print(f"  27 configs, 405 raw RT + 405 raw NFE obs, 15 rounds, CSV/JSON parity OK, manifest={m_mode}.")
    print(f"  Complete 3-solver ranking agreements: {full_agree}/9 (disagreements: {9-full_agree}/9)")
    print(f"  Min-NFE fastest-solver selections correct: {fastest_correct}/9 (incorrect: {9-fastest_correct}/9)")
    print(f"  Pairwise inversions (raw): {inversions}/27")
    print(f"  Post-hoc practical-equivalence inversions (>1%/>2%/>5%): {equiv_inversions}")
    print(f"  Penalties: max={max(penalties):.2f}%, mean_all9={statistics.mean(penalties):.2f}%, mean_inc3={statistics.mean(incorrect_penalties):.2f}%, med={statistics.median(penalties):.2f}%")

    if args.output_dir is not None:
        out_dir = args.output_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        out_json = out_dir / "p2a_independent_audit_and_uncertainty.json"
        out_json.write_text(json.dumps({
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_b": BOOTSTRAP_B,
            "full_3solver_agreements": full_agree,
            "full_3solver_disagreements": 9 - full_agree,
            "min_nfe_fastest_correct": fastest_correct,
            "min_nfe_fastest_incorrect": 9 - fastest_correct,
            "pairwise_inversions_raw": inversions,
            "posthoc_equiv_inversions": equiv_inversions,
            "penalties_pct": penalties,
            "max_penalty_pct": max(penalties),
            "mean_penalty_all9_pct": statistics.mean(penalties),
            "mean_penalty_incorrect3_pct": statistics.mean(incorrect_penalties),
            "median_penalty_pct": statistics.median(penalties),
            "pairwise_comparisons": pairwise_out,
        }, indent=2) + "\n", encoding="utf-8")
        print(f"  Wrote summary JSON to {out_json}")
    print("Exp 4B Phase 2A independent audit PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
