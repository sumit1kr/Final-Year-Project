"""Independent stdlib-only numerical audit for Experiment 3A Final Multi-Seed.

Read-only verification of saved public evidence under experiments/logs/exp3a_final/
and final checkpoints under models/checkpoints/exp3a/final/.
Does not train models, run benchmarks, or modify any saved evidence.
"""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "experiments" / "logs" / "exp3a_final" / "train"
BENCH_DIR = ROOT / "experiments" / "logs" / "exp3a_final" / "bench"
PILOT_BENCH_JSON = (
    ROOT / "experiments" / "logs" / "exp3a_pilot_primary" / "exp3a_pilot_primary_results_public.json"
)
CKPT_DIR = ROOT / "models" / "checkpoints" / "exp3a" / "final"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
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


def audit_training():
    report = json.loads((TRAIN_DIR / "training_validation_report.json").read_text(encoding="utf-8"))
    failures = json.loads((TRAIN_DIR / "failures.json").read_text(encoding="utf-8"))
    models = report["records"]

    assert len(models) == 15, f"Expected 15 trained models, got {len(models)}"
    passed = [m for m in models if m.get("status") == "PASSED" or m.get("all_tiers_passed") is True]
    failed = [m for m in models if m not in passed]
    assert len(passed) == 11, f"Expected 11 passed models, got {len(passed)}"
    assert len(failed) == 4, f"Expected 4 failed models, got {len(failed)}"

    if isinstance(failures, list):
        assert len(failures) == 4, f"Expected 4 entries in failures.json, got {len(failures)}"
    elif isinstance(failures, dict) and "failures" in failures:
        assert len(failures["failures"]) == 4, f"Expected 4 entries in failures.json"

    # Verify all 15 checkpoint files exist and match recorded SHA-256
    ckpt_hashes = {}
    for m in models:
        ckpt_rel = m["checkpoint_path"].replace("\\", "/")
        ckpt_path = ROOT / ckpt_rel
        assert ckpt_path.is_file(), f"Missing checkpoint: {ckpt_rel}"
        actual_sha = sha256_file(ckpt_path)
        expected_sha = m["checkpoint_sha256"]
        assert actual_sha == expected_sha, f"SHA mismatch for {ckpt_rel}: {actual_sha} != {expected_sha}"
        ckpt_hashes[ckpt_rel] = actual_sha

    # Verify all 15 epoch-wise histories exist
    hist_files = sorted(TRAIN_DIR.glob("lv_w*_s*_history.json"))
    assert len(hist_files) == 15, f"Expected 15 history JSON files, got {len(hist_files)}"

    # Verify dataset split file exists
    assert (TRAIN_DIR / "dataset_split.pt").is_file(), "Missing dataset_split.pt"

    print(
        f"[TRAIN] 15 models audited: {len(passed)} PASSED, {len(failed)} FAILED, "
        f"{len(ckpt_hashes)} checkpoint SHA-256 hashes matched, {len(hist_files)} histories verified."
    )
    return models, ckpt_hashes


def audit_benchmark(ckpt_hashes):
    bench = json.loads((BENCH_DIR / "exp3a_final_primary_results_public.json").read_text(encoding="utf-8"))
    csv_rows = list(csv.DictReader((BENCH_DIR / "exp3a_final_primary_results.csv").read_text(encoding="utf-8").splitlines()))
    pilot = json.loads(PILOT_BENCH_JSON.read_text(encoding="utf-8"))

    records = bench["records"]
    exec_log = bench["execution_log"]

    assert len(records) == 22, f"Expected 22 benchmark configs, got {len(records)}"
    assert len(csv_rows) == 22, f"Expected 22 CSV rows, got {len(csv_rows)}"
    assert len(exec_log) == 330, f"Expected 330 execution log entries, got {len(exec_log)}"

    # Interleaving: 15 rounds x 22 unique config_ids
    rounds = {}
    for entry in exec_log:
        rounds.setdefault(entry["round_idx"], []).append(entry["config_id"])
    assert len(rounds) == 15, f"Expected 15 rounds, got {len(rounds)}"
    for ridx, cids in rounds.items():
        assert len(cids) == 22 and len(set(cids)) == 22, f"Round {ridx} incomplete or duplicate"

    rec_by_id = {r["config_id"]: r for r in records}
    by_key = {(r["solver_name"], r["width"], r["training_seed"]): r for r in records}

    # Check every record & raw stats
    rk4_obs = 0
    dop_obs = 0
    for r in records:
        assert r["status"] == "SUCCESS" and r["validation_status"] == "PASSED"
        ckpt_rel = r["checkpoint_path"].replace("\\", "/")
        assert ckpt_rel in ckpt_hashes, f"Benchmarked checkpoint not in final training report: {ckpt_rel}"
        assert r["checkpoint_sha256"] == ckpt_hashes[ckpt_rel], f"Bench SHA mismatch: {ckpt_rel}"

        times = r["raw_runtimes_ms"]
        nfes = r["raw_nfes"]
        assert len(times) == 15 and len(nfes) == 15
        assert all(math.isfinite(t) and t > 0 for t in times)

        med = statistics.median(times)
        iqr = quantile_linear(times, 0.75) - quantile_linear(times, 0.25)
        iqr_ratio = iqr / med
        close(med, r["runtime_ms_median"], 1e-4, f"{r['config_id']} median")
        close(iqr, r["runtime_ms_iqr"], 1e-4, f"{r['config_id']} iqr")
        close(iqr_ratio, r["runtime_iqr_ratio"], 1e-5, f"{r['config_id']} iqr_ratio")
        assert r["high_variability_flag"] == (iqr_ratio > 0.10), f"{r['config_id']} flag"
        assert not r["high_variability_flag"], f"Unexpected high-variability flag on {r['config_id']}"
        assert r["tf_stable_le_5pct"], f"Unstable T_f on {r['config_id']}"

        # Derived estimates
        t_net = (r["nfe_median"] * r["tf_median_us"]) / 1000.0
        t_res = r["runtime_ms_median"] - t_net
        res_frac = t_res / r["runtime_ms_median"]
        close(t_net, r["t_net_hat_ms"], 1e-4, f"{r['config_id']} t_net")
        close(t_res, r["t_residual_raw_ms_est"], 1e-4, f"{r['config_id']} t_res")
        close(res_frac, r["residual_fraction_est"], 1e-5, f"{r['config_id']} res_frac")
        assert t_res > 0, f"Negative residual on {r['config_id']}"

        # Solver-specific NFE counts
        if r["solver_name"] == "rk4":
            assert all(n == 800 for n in nfes), f"RK4 NFE != 800 on {r['config_id']}"
            rk4_obs += len(nfes)
        elif r["solver_name"] == "dopri5":
            assert len(set(nfes)) == 1, f"Dopri5 NFE varied within repeats on {r['config_id']}"
            dop_obs += len(nfes)
        else:
            raise AssertionError(f"Unexpected solver: {r['solver_name']}")

    assert rk4_obs == 165 and dop_obs == 165

    # CSV-JSON parity
    for row in csv_rows:
        r = rec_by_id[row["config_id"]]
        for col in ("nfe_median", "runtime_ms_median", "runtime_ms_iqr", "tf_median_us", "num_rel_l2", "phys_rel_l2"):
            close(row[col], r[col], 1e-8, f"CSV parity {row['config_id']} {col}")

    # Cross-solver checks across all 11 checkpoints
    rt_ratios = []
    num_err_ratios = []
    for w, seeds in [(32, [100, 2026]), (64, [42, 100, 2026]), (128, [42, 100, 2026]), (256, [42, 100, 2026])]:
        for s in seeds:
            rk = by_key[("rk4", w, s)]
            dp = by_key[("dopri5", w, s)]
            assert dp["nfe_median"] < rk["nfe_median"] and dp["runtime_ms_median"] > rk["runtime_ms_median"]
            rt_ratios.append(dp["runtime_ms_median"] / rk["runtime_ms_median"])
            num_err_ratios.append(rk["num_rel_l2"] / dp["num_rel_l2"])

    close(min(rt_ratios), 1.6612, 1e-3, "min Dopri5/RK4 runtime ratio")
    close(max(rt_ratios), 1.7961, 1e-3, "max Dopri5/RK4 runtime ratio")
    close(min(num_err_ratios), 9.14, 0.05, "min RK4/Dopri5 num_rel_l2 ratio")
    close(max(num_err_ratios), 46.84, 0.05, "max RK4/Dopri5 num_rel_l2 ratio")

    # Group A balanced mean & sample SD check (W64, W128, W256; seeds 42, 100, 2026)
    def grp_mean_sd(solver, width, key):
        vals = [by_key[(solver, width, s)][key] for s in (42, 100, 2026)]
        return statistics.mean(vals), statistics.stdev(vals)

    rk64_m, _ = grp_mean_sd("rk4", 64, "runtime_ms_median")
    rk256_m, _ = grp_mean_sd("rk4", 256, "runtime_ms_median")
    close((rk256_m / rk64_m - 1) * 100, 6.73, 0.05, "Group A RK4 W256/W64 %")

    dp64_m, _ = grp_mean_sd("dopri5", 64, "runtime_ms_median")
    dp256_m, _ = grp_mean_sd("dopri5", 256, "runtime_ms_median")
    close((dp256_m / dp64_m - 1) * 100, 6.63, 0.05, "Group A Dopri5 W256/W64 %")

    # Dopri5 seed-2026 W128 vs W256 paired round differences
    c128 = "exp3a_final_primary_lv_w128_s2026_part2_dopri5"
    c256 = "exp3a_final_primary_lv_w256_s2026_part2_dopri5"
    assert by_key[("dopri5", 128, 2026)]["nfe_median"] == 686
    assert by_key[("dopri5", 256, 2026)]["nfe_median"] == 674
    r128 = {e["round_idx"]: e["wall_ms"] for e in exec_log if e["config_id"] == c128}
    r256 = {e["round_idx"]: e["wall_ms"] for e in exec_log if e["config_id"] == c256}
    diffs = [r256[i] - r128[i] for i in range(15)]
    close(statistics.median(diffs), 0.4750, 1e-3, "s2026 paired median diff")
    close(statistics.mean(diffs), 0.8498, 1e-3, "s2026 paired mean diff")
    assert sum(1 for x in diffs if x > 0) == 10

    # Pilot vs Final seed-42 consistency
    pilot_by = {(r["solver_name"], r["width"], r["training_seed"]): r for r in pilot["records"]}
    for solver in ("rk4", "dopri5"):
        for w in (64, 128, 256):
            p = pilot_by[(solver, w, 42)]
            f = by_key[(solver, w, 42)]
            assert p["nfe_median"] == f["nfe_median"], f"Seed-42 NFE mismatch {solver} W{w}"
            close(p["phys_rel_l2"], f["phys_rel_l2"], 1e-10, f"Seed-42 phys_rel_l2 {solver} W{w}")

    print(
        f"[BENCH] 22 configs, 330 observations (165 RK4 @ NFE=800, 165 Dopri5), 15 rounds, "
        f"CSV/JSON parity OK, 0 high-IQR flags, 11/11 cross-solver inversions "
        f"(RT {min(rt_ratios):.2f}x-{max(rt_ratios):.2f}x, NumL2 {min(num_err_ratios):.2f}x-{max(num_err_ratios):.2f}x)."
    )
    print(
        f"[PAIRED s2026] Dopri5 W128 (686 NFE) vs W256 (674 NFE): "
        f"median diff {statistics.median(diffs):+.4f} ms, mean diff {statistics.mean(diffs):+.4f} ms, "
        f"W256>W128 in {sum(1 for x in diffs if x > 0)}/15 rounds."
    )


def main():
    _, ckpt_hashes = audit_training()
    audit_benchmark(ckpt_hashes)
    print("Exp 3A final independent audit PASSED.")


if __name__ == "__main__":
    sys.exit(main())
