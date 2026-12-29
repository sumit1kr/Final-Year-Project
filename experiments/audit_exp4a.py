"""Independent stdlib-only numerical audit for Experiment 4A (float64 & float32).

Read-only verification of published evidence under experiments/logs/exp4a/
and preserved historical checkpoints under models/checkpoints/.
Does not run benchmarks, train models, or modify any saved evidence.
"""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
F64_DIR = ROOT / "experiments" / "logs" / "exp4a" / "float64"
F32_DIR = ROOT / "experiments" / "logs" / "exp4a" / "float32"
DIAG_DIR = ROOT / "experiments" / "logs" / "exp4a" / "diag"

EXPECTED_CKPTS = {
    "models/checkpoints/lv_h64.pt": "45beee209a40699ad196103d35396f3913154b8902b3954194d3048d147d5bcf",
    "models/checkpoints/fhn_h64.pt": "da8e631dae4bcccb1b681a446df20977b4504969e35c8a11a240e662397e51ac",
}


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


def audit_precision_run(prec: str, folder: Path):
    data = json.loads((folder / f"exp4a_{prec}_results_public.json").read_text(encoding="utf-8"))
    csv_rows = list(csv.DictReader((folder / f"exp4a_{prec}_results.csv").read_text(encoding="utf-8").splitlines()))
    records = data["records"]
    refs = data["references"]

    assert data["precision"] == prec
    assert len(records) == 10, f"{prec}: expected 10 records, got {len(records)}"
    assert len(csv_rows) == 10, f"{prec}: expected 10 CSV rows, got {len(csv_rows)}"

    # Reference convergence checks
    for skey in ("lv", "fhn"):
        rm = refs[skey]
        assert rm["phys_conv_check"]["rel_l2"] < 1e-11, f"{prec} {skey} phys ref convergence"
        assert rm["neural_conv_check"]["rel_l2"] < 1e-11, f"{prec} {skey} neural ref convergence"

    rec_by_id = {r["config_id"]: r for r in records}
    total_obs = 0
    for r in records:
        assert r["status"] == "SUCCESS", f"Unexpected status on {r['config_id']}: {r['status']}"
        assert r["checkpoint_sha256"] == EXPECTED_CKPTS[r["checkpoint_path"]]
        times = r["raw_runtimes_ms"]
        nfes = r["raw_nfes"]
        assert len(times) == 15 and len(nfes) == 15
        assert all(math.isfinite(t) and t > 0 for t in times)
        total_obs += len(times)

        med = statistics.median(times)
        iqr = quantile_linear(times, 0.75) - quantile_linear(times, 0.25)
        iqr_ratio = iqr / med
        close(med, r["runtime_ms_median"], 1e-4, f"{r['config_id']} median")
        close(iqr, r["runtime_ms_iqr"], 1e-4, f"{r['config_id']} iqr")
        close(iqr_ratio, r["runtime_iqr_ratio"], 1e-5, f"{r['config_id']} iqr_ratio")
        assert r["high_variability_flag"] == (iqr_ratio > 0.10)
        assert not r["high_variability_flag"], f"Unexpected high-IQR flag on {r['config_id']}"
        assert r["tf_stable_le_5pct"], f"Unstable T_f on {r['config_id']}"

        # Derived network & residual checks
        t_net = (r["nfe_median"] * r["tf_median_us"]) / 1000.0
        t_res = r["runtime_ms_median"] - t_net
        close(t_net, r["t_net_hat_ms"], 1e-3, f"{r['config_id']} t_net")
        close(t_res, r["t_residual_raw_ms_est"], 1e-3, f"{r['config_id']} t_res")
        close(t_res / r["runtime_ms_median"], r["residual_fraction_est"], 1e-4, f"{r['config_id']} res_frac")
        assert t_res > 0, f"Negative residual on {r['config_id']}"

        # Step counters
        assert r["accepted_steps_diag"] > 0 and r["rejected_steps_diag"] >= 0

    assert total_obs == 150, f"{prec}: expected 150 raw obs, got {total_obs}"

    # CSV-JSON parity
    for row in csv_rows:
        r = rec_by_id[row["config_id"]]
        for col in ("nfe_median", "runtime_ms_median", "runtime_ms_iqr", "num_rel_l2", "phys_rel_l2"):
            assert math.isclose(float(row[col]), float(r[col]), rel_tol=1e-9, abs_tol=1e-9), (
                f"CSV mismatch {row['config_id']} {col}: {row[col]} vs {r[col]}"
            )

    print(f"[{prec.upper()}] 10 configs, 150 raw obs, 0 high-IQR flags, refs < 1e-11, CSV/JSON parity OK.")
    return {(r["system_key"], r["tol_id"]): r for r in records}


def main():
    # Verify actual checkpoint files on disk
    for rel, expected_sha in EXPECTED_CKPTS.items():
        p = ROOT / rel
        assert p.is_file(), f"Missing checkpoint: {rel}"
        assert sha256_file(p) == expected_sha, f"Checkpoint SHA mismatch: {rel}"

    by64 = audit_precision_run("float64", F64_DIR)
    by32 = audit_precision_run("float32", F32_DIR)

    # Historical LV float32 T3 NFE=698 reproduction
    lv32_t3 = by32[("lv", "T3")]
    assert int(lv32_t3["nfe_median"]) == 698, f"Expected LV f32 T3 NFE=698, got {lv32_t3['nfe_median']}"
    close(lv32_t3["phys_rel_l2"], 0.45879425, 1e-5, "LV f32 T3 phys_rel_l2")

    # T5 precision gap checks
    lv32_t5, lv64_t5 = by32[("lv", "T5")], by64[("lv", "T5")]
    fhn32_t5, fhn64_t5 = by32[("fhn", "T5")], by64[("fhn", "T5")]
    assert lv32_t5["nfe_median"] > 2.0 * lv64_t5["nfe_median"]
    assert fhn32_t5["nfe_median"] > 3.8 * fhn64_t5["nfe_median"]
    assert lv32_t5["num_rel_l2"] > 500 * lv64_t5["num_rel_l2"]
    assert fhn32_t5["num_rel_l2"] > 1000 * fhn64_t5["num_rel_l2"]

    # LV T1 diagnostic JSON checks
    diag = json.loads((DIAG_DIR / "lv_t1_and_regression_diag.json").read_text(encoding="utf-8"))
    for prec in ("float64", "float32"):
        d = diag["lv_t1_diagnostics"][prec]
        assert d["nfe"] == 158 and d["accepted_steps"] == 20 and d["rejected_steps"] == 6
        assert d["all_finite"] and d["violates_nonnegativity"]
        assert d["num_err"]["rel_l2"] > 1e13

    # Check LV T2-T5 clean regression
    r2_clean = diag["lv_float64_reg_t2_t5"]["r2_rt_vs_nfe"]
    close(r2_clean, 0.999981, 1e-5, "LV T2-T5 R2")
    close(diag["lv_float64_reg_t2_t5"]["slope_us_per_nfe"], 82.446, 0.01, "LV T2-T5 slope")

    # Verify sensitivity regression JSON exists
    sens = json.loads((DIAG_DIR / "sensitivity_regressions.json").read_text(encoding="utf-8"))
    assert "lv_T2_T4" in sens["regressions"]["float64"]
    assert "t_eval_rounding_diff" in sens

    print(
        "[COMPARE] 20 configs, 300 total raw obs, LV f32 T3 NFE=698 exact match, "
        "both LV T1 blow-ups verified, T5 float32 degradation verified."
    )
    print("Exp 4A independent audit PASSED.")


if __name__ == "__main__":
    sys.exit(main())
