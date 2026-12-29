"""Strengthened stdlib-only independent numerical audit for Experiment 4A.

Verifies from sanitized public evidence under experiments/logs/exp4a/ and
preserved historical checkpoints under models/checkpoints/:
  - Exact uniqueness and completeness of all 20 configs (LV/FHN x T1-T5 x 2 precisions).
  - All 300 raw timing observations and all 300 raw NFE observations.
  - Raw NFE median consistency on every config.
  - Dopri5 step-count identity: NFE == 2 + 6 * (accepted_steps_diag + rejected_steps_diag).
  - Full CSV-vs-JSON consistency across all shared fields.
  - Medians, linear IQRs, variability flags, T_f stability, and derived network/residual terms.
  - All 12 sensitivity regressions (slope, intercept, R^2) recomputed from raw config records.
  - Rejection percentages and published precision ratios / percentage changes.
  - Historical LV float32 T3 NFE=698 reproduction and both LV T1 blow-up diagnostics.

Limitation documented explicitly:
  Raw DOP853 reference trajectory arrays are not stored verbatim in public JSON
  (only summary convergence metrics and error fields are persisted), so error
  metrics against DOP853 cannot be re-differenced without rerunning SciPy.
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
EXPECTED_TOLS = ("T1", "T2", "T3", "T4", "T5")
EXPECTED_SYSTEMS = ("lv", "fhn")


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


def linear_ols(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)
    slope = sxy / sxx
    intercept = my - slope * mx
    r2 = (sxy ** 2) / (sxx * syy)
    return slope, intercept, r2


def audit_precision_run(prec: str, folder: Path):
    data = json.loads((folder / f"exp4a_{prec}_results_public.json").read_text(encoding="utf-8"))
    csv_rows = list(csv.DictReader((folder / f"exp4a_{prec}_results.csv").read_text(encoding="utf-8").splitlines()))
    records = data["records"]
    refs = data["references"]

    assert data["precision"] == prec
    assert len(records) == 10, f"{prec}: expected 10 records, got {len(records)}"
    assert len(csv_rows) == 10, f"{prec}: expected 10 CSV rows, got {len(csv_rows)}"

    # Exact config uniqueness & completeness
    expected_keys = {(s, t) for s in EXPECTED_SYSTEMS for t in EXPECTED_TOLS}
    actual_keys = {(r["system_key"], r["tol_id"]) for r in records}
    assert actual_keys == expected_keys, f"{prec}: missing/unexpected keys: {actual_keys ^ expected_keys}"
    assert len({r["config_id"] for r in records}) == 10, f"{prec}: duplicate config_id"

    # Reference convergence checks
    for skey in EXPECTED_SYSTEMS:
        rm = refs[skey]
        assert rm["phys_conv_check"]["rel_l2"] < 1e-11
        assert rm["neural_conv_check"]["rel_l2"] < 1e-11

    rec_by_id = {r["config_id"]: r for r in records}
    total_rt_obs = 0
    total_nfe_obs = 0
    for r in records:
        assert r["status"] == "SUCCESS"
        assert r["checkpoint_sha256"] == EXPECTED_CKPTS[r["checkpoint_path"]]

        times = r["raw_runtimes_ms"]
        nfes = r["raw_nfes"]
        assert len(times) == 15 and len(nfes) == 15
        assert all(isinstance(t, (int, float)) and math.isfinite(t) and t > 0 for t in times)
        assert all(isinstance(n, int) and n > 0 for n in nfes)
        total_rt_obs += len(times)
        total_nfe_obs += len(nfes)

        # Raw NFE median & constancy + Dopri5 step identity: NFE == 2 + 6 * (acc + rej)
        nfe_med = statistics.median(nfes)
        close(nfe_med, r["nfe_median"], 1e-9, f"{r['config_id']} nfe_median")
        assert len(set(nfes)) == 1, f"{r['config_id']} NFE varied across repeats: {nfes}"
        acc = r["accepted_steps_diag"]
        rej = r["rejected_steps_diag"]
        assert acc > 0 and rej >= 0
        expected_nfe = 2 + 6 * (acc + rej)
        assert int(nfe_med) == expected_nfe, (
            f"{r['config_id']}: Dopri5 NFE formula mismatch: nfe={nfe_med} vs 2+6*({acc}+{rej})={expected_nfe}"
        )

        # Timing statistics
        med = statistics.median(times)
        iqr = quantile_linear(times, 0.75) - quantile_linear(times, 0.25)
        iqr_ratio = iqr / med
        close(med, r["runtime_ms_median"], 1e-4, f"{r['config_id']} median")
        close(iqr, r["runtime_ms_iqr"], 1e-4, f"{r['config_id']} iqr")
        close(iqr_ratio, r["runtime_iqr_ratio"], 1e-5, f"{r['config_id']} iqr_ratio")
        assert r["high_variability_flag"] == (iqr_ratio > 0.10)
        assert not r["high_variability_flag"]
        assert r["tf_stable_le_5pct"]

        # Derived network & residual checks
        t_net = (r["nfe_median"] * r["tf_median_us"]) / 1000.0
        t_res = r["runtime_ms_median"] - t_net
        close(t_net, r["t_net_hat_ms"], 1e-3, f"{r['config_id']} t_net")
        close(t_res, r["t_residual_raw_ms_est"], 1e-3, f"{r['config_id']} t_res")
        close(t_res / r["runtime_ms_median"], r["residual_fraction_est"], 1e-4, f"{r['config_id']} res_frac")
        assert t_res > 0

    assert total_rt_obs == 150 and total_nfe_obs == 150

    # Full CSV-vs-JSON consistency across ALL shared fields
    str_fields = ("config_id", "system_key", "precision", "tol_id", "status")
    num_fields = (
        "rtol", "atol", "nfe_median", "accepted_steps_diag", "rejected_steps_diag",
        "runtime_ms_median", "runtime_ms_iqr", "runtime_iqr_ratio", "tf_median_us",
        "us_per_nfe", "t_net_hat_ms", "t_residual_raw_ms_est", "residual_fraction_est",
        "num_rel_l2", "phys_rel_l2", "surrogate_rel_l2",
    )
    for row in csv_rows:
        r = rec_by_id[row["config_id"]]
        for f in str_fields:
            assert row[f] == str(r[f]), f"CSV str mismatch {row['config_id']} {f}"
        assert (row["high_variability_flag"].lower() == "true") == bool(r["high_variability_flag"])
        for f in num_fields:
            assert math.isclose(float(row[f]), float(r[f]), rel_tol=1e-9, abs_tol=1e-9), (
                f"CSV num mismatch {row['config_id']} {f}: {row[f]} vs {r[f]}"
            )

    print(
        f"[{prec.upper()}] 10 unique configs, 150 raw RT + 150 raw NFE obs, "
        f"NFE == 2+6*(acc+rej) verified on 10/10, all CSV/JSON fields matched."
    )
    return {(r["system_key"], r["tol_id"]): r for r in records}


def audit_all_12_regressions(by64, by32):
    sens = json.loads((DIAG_DIR / "sensitivity_regressions.json").read_text(encoding="utf-8"))
    by_prec = {"float64": by64, "float32": by32}
    checked = 0
    for prec, by_key in by_prec.items():
        for name, entry in sens["regressions"][prec].items():
            skey = name.split("_")[0]
            tols = entry["tols"]
            xs = [by_key[(skey, t)]["nfe_median"] for t in tols]
            ys = [by_key[(skey, t)]["runtime_ms_median"] for t in tols]
            slope, intercept, r2 = linear_ols(xs, ys)
            assert entry["n"] == len(tols)
            close(slope * 1000.0, entry["slope_us_per_nfe"], 0.002, f"{prec} {name} slope")
            close(intercept, entry["intercept_ms"], 0.002, f"{prec} {name} intercept")
            close(r2, entry["r2"], 1e-5, f"{prec} {name} r2")
            checked += 1
    assert checked == 12
    print(f"[REGRESSIONS] All {checked}/12 sensitivity regressions (slope, intercept, R^2) recomputed & matched.")


def main():
    for rel, expected_sha in EXPECTED_CKPTS.items():
        p = ROOT / rel
        assert p.is_file(), f"Missing checkpoint: {rel}"
        assert sha256_file(p) == expected_sha, f"Checkpoint SHA mismatch: {rel}"

    by64 = audit_precision_run("float64", F64_DIR)
    by32 = audit_precision_run("float32", F32_DIR)
    audit_all_12_regressions(by64, by32)

    # Historical LV float32 T3 NFE=698 reproduction
    lv32_t3 = by32[("lv", "T3")]
    assert int(lv32_t3["nfe_median"]) == 698
    close(lv32_t3["phys_rel_l2"], 0.45879425, 1e-5, "LV f32 T3 phys_rel_l2")

    # Verify key comparison ratios & rejection percentages
    comp = json.loads((DIAG_DIR / "f32_vs_f64_comparison.json").read_text(encoding="utf-8"))
    for skey in EXPECTED_SYSTEMS:
        for row in comp["systems"][skey]["rows"]:
            tid = row["tol_id"]
            r32, r64 = by32[(skey, tid)], by64[(skey, tid)]
            close(r32["runtime_ms_median"] / r64["runtime_ms_median"], row["rt_ratio_32_64"], 1e-4, f"{skey} {tid} rt_ratio")
            close(r32["nfe_median"] - r64["nfe_median"], row["dnfe"], 1e-6, f"{skey} {tid} dnfe")
            close((r32["nfe_median"] - r64["nfe_median"]) / r64["nfe_median"] * 100.0, row["dnfe_pct"], 1e-3, f"{skey} {tid} dnfe_pct")

    # LV T1 diagnostic checks
    diag = json.loads((DIAG_DIR / "lv_t1_and_regression_diag.json").read_text(encoding="utf-8"))
    for prec in ("float64", "float32"):
        d = diag["lv_t1_diagnostics"][prec]
        assert d["nfe"] == 2 + 6 * (d["accepted_steps"] + d["rejected_steps"]) == 158
        close(d["rejected_steps"] / (d["accepted_steps"] + d["rejected_steps"]) * 100.0, d["rejection_pct"], 1e-4)
        assert d["all_finite"] and d["violates_nonnegativity"] and d["num_err"]["rel_l2"] > 1e13

    print("[COMPARE] 20 configs, 300 RT + 300 NFE obs, ratios, rejection %, LV f32 T3=698, both LV T1 blow-ups verified.")
    print("Exp 4A strengthened independent audit PASSED.")


if __name__ == "__main__":
    sys.exit(main())
