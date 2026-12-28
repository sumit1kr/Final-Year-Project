"""Read-only independent numerical audit for Exp 3A primary pilot benchmark evidence.

Run from the repository root:
    python -B experiments/audit_exp3a_primary.py

Uses only the Python standard library and saved JSON/CSV files (no training, no benchmarking).
"""

from __future__ import annotations

import csv
import json
import statistics as st
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "experiments" / "logs" / "exp3a_pilot_primary"
JSON_PATH = DATA_DIR / "exp3a_pilot_primary_results_public.json"
CSV_PATH = DATA_DIR / "exp3a_pilot_primary_results.csv"


def main() -> int:
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    with CSV_PATH.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    recs = data["records"]
    assert len(recs) == 6 and len(rows) == 6, "Expected 6 configurations"
    assert len(data["execution_log"]) == 90, "Expected 90 execution_log entries"
    assert sum(len(r["raw_runtimes_ms"]) for r in recs) == 90, "Expected 90 raw runtime observations"
    assert data["high_variability_configs"] == [], "Expected 0 high-variability flags"

    rk_nfe_total = 0
    for rec, row in zip(recs, rows):
        raw = rec["raw_runtimes_ms"]
        nfes = rec["raw_nfes"]
        assert len(raw) == 15 and len(nfes) == 15
        assert rec["config_id"] == row["config_id"]
        assert not rec["high_variability_flag"]
        med = st.median(raw)
        q1, _, q3 = st.quantiles(raw, n=4, method="inclusive")
        iqr = q3 - q1
        assert abs(med - rec["runtime_ms_median"]) < 1e-5
        assert abs(iqr - rec["runtime_ms_iqr"]) < 1e-5
        assert abs(med - float(row["runtime_ms_median"])) < 1e-5
        assert abs(iqr - float(row["runtime_ms_iqr"])) < 1e-5
        assert abs(rec["nfe_median"] - float(row["nfe_median"])) < 1e-8
        if rec["solver_name"] == "rk4":
            assert all(n == 800 for n in nfes), f"Unexpected RK4 NFE: {nfes}"
            rk_nfe_total += len(nfes)
        tnet = (rec["nfe_median"] * rec["tf_median_us"]) / 1000.0
        tres = med - tnet
        assert tres > 0
        assert abs(tnet - rec["t_net_hat_ms"]) < 1e-5
        assert abs(tres - rec["t_residual_raw_ms_est"]) < 1e-5

    assert rk_nfe_total == 45, f"Expected 45 RK4 solves, got {rk_nfe_total}"

    # Verify paired round-by-round differences (15 rounds).
    by_round: dict[int, dict[str, float]] = {}
    for e in data["execution_log"]:
        by_round.setdefault(e["round_idx"], {})[e["config_id"]] = e["wall_ms"]
    assert len(by_round) == 15 and all(len(v) == 6 for v in by_round.values())

    p = "exp3a_pilot_primary_lv_w"
    pairs = [
        (f"{p}256_s42_part1_rk4", f"{p}64_s42_part1_rk4", "RK4 W256 - W64"),
        (f"{p}128_s42_part1_rk4", f"{p}64_s42_part1_rk4", "RK4 W128 - W64"),
        (f"{p}256_s42_part1_rk4", f"{p}128_s42_part1_rk4", "RK4 W256 - W128"),
        (f"{p}256_s42_part2_dopri5", f"{p}128_s42_part2_dopri5", "Dopri5 W256 - W128"),
        (f"{p}64_s42_part2_dopri5", f"{p}64_s42_part1_rk4", "W64 Dopri5 - RK4"),
        (f"{p}128_s42_part2_dopri5", f"{p}128_s42_part1_rk4", "W128 Dopri5 - RK4"),
        (f"{p}256_s42_part2_dopri5", f"{p}256_s42_part1_rk4", "W256 Dopri5 - RK4"),
    ]
    for a, b, label in pairs:
        diffs = [by_round[i][a] - by_round[i][b] for i in range(15)]
        med = st.median(diffs)
        q1, _, q3 = st.quantiles(diffs, n=4, method="inclusive")
        print(f"PAIRED {label}: med={med:+.4f} ms, IQR={q3 - q1:.4f} ms, pos={sum(d > 0 for d in diffs)}/15")

    rk = {r["width"]: r for r in recs if r["solver_name"] == "rk4"}
    dp = {r["width"]: r for r in recs if r["solver_name"] == "dopri5"}
    param_ratio = rk[256]["num_params"] / rk[64]["num_params"]
    tf_pct = (rk[256]["tf_median_us"] / rk[64]["tf_median_us"] - 1.0) * 100.0
    rk_pct = (rk[256]["runtime_ms_median"] / rk[64]["runtime_ms_median"] - 1.0) * 100.0
    dp_pct = (dp[256]["runtime_ms_median"] / dp[128]["runtime_ms_median"] - 1.0) * 100.0

    assert abs(param_ratio - 14.9652) < 0.01
    assert abs(tf_pct - 12.44) < 0.05
    assert abs(rk_pct - 7.26) < 0.05
    assert abs(dp_pct - 3.22) < 0.05
    assert [dp[w]["nfe_median"] for w in (64, 128, 256)] == [650.0, 680.0, 680.0]

    for w in (64, 128, 256):
        assert rk[w]["t_net_hat_ms"] > dp[w]["t_net_hat_ms"]
        assert rk[w]["runtime_ms_median"] < dp[w]["runtime_ms_median"]

    print(
        f"RATIOS OK: params={param_ratio:.2f}x, Tf=+{tf_pct:.2f}%, "
        f"RK4 W256/W64=+{rk_pct:.2f}%, Dopri5 W256/W128=+{dp_pct:.2f}%"
    )
    print("AUDIT PASSED: 6 configs, 90 obs, 45/45 RK4 NFE=800, CSV/JSON parity, residuals, paired diffs, ratios")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
