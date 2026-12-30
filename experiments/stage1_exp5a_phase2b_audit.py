"""Experiment 5A Phase 2B: Pilot Audit, BDF Deep Error Diagnostics,
Bounded DOP853 mu=50/100 Cross-Checks & Frozen 168-Config Protocol.

Untimed diagnostics only. Does NOT run the 168-config benchmark matrix.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
from scipy.integrate import solve_ivp

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.systems import VanDerPol
from experiments.stage1_exp5a_runner import DiagnosticRHSWrapper, EvaluationCapExceeded

P1_DIR = ROOT_DIR / "runs" / "exp5a_phase1" / "20261230T072634Z_exp5a_phase1"
PILOT_DIR = ROOT_DIR / "runs" / "exp5a_phase2_pilot" / "20261230T074058Z_exp5a_phase2_pilot"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def q_lin(vals: list[float], p: float) -> float:
    s = sorted(vals)
    idx = p * (len(s) - 1)
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    return float(s[lo]) if lo == hi else float(s[lo] + (idx - lo) * (s[hi] - s[lo]))


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    nb = float(np.linalg.norm(b))
    return float(np.linalg.norm(a - b) / nb) if nb > 0 else float(np.linalg.norm(a - b))


def trapz_rel_l2(t: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    num = np.trapezoid(np.sum((a - b) ** 2, axis=0), t)
    den = np.trapezoid(np.sum(b ** 2, axis=0), t)
    return float(math.sqrt(max(num, 0.0) / max(den, 1e-30)))


def audit_pilot() -> dict[str, Any]:
    data = json.loads((PILOT_DIR / "exp5a_pilot_results.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((PILOT_DIR / "exp5a_pilot_results.csv").read_text(encoding="utf-8").splitlines()))
    recs = data["records"]
    assert len(recs) == 36 and len(rows) == 36 and len(data["execution_log"]) == 252
    rec_by_id = {r["config_id"]: r for r in recs}
    for r in recs:
        ts = r["raw_runtimes_ms"]
        assert len(ts) == 7 and all(math.isfinite(x) for x in ts)
        med = statistics.median(ts)
        iqr = q_lin(ts, 0.75) - q_lin(ts, 0.25)
        assert math.isclose(med, r["runtime_ms_median"], abs_tol=1e-4)
        assert math.isclose(iqr, r["runtime_ms_iqr"], abs_tol=1e-4)
        assert math.isclose(100.0 * iqr / med, r["runtime_iqr_pct"], abs_tol=1e-3)
        assert r["hidden_fd_evals"] == r["actual_state_vectors_evaluated"] - r["reported_nfev"]
    for row in rows:
        r = rec_by_id[row["config_id"]]
        for col in ("reported_nfev", "actual_rhs_callbacks", "actual_state_vectors_evaluated", "hidden_fd_evals", "njev", "nlu", "accepted_steps"):
            assert int(row[col]) == int(r[col]), f"CSV mismatch {row['config_id']} {col}"
        for col in ("runtime_ms_median", "runtime_iqr_pct", "num_rel_l2"):
            assert math.isclose(float(row[col]), float(r[col]), rel_tol=1e-9, abs_tol=1e-9)
    return {
        "status": "PASSED",
        "config_count": 36,
        "measured_observations": 252,
        "csv_json_parity": True,
        "high_variability_configs": [r["config_id"] for r in recs if r["high_variability_flag"]],
    }


def diagnose_bdf_deep(p1_sum: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for mu in (50, 100):
        vdp = VanDerPol(mu=float(mu))
        cyc = p1_sum["by_mu"][str(mu)]["cycle_discovery"]
        dur = float(cyc["cycle_t_end"]) - float(cyc["cycle_t_start"])
        y0 = np.asarray(cyc["y0_cycle"], dtype=np.float64)

        def ev(ti, yi): return float(yi[0])
        ev.direction = 1.0

        # Original 300-pt grid & dense 10,000-pt grid
        t300 = np.linspace(0.0, dur, 300, dtype=np.float64)
        t10k = np.linspace(0.0, dur, 10000, dtype=np.float64)

        sr_dense = solve_ivp(vdp.rhs, (0.0, dur), y0, method="Radau", jac=vdp.jacobian, dense_output=True, rtol=1e-12, atol=1e-14, events=[ev])
        sb_dense = solve_ivp(vdp.rhs, (0.0, dur), y0, method="BDF", jac=vdp.jacobian, dense_output=True, rtol=1e-5, atol=1e-7, events=[ev])
        assert sr_dense.success and sb_dense.success

        yr300, yb300 = sr_dense.sol(t300), sb_dense.sol(t300)
        yr10k, yb10k = sr_dense.sol(t10k), sb_dense.sol(t10k)

        # Shift BDF time by rising-crossing lag (diagnostic phase alignment ONLY; unaligned stays primary!)
        lag = float(sb_dense.t_events[0][-1] - sr_dense.t_events[0][-1]) if (len(sr_dense.t_events[0]) and len(sb_dense.t_events[0])) else 0.0
        # Handle cycle wrapping if lag is close to +-period
        period = float(cyc["mean_period"])
        if abs(lag) > 0.5 * period:
            lag = lag - round(lag / period) * period

        t_inner = t10k[(t10k >= max(0.0, -lag)) & (t10k <= min(dur, dur - lag))]
        yr_al = sr_dense.sol(t_inner)
        yb_al = sb_dense.sol(t_inner + lag)

        out[str(mu)] = {
            "grid300_unaligned_rel_l2": rel_l2(yb300, yr300),
            "grid10k_unaligned_rel_l2": rel_l2(yb10k, yr10k),
            "grid10k_trapz_rel_l2": trapz_rel_l2(t10k, yb10k, yr10k),
            "grid10k_comp_rel_l2": [rel_l2(yb10k[0], yr10k[0]), rel_l2(yb10k[1], yr10k[1])],
            "true_peak_abs_y2_radau_10k": float(np.max(np.abs(yr10k[1]))),
            "true_peak_abs_y2_bdf_10k": float(np.max(np.abs(yb10k[1]))),
            "crossing_lag_wrapped_s": lag,
            "crossing_lag_pct_of_period": float(100.0 * lag / period),
            "phase_aligned_10k_rel_l2": rel_l2(yb_al, yr_al),
            "phase_aligned_10k_trapz_rel_l2": trapz_rel_l2(t_inner, yb_al, yr_al),
            "endpoint_abs_diff_10k": [float(abs(yb10k[0, -1] - yr10k[0, -1])), float(abs(yb10k[1, -1] - yr10k[1, -1]))],
        }
    return out


def crosscheck_dop853_stiff(p1_sum: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for mu in (50, 100):
        vdp = VanDerPol(mu=float(mu))
        cyc = p1_sum["by_mu"][str(mu)]["cycle_discovery"]
        dur = float(cyc["cycle_t_end"]) - float(cyc["cycle_t_start"])
        y0 = np.asarray(cyc["y0_cycle"], dtype=np.float64)
        t300 = np.linspace(0.0, dur, 300, dtype=np.float64)
        sr = solve_ivp(vdp.rhs, (0.0, dur), y0, method="Radau", jac=vdp.jacobian, t_eval=t300, rtol=1e-12, atol=1e-14)
        wrap = DiagnosticRHSWrapper(vdp.rhs, max_evals=1_000_000)
        try:
            sd = solve_ivp(wrap, (0.0, dur), y0, method="DOP853", t_eval=t300, rtol=1e-12, atol=1e-14)
            out[str(mu)] = {
                "success": bool(sd.success),
                "message": str(sd.message),
                "nfev": int(sd.nfev),
                "rel_l2_vs_radau": rel_l2(sd.y, sr.y) if sd.success else None,
                "max_abs_diff": float(np.max(np.abs(sd.y - sr.y))) if sd.success else None,
            }
        except EvaluationCapExceeded as exc:
            out[str(mu)] = {"success": False, "status": "CAP_EXCEEDED_1M", "message": str(exc), "state_vectors": wrap.state_vectors_evaluated}
    return out


def main() -> int:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_exp5a_phase2b"
    out_dir = ROOT_DIR / "runs" / "exp5a_phase2b" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    p1_sum = json.loads((P1_DIR / "phase1_summary.json").read_text(encoding="utf-8"))

    print("[1/3] Auditing Phase 2 pilot (36 configs, 252 obs)...")
    audit = audit_pilot()
    print("  Pilot audit:", audit)

    print("[2/3] Deep untimed BDF error diagnostics (mu=50, 100)...")
    bdf_diag = diagnose_bdf_deep(p1_sum)
    print(json.dumps(bdf_diag, indent=2))

    print("[3/3] Bounded independent DOP853 cross-check (5A-II mu=50, 100, cap=1M)...")
    d8 = crosscheck_dop853_stiff(p1_sum)
    print(json.dumps(d8, indent=2))

    frozen_168 = {
        "schema_version": "exp5a_final_168_protocol_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "studies": ["5A-I (fixed [0,30], y0=[2,0])", "5A-II (shifted [0,dur], exact y0_cycle)"],
        "strictly_separate_analysis": True,
        "mu_values": [1, 2, 5, 10, 25, 50, 100],
        "solvers": ["RK45", "DOP853", "Radau_ana", "Radau_fd", "BDF_ana", "BDF_fd"],
        "tolerance_tiers": {"primary": [1e-5, 1e-7], "secondary": [1e-7, 1e-9]},
        "config_count": 168,
        "warmups_per_config": 20,
        "measured_per_config": 15,
        "total_warmups": 3360,
        "total_measured": 2520,
        "total_executions": 5880,
        "max_eval_cap": 500000,
        "per_solve_watchdog_s": 60.0,
        "iqr_flag_threshold": 0.10,
        "primary_reference": "Radau (float64, rtol=1e-12, atol=1e-14)",
        "original_strict_8_of_14_preserved": True,
        "proposed_matched_accuracy_followup": "Separate post-168 study (not authorized yet)",
    }

    (out_dir / "phase2b_audit_and_diagnostics.json").write_text(
        json.dumps({"audit": audit, "bdf_deep_diagnostics": bdf_diag, "dop853_5aii_50_100": d8}, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "frozen_168_protocol.json").write_text(json.dumps(frozen_168, indent=2) + "\n", encoding="utf-8")
    csums = [f"{sha256_file(p)}  {p.relative_to(out_dir).as_posix()}" for p in sorted(out_dir.rglob("*")) if p.is_file()]
    (out_dir / "checksums.sha256").write_text("\n".join(csums) + "\n", encoding="utf-8")
    print(f"\n[DONE] Phase 2B saved to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
