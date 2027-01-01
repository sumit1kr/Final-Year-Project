"""Experiment 5B Phase 3D: Untimed Transition-Resolved Numerical Accuracy Validation.

Re-evaluates ALL 144 Phase 3B configurations with dense_output=True against tight
same-field Radau references using nested transition-resolved quadrature (1x..16x).
Also reconciles the 7/24 vs 6/24 AD-vs-FD bootstrap discrepancy using deterministic
per-pair seeding and 20,000 paired bootstrap resamples, and audits optimistic/expected/
pessimistic tie regrets. ZERO timed benchmarks, ZERO retraining.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
from scipy.integrate import solve_ivp
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.systems import VanDerPol
from experiments.audit_exp5b_phase3c import DEFAULT_EST_PATH, DEFAULT_P3B_DIR, _build_features, safe_json, sha256_file
from experiments.stage1_exp5b_phase2_train import build_transition_grid, set_single_thread, trapz_rel_l2
from experiments.stage1_exp5b_phase2g_e3 import build_e3_model
from experiments.stage1_exp5b_phase3a_pilot import _make_system_fns

DEFAULT_P1_DIR = ROOT / "runs" / "exp5b_phase1_data" / "pilot_v3"
DEFAULT_P2G_DIR = ROOT / "runs" / "exp5b_phase2g_e3" / "20261231T102632Z_e3_3model"
THRESHOLDS = (1e-2, 1e-3, 1e-4)
FLOOR = 1e-12


def _pair_seed(pair_id: str) -> int:
    return int(hashlib.sha256(pair_id.encode("utf-8")).hexdigest()[:8], 16)


def _boot_pair_20k(fd_raw: list[float], jac_raw: list[float], pair_id: str, n_boot: int = 20000) -> dict[str, Any]:
    diffs = np.asarray(fd_raw, dtype=np.float64) - np.asarray(jac_raw, dtype=np.float64)
    rng = np.random.default_rng(_pair_seed(pair_id))
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_boot, n))
    meds = np.median(diffs[idx], axis=1)
    lo, hi = float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))
    return {
        "pair_id": pair_id,
        "median_diff_ms": float(np.median(diffs)),
        "ci95_low_ms": lo,
        "ci95_high_ms": hi,
        "direction": "above_zero" if lo > 0 else ("below_zero" if hi < 0 else "spans_zero"),
    }


def main() -> int:
    t0_all = time.perf_counter()
    set_single_thread()
    p1 = json.loads((DEFAULT_P1_DIR / "phase1_dataset_summary.json").read_text(encoding="utf-8"))
    p2g = json.loads((DEFAULT_P2G_DIR / "phase2g_summary.json").read_text(encoding="utf-8"))
    p3b = json.loads((DEFAULT_P3B_DIR / "phase3b_full_summary.json").read_text(encoding="utf-8"))
    rows = p3b["rows"]
    est_doc = json.loads(DEFAULT_EST_PATH.read_text(encoding="utf-8"))

    # Load frozen E3 models (float64)
    e3_models = {}
    dur_2cyc = {}
    for mu in (10, 50, 100):
        dur_2cyc[mu] = float(p1["by_mu"][str(mu)]["two_cycle_duration"])
        tr = p2g["e3_training"][f"E3_{mu}"]
        m = build_e3_model(seed=42, dtype=torch.float64)
        m.load_state_dict(torch.load(tr["best_ckpt"], map_location="cpu", weights_only=True))
        m.eval()
        e3_models[mu] = (m, float(tr["x_mean"]), float(tr["x_std"]), float(tr["c_scale"]))

    def get_dur(mu: int, horizon: str) -> float:
        return 30.0 if horizon == "fixed_30" else dur_2cyc[mu]

    # Build tight same-field references + self-convergence check
    y0 = np.array([2.0, 0.0], dtype=np.float64)
    refs = {}
    ref_checks = {}
    for mu in (10, 50, 100):
        for hor in ("fixed_30", "two_cycle"):
            dur = get_dur(mu, hor)
            vdp = VanDerPol(mu=float(mu))
            sa = solve_ivp(vdp.rhs, (0.0, dur), y0, method="Radau", jac=vdp.jacobian, rtol=1e-12, atol=1e-14, dense_output=True)
            sa_c = solve_ivp(vdp.rhs, (0.0, dur), y0, method="Radau", jac=vdp.jacobian, rtol=1e-10, atol=1e-12, dense_output=True)
            tg_a = build_transition_grid(dur, sa.sol, sa_c.sol, float(mu), level=2)
            refs[(mu, "analytical", hor)] = sa
            ref_checks[f"mu{mu}_ana_{hor}"] = trapz_rel_l2(tg_a, sa_c.sol(tg_a), sa.sol(tg_a))

            m, xm, xs, cs = e3_models[mu]
            rf, jf = _make_system_fns("E3", mu, m, xm, xs, cs)
            se = solve_ivp(rf, (0.0, dur), y0, method="Radau", jac=jf, rtol=1e-11, atol=1e-13, dense_output=True)
            se_c = solve_ivp(rf, (0.0, dur), y0, method="Radau", jac=jf, rtol=1e-9, atol=1e-11, dense_output=True)
            tg_e = build_transition_grid(dur, se.sol, se_c.sol, float(mu), level=2)
            refs[(mu, "E3", hor)] = se
            ref_checks[f"mu{mu}_E3_{hor}"] = trapz_rel_l2(tg_e, se_c.sol(tg_e), se.sol(tg_e))

    # PART 3: Validate ALL 144 configs with dense_output=True & nested TR quadrature
    val_records = []
    conv_cnt = 0
    for i, r in enumerate(rows):
        mu, sys_n, hor = r["mu"], r["system"], r["horizon"]
        dur = get_dur(mu, hor)
        m, xm, xs, cs = e3_models[mu]
        rf, jf = _make_system_fns(sys_n, mu, m if sys_n == "E3" else None, xm, xs, cs)
        kw: dict[str, Any] = {"method": r["method"], "rtol": r["rtol"], "atol": r["atol"], "dense_output": True}
        if r["jac_mode"] in ("analytical", "ad"):
            kw["jac"] = jf
        sol = solve_ivp(rf, (0.0, dur), y0, **kw)
        ref = refs[(mu, sys_n, hor)]
        # Nested refinement levels: 1x, 2x, 4x, 8x (16x if needed)
        qvals = {}
        deltas = []
        converged = False
        final_lvl = 8
        for lvl in (1, 2, 4, 8):
            tg = build_transition_grid(dur, ref.sol, sol.sol, float(mu), level=lvl)
            qvals[f"{lvl}x"] = trapz_rel_l2(tg, sol.sol(tg), ref.sol(tg))
            if lvl == 8:
                t_fin, y_c, y_r = tg, sol.sol(tg), ref.sol(tg)
        vals_seq = [qvals["1x"], qvals["2x"], qvals["4x"], qvals["8x"]]
        for k in range(len(vals_seq) - 1):
            d = abs(vals_seq[k + 1] - vals_seq[k]) / max(vals_seq[k + 1], FLOOR)
            deltas.append(d)
        converged = (deltas[0] < 0.01 and deltas[1] < 0.01) or (deltas[1] < 0.01 and deltas[2] < 0.01)
        if not converged:
            tg16 = build_transition_grid(dur, ref.sol, sol.sol, float(mu), level=16)
            qvals["16x"] = trapz_rel_l2(tg16, sol.sol(tg16), ref.sol(tg16))
            d16 = abs(qvals["16x"] - qvals["8x"]) / max(qvals["16x"], FLOOR)
            deltas.append(d16)
            converged = (deltas[2] < 0.01 and d16 < 0.01)
            t_fin, y_c, y_r = tg16, sol.sol(tg16), ref.sol(tg16)
            final_lvl = 16
        if converged:
            conv_cnt += 1
        x_err = float(math.sqrt(np.trapezoid((y_c[0] - y_r[0]) ** 2, t_fin) / max(float(np.trapezoid(y_r[0] ** 2, t_fin)), 1e-30)))
        v_err = float(math.sqrt(np.trapezoid((y_c[1] - y_r[1]) ** 2, t_fin) / max(float(np.trapezoid(y_r[1] ** 2, t_fin)), 1e-30)))
        val_records.append({
            "config_id": r["config_id"], "mu": mu, "system": sys_n, "solver_label": r["solver_label"],
            "tier": r["tier"], "horizon": hor,
            "timed_nfev": r["reported_nfev"], "dense_diag_nfev": int(sol.nfev),
            "nfev_diff_dense_minus_timed": int(sol.nfev) - int(r["reported_nfev"]),
            "orig_300pt_err": r["num_err_same_field_teval"],
            "refined_tr_err": qvals[f"{final_lvl}x"],
            "refined_x_err": x_err, "refined_v_err": v_err,
            "final_level": f"{final_lvl}x", "n_quad_pts": int(len(t_fin)),
            "quad_converged": bool(converged), "deltas": deltas,
            "median_ms": r["median_ms"],
        })
        if (i + 1) % 36 == 0:
            print(f"  [VAL] {i+1}/144 validated ({conv_cnt}/{i+1} converged)")

    # PART 4: Before (300-pt) vs After (refined TR) accuracy-filtered winners
    by_id_val = {v["config_id"]: v for v in val_records}
    winner_changes = {f"{t:.0e}": [] for t in THRESHOLDS}
    elig_changes = {f"{t:.0e}": [] for t in THRESHOLDS}
    group_tables: dict[str, Any] = {f"{t:.0e}": {} for t in THRESHOLDS}
    for thr in THRESHOLDS:
        tk = f"{thr:.0e}"
        for mu in (10, 50, 100):
            for sys_n in ("analytical", "E3"):
                for tier in ("primary", "secondary"):
                    for hor in ("fixed_30", "two_cycle"):
                        gk = f"mu{mu}_{sys_n}_{tier}_{hor}"
                        grp = [r for r in rows if r["mu"] == mu and r["system"] == sys_n and r["tier"] == tier and r["horizon"] == hor]
                        eo = [r for r in grp if r["num_err_same_field_teval"] <= thr]
                        er = [r for r in grp if by_id_val[r["config_id"]]["refined_tr_err"] <= thr]
                        for r in grp:
                            ok_o = r["num_err_same_field_teval"] <= thr
                            ok_r = by_id_val[r["config_id"]]["refined_tr_err"] <= thr
                            if ok_o != ok_r:
                                elig_changes[tk].append({"config_id": r["config_id"], "orig_ok": ok_o, "ref_ok": ok_r, "orig_err": r["num_err_same_field_teval"], "ref_err": by_id_val[r["config_id"]]["refined_tr_err"]})
                        wo = min(eo, key=lambda x: x["median_ms"])["solver_label"] if eo else "NONE"
                        wr = min(er, key=lambda x: x["median_ms"])["solver_label"] if er else "NONE"
                        if wo != wr:
                            winner_changes[tk].append({"group": gk, "orig_winner": wo, "ref_winner": wr})
                        group_tables[tk][gk] = {"orig_n": len(eo), "ref_n": len(er), "orig_winner": wo, "ref_winner": wr}

    # PART 5: Reconcile AD vs FD bootstrap with deterministic per-pair seed & 20,000 resamples
    boot_20k = {"E3": {"Radau": {"above_zero": 0, "below_zero": 0, "spans_zero": 0}, "BDF": {"above_zero": 0, "below_zero": 0, "spans_zero": 0}},
                "analytical": {"Radau": {"above_zero": 0, "below_zero": 0, "spans_zero": 0}, "BDF": {"above_zero": 0, "below_zero": 0, "spans_zero": 0}},
                "pairs": []}
    for sys_n in ("analytical", "E3"):
        for r in rows:
            if r["system"] == sys_n and r["jac_mode"] in ("analytical", "ad"):
                fd_lbl = r["solver_label"].replace("_jac", "_FD")
                m = [x for x in rows if x["mu"] == r["mu"] and x["system"] == sys_n and x["tier"] == r["tier"] and x["horizon"] == r["horizon"] and x["solver_label"] == fd_lbl][0]
                bp = _boot_pair_20k(m["raw_ms"], r["raw_ms"], f"{sys_n}_{r['mu']}_{r['method']}_{r['tier']}_{r['horizon']}", n_boot=20000)
                boot_20k[sys_n][r["method"]][bp["direction"]] += 1
                boot_20k["pairs"].append(bp)

    # PART 6: Verify lin_B E3 max regret (0.84%) is expected vs pessimistic
    lin_b = [e for e in est_doc["estimators"] if e["estimator_id"] == "lin_B_nfe_njev_nlu"][0]
    coefs_b = np.asarray(lin_b["coefficients_ordered"], dtype=np.float64)
    scored_b = []
    for r in rows:
        if r["system"] == "E3":
            rc = dict(r)
            rc["_pred"] = float(np.dot(_build_features(r, lin_b), coefs_b))
            scored_b.append(rc)
    max_exp_r = max_pes_r = 0.0
    max_pes_g = ""
    for mu in (10, 50, 100):
        for tier in ("primary", "secondary"):
            for hor in ("fixed_30", "two_cycle"):
                grp = [r for r in scored_b if r["mu"] == mu and r["tier"] == tier and r["horizon"] == hor]
                mn = min(r["_pred"] for r in grp)
                sel = [r for r in grp if abs(r["_pred"] - mn) <= 1e-9]
                fr = min(r["median_ms"] for r in grp)
                pens = [100.0 * (r["median_ms"] / fr - 1.0) for r in sel]
                max_exp_r = max(max_exp_r, float(np.mean(pens)))
                if max(pens) > max_pes_r:
                    max_pes_r = max(pens)
                    max_pes_g = f"mu{mu}_{tier}_{hor}"

    out_dir = ROOT / "runs" / "exp5b_phase3d_accuracy"
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = {
        "schema_version": "exp5b_phase3d_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_sec": time.perf_counter() - t0_all,
        "configs_validated": len(val_records),
        "quad_converged_count": conv_cnt,
        "ref_self_conv_checks": ref_checks,
        "eligibility_changes": elig_changes,
        "winner_changes": winner_changes,
        "group_tables": group_tables,
        "bootstrap_20k_deterministic": {k: v for k, v in boot_20k.items() if k != "pairs"},
        "lin_B_e3_regret_check": {"max_expected_pct": max_exp_r, "max_pessimistic_pct": max_pes_r, "max_pessimistic_group": max_pes_g},
        "validation_records": val_records,
    }
    sp = out_dir / "phase3d_accuracy_summary.json"
    sp.write_text(json.dumps(safe_json(rep), indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    (out_dir / "checksums.sha256").write_text(f"{sha256_file(sp)}  phase3d_accuracy_summary.json\n", encoding="utf-8", newline="\n")

    print(f"\n[COMPLETE] Phase 3D: {conv_cnt}/144 quadrature converged in {rep['wall_sec']:.1f}s")
    print(f"Eligibility changes: { {k: len(v) for k, v in elig_changes.items()} }")
    print(f"Winner changes:      { {k: len(v) for k, v in winner_changes.items()} }")
    for tk, wc in winner_changes.items():
        for c in wc:
            print(f"  [{tk}] {c['group']}: {c['orig_winner']} -> {c['ref_winner']}")
    print(f"Bootstrap 20k (det): {rep['bootstrap_20k_deterministic']}")
    print(f"lin_B E3 max regret: expected={max_exp_r:.3f}% | pessimistic={max_pes_r:.3f}% ({max_pes_g})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
