"""Experiment 5B Phase 3B: Full 144-Configuration Computational Stiffness Benchmark.

Matrix:
  mu in [10, 50, 100] x {analytical, E3} x {RK45, DOP853, Radau_jac, Radau_FD, BDF_jac, BDF_FD}
  x {primary: 1e-5/1e-7, secondary: 1e-7/1e-9} x {fixed_30: [0,30], two_cycle: [0, 2*T_ref]}
  = 144 unique configurations (72 analytical, 72 neural E3)
  x (20 warmups + 15 measured rounds) = 2,880 warmups + 2,160 measured = 5,040 planned solves.

Randomization seed: 20270102 (distinct from Phase 3A pilot seed 20270101).
Incremental round-by-round JSONL checkpointing inside isolated timestamped output dir.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import queue as queue_mod
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import scipy
from scipy.integrate import solve_ivp
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.systems import VanDerPol
from experiments.stage1_exp5b_phase2_train import (
    safe_json_val,
    set_single_thread,
    sha256_file,
    write_strict_json,
)
from experiments.stage1_exp5b_phase2g_e3 import (
    DampingMLP1D,
    build_e3_model,
)
from experiments.stage1_exp5b_phase3_benchmark import (
    DEFAULT_ESTIMATORS,
    DEFAULT_MANIFEST,
    EXPECTED_ORIG_MANIFEST_SHA,
    resolve_manifest_checkpoint,
    verify_checkpoint_hash,
    verify_frozen_estimators,
)
from experiments.stage1_exp5b_phase3a_pilot import (
    _apply_frozen_p4_estimators,
    _make_system_fns,
    _run_microbenchmarks,
    resolve_and_verify_inputs,
)

DEFAULT_PROTOCOL = ROOT / "experiments" / "logs" / "exp5b" / "phase3b" / "frozen_phase3b_full_protocol.json"
DEFAULT_P1_DIR = ROOT / "experiments" / "logs" / "exp5b" / "phase1"
DEFAULT_P2G_DIR = ROOT / "experiments" / "logs" / "exp5b" / "phase2g"
DEFAULT_CKPT_DIR = DEFAULT_P2G_DIR / "checkpoints"
MUS = (10, 50, 100)
SYSTEMS = ("analytical", "E3")
SOLVERS = ("RK45", "DOP853", "Radau_jac", "Radau_FD", "BDF_jac", "BDF_FD")
TIERS = (("primary", 1e-5, 1e-7), ("secondary", 1e-7, 1e-9))
HORIZONS = ("fixed_30", "two_cycle")
N_OUT = 300
WARMUPS, MEASURED = 20, 15
INTERLEAVE_SEED = 20270102
MAX_DIAG_EVALS = 1_500_000
MAX_SOLVE_SEC = 90.0
ACC_THRESHOLDS = (1e-2, 1e-3, 1e-4)


def build_full_144_configs() -> list[dict[str, Any]]:
    cfgs = []
    for mu in MUS:
        for sys_name in SYSTEMS:
            for solver in SOLVERS:
                if solver in ("RK45", "DOP853"):
                    method, jac_mode = solver, "none"
                elif solver == "Radau_jac":
                    method, jac_mode = "Radau", ("analytical" if sys_name == "analytical" else "ad")
                elif solver == "Radau_FD":
                    method, jac_mode = "Radau", "finite_diff"
                elif solver == "BDF_jac":
                    method, jac_mode = "BDF", ("analytical" if sys_name == "analytical" else "ad")
                elif solver == "BDF_FD":
                    method, jac_mode = "BDF", "finite_diff"
                else:
                    raise ValueError(solver)
                for tier, rtol, atol in TIERS:
                    for horizon in HORIZONS:
                        cfgs.append({
                            "config_id": f"mu{mu}_{sys_name}_{solver}_{tier}_{horizon}",
                            "mu": mu, "system": sys_name, "solver_label": solver,
                            "method": method, "jac_mode": jac_mode,
                            "tier": tier, "rtol": rtol, "atol": atol, "horizon": horizon,
                        })
    return cfgs


def _compute_group_rankings(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Tie-aware NFE vs runtime inversion stats + accuracy-filtered fastest configs."""
    groups: dict[str, dict[str, Any]] = {}
    for mu in MUS:
        for sys_n in SYSTEMS:
            for tier, _, _ in TIERS:
                for horizon in HORIZONS:
                    gkey = f"mu{mu}_{sys_n}_{tier}_{horizon}"
                    grp = [r for r in rows if r["mu"] == mu and r["system"] == sys_n and r["tier"] == tier and r["horizon"] == horizon and r["status"] == "CONVERGED"]
                    if not grp:
                        groups[gkey] = {"n": 0}
                        continue
                    mn_nfe = min(r["reported_nfev"] for r in grp)
                    tied_min = [r for r in grp if r["reported_nfev"] == mn_nfe]
                    fast = min(grp, key=lambda r: r["median_ms"])
                    # Strict pairwise inversions (excluding NFE ties)
                    inv, non_tie_pairs = 0, 0
                    for i in range(len(grp)):
                        for j in range(i + 1, len(grp)):
                            a, b = grp[i], grp[j]
                            if a["reported_nfev"] != b["reported_nfev"]:
                                non_tie_pairs += 1
                                if (a["reported_nfev"] - b["reported_nfev"]) * (a["median_ms"] - b["median_ms"]) < 0:
                                    inv += 1
                    acc_best = {}
                    for thr in ACC_THRESHOLDS:
                        elig = [r for r in grp if r["num_err_same_field_teval"] <= thr]
                        if elig:
                            bf = min(elig, key=lambda r: r["median_ms"])
                            acc_best[f"{thr:.0e}"] = {"solver": bf["solver_label"], "median_ms": bf["median_ms"], "nfev": bf["reported_nfev"], "num_err": bf["num_err_same_field_teval"]}
                        else:
                            acc_best[f"{thr:.0e}"] = None
                    groups[gkey] = {
                        "n": len(grp),
                        "min_nfe_solvers": [r["solver_label"] for r in tied_min],
                        "fastest_solver": fast["solver_label"],
                        "fastest_ms": fast["median_ms"],
                        "fastest_in_min_nfe_set": any(r["solver_label"] == fast["solver_label"] for r in tied_min),
                        "opt_penalty": min(r["median_ms"] for r in tied_min) / max(fast["median_ms"], 1e-12),
                        "pes_penalty": max(r["median_ms"] for r in tied_min) / max(fast["median_ms"], 1e-12),
                        "strict_inversions": inv,
                        "non_tie_pairs": non_tie_pairs,
                        "accuracy_filtered_fastest": acc_best,
                    }
    return groups


def validate_phase3b_protocol(protocol_path: Path, cfgs: list[dict[str, Any]], est_sha: str) -> str:
    """Validate protocol sidecar SHA-256 and EVERY frozen field against the constructed matrix."""
    if not protocol_path.is_file():
        raise FileNotFoundError(f"Missing Phase 3B protocol: {protocol_path}")
    sidecar = Path(str(protocol_path) + ".sha256")
    if not sidecar.is_file():
        raise FileNotFoundError(f"Missing Phase 3B protocol sidecar: {sidecar}")
    proto_sha = sha256_file(protocol_path)
    expected_sha = sidecar.read_text(encoding="utf-8").split()[0].strip().lower()
    if proto_sha != expected_sha:
        raise AssertionError(f"Protocol SHA mismatch: {proto_sha} != {expected_sha}")
    proto = json.loads(protocol_path.read_text(encoding="utf-8"))
    if tuple(proto["mus"]) != MUS:
        raise AssertionError(f"Protocol mus mismatch: {proto['mus']} != {list(MUS)}")
    if tuple(proto["systems"]) != SYSTEMS:
        raise AssertionError(f"Protocol systems mismatch: {proto['systems']} != {list(SYSTEMS)}")
    if tuple(proto["solvers"]) != SOLVERS:
        raise AssertionError(f"Protocol solvers mismatch: {proto['solvers']} != {list(SOLVERS)}")
    exp_tiers = {t: {"rtol": r, "atol": a} for t, r, a in TIERS}
    if proto["tolerance_tiers"] != exp_tiers:
        raise AssertionError(f"Protocol tolerance_tiers mismatch: {proto['tolerance_tiers']} != {exp_tiers}")
    if set(proto["horizons"].keys()) != set(HORIZONS):
        raise AssertionError(f"Protocol horizons mismatch: {list(proto['horizons'].keys())} != {list(HORIZONS)}")
    if int(proto["output_points"]) != N_OUT or proto["dense_output_timed"] is not False:
        raise AssertionError("Protocol output settings mismatch")
    if proto["precision"] != "float64" or proto["device"] != "cpu_single_thread":
        raise AssertionError("Protocol precision/device mismatch")
    if int(proto["warmups_per_config"]) != WARMUPS or int(proto["measured_per_config"]) != MEASURED:
        raise AssertionError("Protocol warmup/measured counts mismatch")
    n_tot = len(cfgs)
    n_ana = sum(1 for c in cfgs if c["system"] == "analytical")
    n_neu = sum(1 for c in cfgs if c["system"] == "E3")
    if (
        int(proto["total_configurations"]) != n_tot
        or int(proto["analytical_configurations"]) != n_ana
        or int(proto["neural_configurations"]) != n_neu
        or int(proto["total_warmups"]) != n_tot * WARMUPS
        or int(proto["total_measured"]) != n_tot * MEASURED
        or int(proto["total_planned_solves"]) != n_tot * (WARMUPS + MEASURED)
    ):
        raise AssertionError("Protocol matrix count totals mismatch")
    if int(proto["interleaving_seed"]) != INTERLEAVE_SEED:
        raise AssertionError(f"Protocol interleaving_seed mismatch: {proto['interleaving_seed']} != {INTERLEAVE_SEED}")
    if int(proto["per_solve_diag_eval_cap"]) != MAX_DIAG_EVALS or float(proto["per_solve_diag_wall_cap_sec"]) != MAX_SOLVE_SEC:
        raise AssertionError("Protocol diagnostic cap mismatch")
    if tuple(proto["accuracy_filter_thresholds"]) != ACC_THRESHOLDS:
        raise AssertionError("Protocol accuracy_filter_thresholds mismatch")
    if proto["frozen_e3_manifest_sha256"].lower() != EXPECTED_ORIG_MANIFEST_SHA:
        raise AssertionError("Protocol frozen_e3_manifest_sha256 mismatch")
    if proto["frozen_phase4_estimators_sha256"].lower() != est_sha.lower():
        raise AssertionError("Protocol frozen_phase4_estimators_sha256 mismatch")
    return proto_sha


def _full_session_worker(
    cfgs: list[dict[str, Any]],
    p1_dir_str: str,
    p2g_dir_str: str,
    resolved_ckpts: dict[str, tuple[str, str]],
    out_dir_str: str,
    q: Any,
) -> None:
    try:
        set_single_thread()
        t_all = time.perf_counter()
        out_dir = Path(out_dir_str)
        p1 = json.loads((Path(p1_dir_str) / "phase1_dataset_summary.json").read_text(encoding="utf-8"))
        p2g = json.loads((Path(p2g_dir_str) / "phase2g_summary.json").read_text(encoding="utf-8"))

        e3_models: dict[int, tuple[DampingMLP1D, float, float, float]] = {}
        dur_by_mu: dict[int, float] = {}
        for mu in MUS:
            mu_s = str(mu)
            if mu_s not in resolved_ckpts:
                raise KeyError(f"Missing preflight-verified checkpoint entry for mu={mu_s}")
            ckpt_str, expected_sha = resolved_ckpts[mu_s]
            ckpt_path = Path(ckpt_str)
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Preflight checkpoint disappeared before load: {ckpt_path}")
            verify_checkpoint_hash(ckpt_path, expected_sha)
            dur_by_mu[mu] = float(p1["by_mu"][mu_s]["two_cycle_duration"])
            tr = p2g["e3_training"][f"E3_{mu}"]
            m = build_e3_model(seed=42, dtype=torch.float64)
            m.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
            m.eval()
            e3_models[mu] = (m, float(tr["x_mean"]), float(tr["x_std"]), float(tr["c_scale"]))

        def get_dur(mu: int, horizon: str) -> float:
            return 30.0 if horizon == "fixed_30" else dur_by_mu[mu]

        # Microbenchmarks (slow & transition separately!)
        micro = {}
        for mu in MUS:
            z = np.load(Path(p1_dir_str) / f"vdp_mu{mu}_dataset.npz", allow_pickle=True)
            tx_e, tc_e = z["test_x"], z["test_cats"]
            m, xm, xs, cs = e3_models[mu]
            micro[str(mu)] = {
                "all_rep": _run_microbenchmarks(mu, m, xm, xs, cs, tx_e[::3]),
                "slow": _run_microbenchmarks(mu, m, xm, xs, cs, tx_e[tc_e == "slow"][::2]),
                "transition": _run_microbenchmarks(mu, m, xm, xs, cs, tx_e[np.isin(tc_e, ["trans_pos", "trans_neg"])][::2]),
            }

        # Converged references per (mu, system, horizon)
        y0 = np.array([2.0, 0.0], dtype=np.float64)
        refs: dict[tuple[int, str, str], Any] = {}
        for mu in MUS:
            for horizon in HORIZONS:
                dur = get_dur(mu, horizon)
                vdp = VanDerPol(mu=float(mu))
                refs[(mu, "analytical", horizon)] = solve_ivp(vdp.rhs, (0.0, dur), y0, method="Radau", jac=vdp.jacobian, rtol=1e-12, atol=1e-14, dense_output=True)
                m, xm, xs, cs = e3_models[mu]
                rf, jf = _make_system_fns("E3", mu, m, xm, xs, cs)
                refs[(mu, "E3", horizon)] = solve_ivp(rf, (0.0, dur), y0, method="Radau", jac=jf, rtol=1e-11, atol=1e-13, dense_output=True)

        # Stage 1: Untimed instrumented diagnostic pass (all 144 configs)
        diag_by_id: dict[str, dict[str, Any]] = {}
        feasible: list[dict[str, Any]] = []
        for idx, c in enumerate(cfgs):
            mu, sys_n, horizon = c["mu"], c["system"], c["horizon"]
            dur = get_dur(mu, horizon)
            t_eval = np.linspace(0.0, dur, N_OUT, dtype=np.float64)
            m, xm, xs, cs = e3_models[mu]
            r_raw, j_raw = _make_system_fns(sys_n, mu, m if sys_n == "E3" else None, xm, xs, cs)
            rhs_cb, state_eval, nn_rhs, nn_jac = [0], [0], [0], [0]
            t0_c = time.perf_counter()
            def wr_rhs(t, y):
                rhs_cb[0] += 1
                ya = np.asarray(y, dtype=np.float64)
                state_eval[0] += (1 if ya.ndim == 1 else int(ya.shape[-1]))
                if sys_n == "E3":
                    nn_rhs[0] += 1
                if state_eval[0] > MAX_DIAG_EVALS or (time.perf_counter() - t0_c) > MAX_SOLVE_SEC:
                    raise RuntimeError("DIAG_CAP_EXCEEDED")
                return r_raw(t, y)
            def wr_jac(t, y):
                if sys_n == "E3":
                    nn_jac[0] += 1
                return j_raw(t, y)
            kw: dict[str, Any] = {"method": c["method"], "rtol": c["rtol"], "atol": c["atol"], "t_eval": t_eval, "dense_output": False}
            if c["jac_mode"] in ("analytical", "ad"):
                kw["jac"] = wr_jac
            try:
                sol = solve_ivp(wr_rhs, (0.0, dur), y0, **kw)
                if not sol.success or not np.all(np.isfinite(sol.y)):
                    raise RuntimeError(f"SOLVER_FAILED: {sol.message}")
                # True internal accepted steps (no t_eval!)
                kw_m = {"method": c["method"], "rtol": c["rtol"], "atol": c["atol"], "dense_output": False}
                if c["jac_mode"] in ("analytical", "ad"):
                    kw_m["jac"] = j_raw
                sol_m = solve_ivp(r_raw, (0.0, dur), y0, **kw_m)
                acc_steps = int(len(sol_m.t) - 1) if sol_m.success else None
                y_ref = refs[(mu, sys_n, horizon)].sol(t_eval)
                y_ana = refs[(mu, "analytical", horizon)].sol(t_eval)
                num_err = float(np.linalg.norm(sol.y - y_ref) / max(float(np.linalg.norm(y_ref)), 1e-30))
                phys_err = float(np.linalg.norm(sol.y - y_ana) / max(float(np.linalg.norm(y_ana)), 1e-30))
                rep_nfe = int(sol.nfev)
                hfd = max(0, state_eval[0] - rep_nfe)
                diag_by_id[c["config_id"]] = {
                    "status": "CONVERGED", "reported_nfev": rep_nfe, "rhs_callbacks": rhs_cb[0],
                    "state_vectors_eval": state_eval[0], "hidden_fd_evals": hfd,
                    "hidden_fd_pct_nfev": 100.0 * hfd / max(rep_nfe, 1),
                    "hidden_fd_pct_actual": 100.0 * hfd / max(state_eval[0], 1),
                    "nn_fwd_in_rhs": nn_rhs[0], "nn_fwd_in_ad_jac": nn_jac[0],
                    "nn_fwd_total": nn_rhs[0] + nn_jac[0],
                    "njev": int(getattr(sol, "njev", 0)), "nlu": int(getattr(sol, "nlu", 0)),
                    "accepted_internal_steps": acc_steps,
                    "num_err_same_field_teval": num_err, "phys_err_vs_ana_teval": phys_err,
                }
                feasible.append(c)
            except Exception as e:
                diag_by_id[c["config_id"]] = {"status": "FAILED", "reason": f"{type(e).__name__}: {e}", "state_vectors_eval": state_eval[0]}
            if (idx + 1) % 36 == 0:
                print(f"  [DIAG] {idx+1}/{len(cfgs)} checked ({len(feasible)} feasible)")

        # Stage 2: 20 warmups per feasible config (untimed)
        print(f"  [WARMUP] Running {WARMUPS} warmups x {len(feasible)} feasible configs...")
        for c in feasible:
            mu, sys_n, horizon = c["mu"], c["system"], c["horizon"]
            dur = get_dur(mu, horizon)
            t_eval = np.linspace(0.0, dur, N_OUT, dtype=np.float64)
            m, xm, xs, cs = e3_models[mu]
            rf, jf = _make_system_fns(sys_n, mu, m if sys_n == "E3" else None, xm, xs, cs)
            kw_w: dict[str, Any] = {"method": c["method"], "rtol": c["rtol"], "atol": c["atol"], "t_eval": t_eval, "dense_output": False}
            if c["jac_mode"] in ("analytical", "ad"):
                kw_w["jac"] = jf
            for _ in range(WARMUPS):
                solve_ivp(rf, (0.0, dur), y0, **kw_w)

        # Stage 3: 15 randomized interleaved measured rounds with incremental JSONL checkpointing!
        rng = np.random.default_rng(INTERLEAVE_SEED)
        raw_timings: dict[str, list[float]] = {c["config_id"]: [] for c in feasible}
        exec_log = out_dir / "execution_order.jsonl"
        with exec_log.open("w", encoding="utf-8", newline="\n") as logf:
            for rnd in range(1, MEASURED + 1):
                t_r0 = time.perf_counter()
                order = rng.permutation(len(feasible))
                for pos, ic in enumerate(order):
                    c = feasible[int(ic)]
                    mu, sys_n, horizon = c["mu"], c["system"], c["horizon"]
                    dur = get_dur(mu, horizon)
                    t_eval = np.linspace(0.0, dur, N_OUT, dtype=np.float64)
                    m, xm, xs, cs = e3_models[mu]
                    rf, jf = _make_system_fns(sys_n, mu, m if sys_n == "E3" else None, xm, xs, cs)
                    kw_t: dict[str, Any] = {"method": c["method"], "rtol": c["rtol"], "atol": c["atol"], "t_eval": t_eval, "dense_output": False}
                    if c["jac_mode"] in ("analytical", "ad"):
                        kw_t["jac"] = jf
                    t0 = time.perf_counter_ns()
                    sol_t = solve_ivp(rf, (0.0, dur), y0, **kw_t)
                    ms = (time.perf_counter_ns() - t0) * 1e-6
                    raw_timings[c["config_id"]].append(float(ms))
                    logf.write(json.dumps({"round": rnd, "pos": pos, "config_id": c["config_id"], "elapsed_ms": float(ms), "nfev": int(sol_t.nfev)}) + "\n")
                logf.flush()
                print(f"  [ROUND {rnd:2d}/{MEASURED}] completed in {time.perf_counter()-t_r0:.1f}s")

        # Assemble final rows + P1-P5 proxies
        rows = []
        for c in cfgs:
            cid = c["config_id"]
            d = diag_by_id[cid]
            mic = micro[str(c["mu"])]["all_rep"]
            rhs_us = mic["ana_rhs"]["median_us"] if c["system"] == "analytical" else mic["e3_rhs_complete"]["median_us"]
            jac_us = mic["ana_jac"]["median_us"] if c["system"] == "analytical" else mic["e3_jac_ad"]["median_us"]
            if d["status"] == "CONVERGED":
                ts_ms = np.array(raw_timings[cid], dtype=np.float64)
                med = float(np.median(ts_ms))
                iqr = float(np.percentile(ts_ms, 75) - np.percentile(ts_ms, 25))
                p3 = (d["reported_nfev"] * rhs_us) * 1e-3
                p4 = (d["state_vectors_eval"] * rhs_us) * 1e-3
                p5 = ((d["state_vectors_eval"] * rhs_us + d["njev"] * jac_us) * 1e-3) if c["jac_mode"] in ("analytical", "ad") else p4
                rows.append({
                    **c, **d,
                    "raw_ms": raw_timings[cid],
                    "median_ms": med, "min_ms": float(np.min(ts_ms)), "max_ms": float(np.max(ts_ms)),
                    "iqr_ms": iqr, "iqr_over_med_pct": 100.0 * iqr / max(med, 1e-12),
                    "high_variability": bool(iqr / max(med, 1e-12) > 0.10),
                    "ms_per_nfev": med / max(d["reported_nfev"], 1),
                    "P1_nfev": d["reported_nfev"], "P2_actual_rhs": d["state_vectors_eval"],
                    "P3_nfev_x_rhs_ms": p3, "P4_actual_rhs_x_rhs_ms": p4, "P5_nonoverlap_ms": p5,
                    "residual_ms": med - p5,
                })
            else:
                rows.append({**c, **d, "raw_ms": [], "median_ms": None})

        rankings = _compute_group_rankings(rows)
        q.put({
            "status": "SUCCESS", "wall_sec": time.perf_counter() - t_all,
            "microbenchmarks": micro, "rows": rows, "rankings": rankings,
        })
    except Exception as e:
        q.put({"status": "FAILED", "reason": f"{type(e).__name__}: {e}"})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--p1-dir", type=Path, default=DEFAULT_P1_DIR)
    parser.add_argument("--p2g-dir", type=Path, default=DEFAULT_P2G_DIR)
    parser.add_argument("--ckpt-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    p1_dir = args.p1_dir.resolve()
    p2g_dir = args.p2g_dir.resolve()
    manifest_path = args.manifest.resolve()
    protocol_path = args.protocol.resolve()

    cfgs = build_full_144_configs()
    if args.dry_run:
        est = verify_frozen_estimators()
        proto_sha = validate_phase3b_protocol(protocol_path, cfgs, est["sha256"])
        _, resolved_ckpts = resolve_and_verify_inputs(p1_dir, p2g_dir, args.ckpt_dir, manifest_path, MUS)
        print(json.dumps({
            "dry_run": True, "configurations": len(cfgs),
            "analytical_configs": sum(1 for c in cfgs if c["system"] == "analytical"),
            "neural_configs": sum(1 for c in cfgs if c["system"] == "E3"),
            "warmups": len(cfgs) * WARMUPS, "measured": len(cfgs) * MEASURED,
            "total_planned_solves": len(cfgs) * (WARMUPS + MEASURED),
            "interleaving_seed": INTERLEAVE_SEED,
            "protocol_path": str(protocol_path),
            "protocol_sha256": proto_sha,
            "manifest_path": str(manifest_path),
            "manifest_sha256": sha256_file(manifest_path),
            "p1_dir": str(p1_dir),
            "p2g_dir": str(p2g_dir),
            "ckpt_dir": str((args.ckpt_dir or (p2g_dir / "checkpoints")).resolve()),
            "checkpoints_verified": {k: v[0] for k, v in resolved_ckpts.items()},
            "frozen_estimators_verified": est["verified"],
        }, indent=2))
        return 0

    if not args.execute or os.environ.get("CONFIRM_EXP5B_PHASE3B") != "1":
        print("BLOCKED: pass --execute with CONFIRM_EXP5B_PHASE3B=1.")
        return 2

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.output_dir or (ROOT / "runs" / "exp5b_phase3b_full" / f"{ts}_full_144cfg")
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"BLOCKED: non-empty output dir: {out_dir}")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    # Identical validation as dry-run: protocol SHA + contents, estimators, summaries, datasets, checkpoints
    est = verify_frozen_estimators()
    proto_sha = validate_phase3b_protocol(protocol_path, cfgs, est["sha256"])
    _, resolved_ckpts = resolve_and_verify_inputs(p1_dir, p2g_dir, args.ckpt_dir, manifest_path, MUS)

    print(f"[PREFLIGHT] Protocol, manifest, 3 E3 checkpoints, and Phase 4 estimators verified.")
    print(f"[EXECUTE] Launching 144-config benchmark (5,040 planned solves) in single-thread worker...")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_full_session_worker, args=(cfgs, str(p1_dir), str(p2g_dir), resolved_ckpts, str(out_dir), q))
    p.start()
    try:
        res = q.get(timeout=2400.0)
        p.join(timeout=20.0)
    except queue_mod.Empty:
        if p.is_alive():
            p.terminate()
            p.join(timeout=5.0)
        print("FAILED: full benchmark watchdog timeout (2400s)")
        return 1

    if res["status"] != "SUCCESS":
        print(f"FAILED: {res.get('reason')}")
        return 1

    p4_eval = _apply_frozen_p4_estimators(res["rows"], DEFAULT_ESTIMATORS)
    summary = {
        "schema_version": "exp5b_phase3b_full_v1", "created_utc": ts,
        "protocol_sha256": proto_sha, "manifest_sha256": sha256_file(manifest_path),
        "frozen_estimators_sha256": est["sha256"], "interleaving_seed": INTERLEAVE_SEED,
        "environment": {
            "os": platform.platform(), "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__,
            "cpu_processor": platform.processor(),
        },
        "wall_sec": res["wall_sec"],
        "configurations": len(cfgs),
        "converged": sum(1 for r in res["rows"] if r["status"] == "CONVERGED"),
        "failed": sum(1 for r in res["rows"] if r["status"] != "CONVERGED"),
        "microbenchmarks": res["microbenchmarks"],
        "rows": res["rows"],
        "group_rankings": res["rankings"],
        "frozen_p4_estimator_transfer": p4_eval,
    }
    sp = out_dir / "phase3b_full_summary.json"
    write_strict_json(sp, summary)
    cp = out_dir / "phase3b_full_summary.csv"
    keys = ["config_id", "mu", "system", "solver_label", "method", "jac_mode", "tier", "horizon", "status", "reported_nfev", "rhs_callbacks", "state_vectors_eval", "hidden_fd_evals", "hidden_fd_pct_nfev", "hidden_fd_pct_actual", "nn_fwd_total", "njev", "nlu", "accepted_internal_steps", "median_ms", "iqr_over_med_pct", "high_variability", "num_err_same_field_teval", "phys_err_vs_ana_teval", "P5_nonoverlap_ms", "residual_ms"]
    with cp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(safe_json_val(res["rows"]))
    (out_dir / "checksums.sha256").write_text(f"{sha256_file(sp)}  phase3b_full_summary.json\n{sha256_file(cp)}  phase3b_full_summary.csv\n", encoding="utf-8", newline="\n")
    print(f"[COMPLETE] {summary['converged']}/144 converged in {res['wall_sec']:.1f}s -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
