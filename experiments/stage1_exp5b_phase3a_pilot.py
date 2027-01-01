"""Experiment 5B Phase 3A: 24-Configuration Computational Stiffness Feasibility Pilot.

Matrix:
  mu in [10, 100] x {analytical, E3} x {RK45, DOP853, Radau_jac, Radau_FD, BDF_jac, BDF_FD}
  rtol=1e-5, atol=1e-7, horizon = [0, 2*T_ref], t_eval = linspace(0, 2*T_ref, 300), dense_output=False.
  5 warmups + 5 measured solves per config = 240 total pilot executions.
  Single-thread CPU, float64, deterministic randomized interleaved rounds inside one worker.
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
    build_transition_grid,
    safe_json_val,
    set_single_thread,
    sha256_file,
    trapz_rel_l2,
    write_strict_json,
)
from experiments.stage1_exp5b_phase2g_e3 import (
    DampingMLP1D,
    build_e3_model,
    e3_jacobian_ad,
    g1d_np,
)
from experiments.stage1_exp5b_phase3_benchmark import (
    DEFAULT_ESTIMATORS,
    DEFAULT_MANIFEST,
    resolve_manifest_checkpoint,
    verify_checkpoint_hash,
    verify_frozen_estimators,
)

DEFAULT_P1_DIR = ROOT / "experiments" / "logs" / "exp5b" / "phase1"
DEFAULT_P2G_DIR = ROOT / "experiments" / "logs" / "exp5b" / "phase2g"
DEFAULT_CKPT_DIR = DEFAULT_P2G_DIR / "checkpoints"
MUS = (10, 100)
SYSTEMS = ("analytical", "E3")
SOLVERS = ("RK45", "DOP853", "Radau_jac", "Radau_FD", "BDF_jac", "BDF_FD")
RTOL, ATOL = 1e-5, 1e-7
N_OUT = 300
WARMUPS, MEASURED = 5, 5
MAX_DIAG_EVALS = 500_000
MAX_SOLVE_SEC = 45.0


def build_pilot_24_configs() -> list[dict[str, Any]]:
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
                cfgs.append({
                    "config_id": f"mu{mu}_{sys_name}_{solver}",
                    "mu": mu, "system": sys_name, "solver_label": solver,
                    "method": method, "jac_mode": jac_mode, "rtol": RTOL, "atol": ATOL,
                })
    return cfgs


def _make_system_fns(sys_name: str, mu: int, e3_model: DampingMLP1D | None, xm: float, xs: float, cs: float):
    vdp = VanDerPol(mu=float(mu))
    if sys_name == "analytical":
        return vdp.rhs, vdp.jacobian
    assert e3_model is not None

    def rhs_fast(t: float, y: np.ndarray) -> np.ndarray:
        ya = np.asarray(y, dtype=np.float64)
        if ya.ndim == 1:
            g = float(g1d_np(e3_model, ya[0], xm, xs, cs))
            return np.array([ya[1], -ya[0] + ya[1] * g], dtype=np.float64)
        g = g1d_np(e3_model, ya[0], xm, xs, cs)
        return np.vstack([ya[1], -ya[0] + ya[1] * g])

    def jac_ad(t: float, y: np.ndarray) -> np.ndarray:
        with torch.enable_grad():
            return e3_jacobian_ad(e3_model, y, xm, xs, cs)

    return rhs_fast, jac_ad


def _run_microbenchmarks(mu: int, e3_model: DampingMLP1D, xm: float, xs: float, cs: float, rep_states: np.ndarray) -> dict[str, Any]:
    """High-repetition microsecond-scale isolated component latencies (float64 CPU)."""
    vdp = VanDerPol(mu=float(mu))
    rhs_e3, jac_e3 = _make_system_fns("E3", mu, e3_model, xm, xs, cs)

    def bench_fn(fn, n_warm: int = 200, n_rep: int = 2000) -> dict[str, float]:
        for _ in range(n_warm):
            fn()
        samples = np.empty(n_rep, dtype=np.float64)
        for i in range(n_rep):
            t0 = time.perf_counter_ns()
            fn()
            samples[i] = (time.perf_counter_ns() - t0) * 1e-3  # microseconds
        return {
            "median_us": float(np.median(samples)),
            "iqr_us": float(np.percentile(samples, 75) - np.percentile(samples, 25)),
            "min_us": float(np.min(samples)),
            "max_us": float(np.max(samples)),
            "n_rep": n_rep,
        }

    idx = [0]
    def next_y():
        y = rep_states[idx[0] % len(rep_states)]
        idx[0] += 1
        return y

    t_in_pre = torch.tensor([[(float(rep_states[0, 0]) - xm) / xs]], dtype=torch.float64)
    def pure_nn():
        with torch.inference_mode():
            return e3_model(t_in_pre)

    def np_to_torch():
        y0 = next_y()
        return torch.tensor([[(float(y0[0]) - xm) / xs]], dtype=torch.float64)

    return {
        "ana_rhs": bench_fn(lambda: vdp.rhs(0.0, next_y()), n_rep=4000),
        "ana_jac": bench_fn(lambda: vdp.jacobian(0.0, next_y()), n_rep=4000),
        "e3_rhs_complete": bench_fn(lambda: rhs_e3(0.0, next_y()), n_rep=2000),
        "e3_pure_nn_tensor": bench_fn(pure_nn, n_rep=2000),
        "e3_np_to_torch_tensor": bench_fn(np_to_torch, n_rep=2000),
        "e3_jac_ad": bench_fn(lambda: jac_e3(0.0, next_y()), n_warm=100, n_rep=500),
    }


def _apply_frozen_p4_estimators(rows: list[dict[str, Any]], est_path: Path) -> dict[str, Any]:
    """Zero-refit evaluation of all 10 frozen Exp 5A Phase 4 estimators on pilot rows."""
    raw = json.loads(est_path.read_text(encoding="utf-8"))
    # Map solver family names to Phase 4 family keys
    fam_map = {"RK45": "RK45", "DOP853": "DOP853", "Radau": "Radau", "BDF": "BDF"}
    out: dict[str, Any] = {"estimator_file": str(est_path), "models": {}}

    # Extract coefficients dict if present in Phase 4 frozen schema
    models_dict = raw.get("estimators", raw.get("models", {}))
    if not isinstance(models_dict, dict):
        return {"status": "SCHEMA_UNPARSED", "keys": list(raw.keys())}

    for m_name, m_obj in models_dict.items():
        if not isinstance(m_obj, dict):
            continue
        coefs = m_obj.get("coefficients", m_obj.get("coef_dict", {}))
        if not isinstance(coefs, dict):
            continue
        preds_ana, trues_ana, preds_e3, trues_e3 = [], [], [], []
        is_log = "log" in m_name.lower()
        for r in rows:
            if r["status"] != "CONVERGED" or r.get("median_ms") is None:
                continue
            fam = fam_map.get(r["method"])
            nfe = float(r["reported_nfev"])
            njev = float(r["njev"] or 0)
            nlu = float(r["nlu"] or 0)
            is_fd = 1.0 if r["jac_mode"] == "finite_diff" else 0.0
            # Evaluate linear combination of available named features
            try:
                if is_log:
                    x_map = {
                        "intercept": 1.0, "const": 1.0,
                        "log_nfe": math.log1p(nfe), "log_nfev": math.log1p(nfe),
                        "log_njev": math.log1p(njev), "log_nlu": math.log1p(nlu),
                        "is_fd": is_fd,
                    }
                else:
                    x_map = {
                        "intercept": 1.0, "const": 1.0,
                        "nfe": nfe, "nfev": nfe, "njev": njev, "nlu": nlu, "is_fd": is_fd,
                    }
                pred_val = 0.0
                for ck, cv in coefs.items():
                    if ck in x_map:
                        pred_val += float(cv) * x_map[ck]
                    elif fam and ck.endswith(fam):
                        if "nfe" in ck:
                            pred_val += float(cv) * (math.log1p(nfe) if is_log else nfe)
                        else:
                            pred_val += float(cv)
                pred_ms = math.expm1(pred_val) if is_log else pred_val
                if not math.isfinite(pred_ms):
                    continue
                if r["system"] == "analytical":
                    preds_ana.append(pred_ms)
                    trues_ana.append(float(r["median_ms"]))
                else:
                    preds_e3.append(pred_ms)
                    trues_e3.append(float(r["median_ms"]))
            except Exception:
                continue

        def _metrics(t_list, p_list):
            if not t_list:
                return None
            ta, pa = np.array(t_list), np.array(p_list)
            ape = 100.0 * np.abs(pa - ta) / np.maximum(ta, 1e-12)
            ss_tot = float(np.sum((ta - np.mean(ta)) ** 2))
            r2 = float(1.0 - np.sum((ta - pa) ** 2) / ss_tot) if ss_tot > 1e-30 else None
            return {
                "n": len(ta), "r2": r2,
                "mae_ms": float(np.mean(np.abs(pa - ta))),
                "rmse_ms": float(math.sqrt(np.mean((pa - ta) ** 2))),
                "mape_pct": float(np.mean(ape)),
                "median_ape_pct": float(np.median(ape)),
                "worst_ape_pct": float(np.max(ape)),
            }

        out["models"][m_name] = {"analytical_control": _metrics(trues_ana, preds_ana), "learned_e3": _metrics(trues_e3, preds_e3)}
    return out


def resolve_and_verify_inputs(
    p1_dir: Path,
    p2g_dir: Path,
    ckpt_dir_arg: Path | None,
    manifest_path: Path,
    mus: tuple[int, ...],
) -> tuple[dict[str, Any], dict[str, tuple[str, str]]]:
    """Resolve and verify summaries, datasets, manifest, and E3 checkpoints once during preflight."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    for summary_p in (p1_dir / "phase1_dataset_summary.json", p2g_dir / "phase2g_summary.json"):
        if not summary_p.is_file():
            raise FileNotFoundError(f"Missing required input summary: {summary_p}")
    for mu in mus:
        ds_p = p1_dir / f"vdp_mu{mu}_dataset.npz"
        if not ds_p.is_file():
            raise FileNotFoundError(f"Missing required dataset: {ds_p}")
    if ckpt_dir_arg is not None:
        ckpt_dir = ckpt_dir_arg.resolve()
        if not ckpt_dir.is_dir():
            raise FileNotFoundError(f"Explicitly supplied checkpoint directory does not exist: {ckpt_dir}")
    else:
        ckpt_dir = (p2g_dir / "checkpoints").resolve()
        if not ckpt_dir.is_dir():
            raise FileNotFoundError(f"Default checkpoint directory does not exist: {ckpt_dir}")
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    resolved_ckpts: dict[str, tuple[str, str]] = {}
    for mu in mus:
        mu_s = str(mu)
        expected_sha = man["checkpoints"][mu_s]["sha256"].lower()
        ck = ckpt_dir / f"vdp_mu{mu_s}_E3_best.pt"
        if not ck.is_file():
            raise FileNotFoundError(f"Missing checkpoint {ck} in {ckpt_dir} (no fallback to historical paths)")
        verify_checkpoint_hash(ck, expected_sha)
        resolved_ckpts[mu_s] = (str(ck.resolve()), expected_sha)
    return man, resolved_ckpts


def _single_session_worker(
    cfgs: list[dict[str, Any]],
    p1_dir_str: str,
    p2g_dir_str: str,
    resolved_ckpts: dict[str, tuple[str, str]],
    q: Any,
) -> None:
    """Single-thread pinned CPU worker running untimed diagnostics, microbenchmarks, warmups, and interleaved measured rounds."""
    try:
        set_single_thread()
        t_start_all = time.perf_counter()
        p1 = json.loads((Path(p1_dir_str) / "phase1_dataset_summary.json").read_text(encoding="utf-8"))
        p2g = json.loads((Path(p2g_dir_str) / "phase2g_summary.json").read_text(encoding="utf-8"))

        # Load exact preflight-verified E3 checkpoints (float64); reverify hash before loading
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

        # Microbenchmarks on representative states from pilot_v3 test split (slow + trans)
        micro = {}
        for mu in MUS:
            z = np.load(Path(p1_dir_str) / f"vdp_mu{mu}_dataset.npz", allow_pickle=True)
            rep_s = z["test_x"][::3]
            m, xm, xs, cs = e3_models[mu]
            micro[str(mu)] = _run_microbenchmarks(mu, m, xm, xs, cs, rep_s)

        # Converged references for accuracy separation (untimed, same vector field!)
        y0 = np.array([2.0, 0.0], dtype=np.float64)
        refs: dict[tuple[int, str], Any] = {}
        for mu in MUS:
            dur = dur_by_mu[mu]
            vdp = VanDerPol(mu=float(mu))
            refs[(mu, "analytical")] = solve_ivp(vdp.rhs, (0.0, dur), y0, method="Radau", jac=vdp.jacobian, rtol=1e-12, atol=1e-14, dense_output=True)
            m, xm, xs, cs = e3_models[mu]
            r_fn, j_fn = _make_system_fns("E3", mu, m, xm, xs, cs)
            refs[(mu, "E3")] = solve_ivp(r_fn, (0.0, dur), y0, method="Radau", jac=j_fn, rtol=1e-11, atol=1e-13, dense_output=True)

        # Stage 1: Untimed instrumented diagnostic pass + feasibility check
        diag_by_id: dict[str, dict[str, Any]] = {}
        feasible_cfgs: list[dict[str, Any]] = []
        for c in cfgs:
            mu, sys_n = c["mu"], c["system"]
            dur = dur_by_mu[mu]
            t_eval = np.linspace(0.0, dur, N_OUT, dtype=np.float64)
            m, xm, xs, cs = e3_models[mu]
            r_raw, j_raw = _make_system_fns(sys_n, mu, m if sys_n == "E3" else None, xm, xs, cs)

            rhs_cb = [0]
            state_eval = [0]
            nn_in_rhs = [0]
            nn_in_jac = [0]
            t_chk0 = time.perf_counter()
            def wr_rhs(t, y):
                rhs_cb[0] += 1
                ya = np.asarray(y, dtype=np.float64)
                nv = 1 if ya.ndim == 1 else int(ya.shape[-1])
                state_eval[0] += nv
                if sys_n == "E3":
                    nn_in_rhs[0] += 1
                if state_eval[0] > MAX_DIAG_EVALS or (time.perf_counter() - t_chk0) > MAX_SOLVE_SEC:
                    raise RuntimeError("DIAG_CAP_EXCEEDED")
                return r_raw(t, y)

            def wr_jac(t, y):
                if sys_n == "E3":
                    nn_in_jac[0] += 1
                return j_raw(t, y)

            kw: dict[str, Any] = {"method": c["method"], "rtol": c["rtol"], "atol": c["atol"], "t_eval": t_eval, "dense_output": False}
            if c["jac_mode"] in ("analytical", "ad"):
                kw["jac"] = wr_jac

            try:
                sol = solve_ivp(wr_rhs, (0.0, dur), y0, **kw)
                if not sol.success or not np.all(np.isfinite(sol.y)):
                    raise RuntimeError(f"SOLVER_FAILED: {sol.message}")
                # True internal accepted steps via separate no-t_eval run
                kw_m = {"method": c["method"], "rtol": c["rtol"], "atol": c["atol"], "dense_output": False}
                if c["jac_mode"] in ("analytical", "ad"):
                    kw_m["jac"] = j_raw
                sol_m = solve_ivp(r_raw, (0.0, dur), y0, **kw_m)
                acc_steps = int(len(sol_m.t) - 1) if sol_m.success else None
                # Numerical error vs same-vector-field reference (t_eval 300)
                y_ref = refs[(mu, sys_n)].sol(t_eval)
                num_err = float(np.linalg.norm(sol.y - y_ref) / max(float(np.linalg.norm(y_ref)), 1e-30))
                # Physical error vs analytical reference
                y_ana = refs[(mu, "analytical")].sol(t_eval)
                phys_err = float(np.linalg.norm(sol.y - y_ana) / max(float(np.linalg.norm(y_ana)), 1e-30))
                rep_nfe = int(sol.nfev)
                diag_by_id[c["config_id"]] = {
                    "status": "CONVERGED", "reported_nfev": rep_nfe,
                    "rhs_callbacks": rhs_cb[0], "state_vectors_eval": state_eval[0],
                    "hidden_fd_evals": max(0, state_eval[0] - rep_nfe),
                    "nn_fwd_in_rhs": nn_in_rhs[0], "nn_fwd_in_ad_jac": nn_in_jac[0],
                    "nn_fwd_total": nn_in_rhs[0] + nn_in_jac[0],
                    "njev": int(getattr(sol, "njev", 0)), "nlu": int(getattr(sol, "nlu", 0)),
                    "accepted_internal_steps": acc_steps,
                    "num_err_same_field_teval": num_err,
                    "phys_err_vs_ana_teval": phys_err,
                }
                feasible_cfgs.append(c)
            except Exception as e:
                diag_by_id[c["config_id"]] = {"status": "FAILED", "reason": f"{type(e).__name__}: {e}", "state_vectors_eval": state_eval[0]}

        # Stage 2: Warmups (5 per feasible config, untimed)
        for c in feasible_cfgs:
            mu, sys_n = c["mu"], c["system"]
            dur = dur_by_mu[mu]
            t_eval = np.linspace(0.0, dur, N_OUT, dtype=np.float64)
            m, xm, xs, cs = e3_models[mu]
            r_fn, j_fn = _make_system_fns(sys_n, mu, m if sys_n == "E3" else None, xm, xs, cs)
            kw_w: dict[str, Any] = {"method": c["method"], "rtol": c["rtol"], "atol": c["atol"], "t_eval": t_eval, "dense_output": False}
            if c["jac_mode"] in ("analytical", "ad"):
                kw_w["jac"] = j_fn
            for _ in range(WARMUPS):
                solve_ivp(r_fn, (0.0, dur), y0, **kw_w)

        # Stage 3: Randomized interleaved measured rounds (5 rounds)
        rng = np.random.default_rng(20270101)
        raw_timings: dict[str, list[float]] = {c["config_id"]: [] for c in feasible_cfgs}
        exec_order: list[dict[str, Any]] = []
        for rnd in range(1, MEASURED + 1):
            order = list(rng.permutation(len(feasible_cfgs)))
            for pos, idx_c in enumerate(order):
                c = feasible_cfgs[int(idx_c)]
                mu, sys_n = c["mu"], c["system"]
                dur = dur_by_mu[mu]
                t_eval = np.linspace(0.0, dur, N_OUT, dtype=np.float64)
                m, xm, xs, cs = e3_models[mu]
                r_fn, j_fn = _make_system_fns(sys_n, mu, m if sys_n == "E3" else None, xm, xs, cs)
                kw_t: dict[str, Any] = {"method": c["method"], "rtol": c["rtol"], "atol": c["atol"], "t_eval": t_eval, "dense_output": False}
                if c["jac_mode"] in ("analytical", "ad"):
                    kw_t["jac"] = j_fn
                t0 = time.perf_counter_ns()
                sol_t = solve_ivp(r_fn, (0.0, dur), y0, **kw_t)
                elapsed_ms = (time.perf_counter_ns() - t0) * 1e-6
                raw_timings[c["config_id"]].append(float(elapsed_ms))
                exec_order.append({"round": rnd, "pos": pos, "config_id": c["config_id"], "elapsed_ms": float(elapsed_ms), "nfev": int(sol_t.nfev)})

        # Combine records + P1-P5 proxies
        rows = []
        for c in cfgs:
            cid = c["config_id"]
            d = diag_by_id[cid]
            mu = c["mu"]
            mic = micro[str(mu)]
            rhs_lat_us = mic["ana_rhs"]["median_us"] if c["system"] == "analytical" else mic["e3_rhs_complete"]["median_us"]
            jac_lat_us = mic["ana_jac"]["median_us"] if c["system"] == "analytical" else mic["e3_jac_ad"]["median_us"]
            if d["status"] == "CONVERGED":
                ts_ms = np.array(raw_timings[cid], dtype=np.float64)
                med_ms = float(np.median(ts_ms))
                iqr_ms = float(np.percentile(ts_ms, 75) - np.percentile(ts_ms, 25))
                p3_ms = (d["reported_nfev"] * rhs_lat_us) * 1e-3
                p4_ms = (d["state_vectors_eval"] * rhs_lat_us) * 1e-3
                if c["jac_mode"] in ("analytical", "ad"):
                    p5_ms = (d["state_vectors_eval"] * rhs_lat_us + d["njev"] * jac_lat_us) * 1e-3
                else:
                    p5_ms = p4_ms  # FD Jacobian RHS calls are ALREADY inside state_vectors_eval!
                rows.append({
                    **c, **d,
                    "raw_ms": raw_timings[cid],
                    "median_ms": med_ms, "min_ms": float(np.min(ts_ms)), "max_ms": float(np.max(ts_ms)),
                    "iqr_ms": iqr_ms, "iqr_over_med_pct": 100.0 * iqr_ms / max(med_ms, 1e-12),
                    "high_variability": bool(iqr_ms / max(med_ms, 1e-12) > 0.10),
                    "P1_nfev": d["reported_nfev"], "P2_actual_rhs": d["state_vectors_eval"],
                    "P3_nfev_x_rhs_ms": p3_ms, "P4_actual_rhs_x_rhs_ms": p4_ms, "P5_nonoverlap_ms": p5_ms,
                    "residual_ms": med_ms - p5_ms,
                })
            else:
                rows.append({**c, **d, "raw_ms": [], "median_ms": None})

        q.put({
            "status": "SUCCESS", "wall_sec": time.perf_counter() - t_start_all,
            "microbenchmarks": micro, "rows": rows, "exec_order": exec_order,
        })
    except Exception as e:
        q.put({"status": "FAILED", "reason": f"{type(e).__name__}: {e}"})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--p1-dir", type=Path, default=DEFAULT_P1_DIR)
    parser.add_argument("--p2g-dir", type=Path, default=DEFAULT_P2G_DIR)
    parser.add_argument("--ckpt-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    p1_dir = args.p1_dir.resolve()
    p2g_dir = args.p2g_dir.resolve()
    manifest_path = args.manifest.resolve()

    cfgs = build_pilot_24_configs()
    if args.dry_run:
        est = verify_frozen_estimators()
        _, resolved_ckpts = resolve_and_verify_inputs(p1_dir, p2g_dir, args.ckpt_dir, manifest_path, MUS)
        print(json.dumps({
            "dry_run": True, "configurations": len(cfgs),
            "warmups_total": len(cfgs) * WARMUPS, "measured_total": len(cfgs) * MEASURED,
            "total_solves": len(cfgs) * (WARMUPS + MEASURED),
            "manifest_path": str(manifest_path),
            "manifest_sha256": sha256_file(manifest_path),
            "p1_dir": str(p1_dir),
            "p2g_dir": str(p2g_dir),
            "ckpt_dir": str((args.ckpt_dir or (p2g_dir / "checkpoints")).resolve()),
            "checkpoints_verified": {k: v[0] for k, v in resolved_ckpts.items()},
            "frozen_estimators_verified": est["verified"],
        }, indent=2))
        return 0

    if not args.execute or os.environ.get("CONFIRM_EXP5B_PHASE3A") != "1":
        print("BLOCKED: pass --execute with CONFIRM_EXP5B_PHASE3A=1.")
        return 2

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.output_dir or (ROOT / "runs" / "exp5b_phase3a_pilot" / f"{ts}_pilot_24cfg")
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"BLOCKED: non-empty output dir: {out_dir}")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    # Verify all hashes, summaries, datasets, and exact checkpoint paths before execution
    est = verify_frozen_estimators()
    _, resolved_ckpts = resolve_and_verify_inputs(p1_dir, p2g_dir, args.ckpt_dir, manifest_path, MUS)

    print(f"[PREFLIGHT] All hashes verified. Running 24-config pilot in spawned single-thread worker...")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_single_session_worker, args=(cfgs, str(p1_dir), str(p2g_dir), resolved_ckpts, q))
    p.start()
    try:
        res = q.get(timeout=420.0)
        p.join(timeout=15.0)
    except queue_mod.Empty:
        if p.is_alive():
            p.terminate()
            p.join(timeout=5.0)
        print("FAILED: pilot watchdog timeout (420s)")
        return 1

    if res["status"] != "SUCCESS":
        print(f"FAILED: {res.get('reason')}")
        return 1

    p4_eval = _apply_frozen_p4_estimators(res["rows"], DEFAULT_ESTIMATORS)
    summary = {
        "schema_version": "exp5b_phase3a_pilot_v1", "created_utc": ts,
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "torch": torch.__version__,
        },
        "manifest_sha256": sha256_file(manifest_path),
        "frozen_estimators_sha256": est["sha256"],
        "pilot_wall_sec": res["wall_sec"],
        "configurations": len(cfgs),
        "converged": sum(1 for r in res["rows"] if r["status"] == "CONVERGED"),
        "failed": sum(1 for r in res["rows"] if r["status"] != "CONVERGED"),
        "microbenchmarks": res["microbenchmarks"],
        "rows": res["rows"],
        "exec_order": res["exec_order"],
        "frozen_p4_estimator_transfer": p4_eval,
    }
    sp = out_dir / "phase3a_pilot_summary.json"
    write_strict_json(sp, summary)
    cp = out_dir / "phase3a_pilot_summary.csv"
    keys = ["config_id", "mu", "system", "solver_label", "method", "jac_mode", "status", "reported_nfev", "rhs_callbacks", "state_vectors_eval", "hidden_fd_evals", "nn_fwd_total", "njev", "nlu", "accepted_internal_steps", "median_ms", "iqr_over_med_pct", "high_variability", "num_err_same_field_teval", "phys_err_vs_ana_teval", "P5_nonoverlap_ms", "residual_ms"]
    with cp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(safe_json_val(res["rows"]))
    (out_dir / "checksums.sha256").write_text(f"{sha256_file(sp)}  phase3a_pilot_summary.json\n{sha256_file(cp)}  phase3a_pilot_summary.csv\n", encoding="utf-8", newline="\n")
    print(f"[COMPLETE] {summary['converged']}/24 converged in {res['wall_sec']:.1f}s -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
