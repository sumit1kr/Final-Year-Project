"""Experiment 5B Phase 2: Four-Model Neural Van der Pol Pilot Training & Validation.

Trains exactly 4 autonomous MLPVectorField surrogates (W=64, L=2, Softplus, 4,482 params)
for mu in [1, 10, 50, 100] with seed=42 using the frozen Phase 2 protocol.
Evaluates:
  - Derivative fidelity (physical coords, val/test/region/independent diagnostics)
  - Float64 full-cycle rollout fidelity (short, [0,20], [0,30], 2-cycle, held-out val/test)
    with transition-resolved quadrature refining around BOTH analytical and learned transitions
  - Physical-coordinate learned Jacobian stiffness characterization (AD vs FD cross-checked)
    at identical analytical reference states AND along respective trajectories.

Safety guards:
  - --dry-run (zero writes)
  - --execute requires CONFIRM_EXP5B_TRAIN=1
  - Explicit --data-dir, --output-dir, --protocol
  - Timestamped isolated runs/ default directory + non-empty output protection
  - Windows-safe spawn watchdog for training and rollout integration
  - Strict JSON serialization (allow_nan=False)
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
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.systems import VanDerPol
from models.vector_fields import MLPVectorField

DEFAULT_PROTOCOL = ROOT / "experiments" / "logs" / "exp5b" / "phase2" / "frozen_phase2_training_protocol.json"
DEFAULT_DATA_DIR = ROOT / "runs" / "exp5b_phase1_data" / "pilot_v3"
PILOT_MUS = (1, 10, 50, 100)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_state_dict(sd: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        h.update(k.encode("utf-8"))
        h.update(sd[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def safe_json_val(v: Any) -> Any:
    if isinstance(v, (float, np.floating)):
        fv = float(v)
        return fv if math.isfinite(fv) else None
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, np.ndarray):
        return [safe_json_val(x) for x in v.tolist()]
    if isinstance(v, dict):
        return {str(k): safe_json_val(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [safe_json_val(x) for x in v]
    return v


def write_strict_json(path: Path, obj: Any) -> None:
    payload = json.dumps(safe_json_val(obj), indent=2, allow_nan=False) + "\n"
    path.write_text(payload, encoding="utf-8", newline="\n")


def set_single_thread() -> None:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def build_model(seed: int = 42, dtype: torch.dtype = torch.float32) -> MLPVectorField:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MLPVectorField(state_dim=2, hidden_dim=64, num_layers=2, activation="softplus", augment_dim=0)
    return model.to(dtype=dtype)


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    mean = float(np.mean(y_true))
    ss_tot = float(np.sum((y_true - mean) ** 2))
    if ss_tot <= 1e-30:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def derivative_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    diff = y_pred - y_true
    r2_x = r2_score_np(y_true[:, 0], y_pred[:, 0])
    r2_v = r2_score_np(y_true[:, 1], y_pred[:, 1])
    r2_pooled = r2_score_np(y_true.reshape(-1), y_pred.reshape(-1))
    mse = float(np.mean(diff ** 2))
    rmse = float(math.sqrt(mse))
    rel_l2 = float(np.linalg.norm(diff) / max(float(np.linalg.norm(y_true)), 1e-30))
    max_abs = float(np.max(np.abs(diff)))
    return {
        "n": int(len(y_true)),
        "r2_x": r2_x,
        "r2_v": r2_v,
        "r2_pooled_diagnostic": r2_pooled,
        "mse": mse,
        "rmse": rmse,
        "rel_l2": rel_l2,
        "max_abs": max_abs,
    }


def phys_rhs_np(model: MLPVectorField, y: np.ndarray, xm: np.ndarray, xs: np.ndarray, ym: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Physical-coordinate neural vector field f_hat(y) = y_mean + y_std * g((y - x_mean)/x_std)."""
    y_arr = np.asarray(y, dtype=np.float64)
    single = y_arr.ndim == 1
    if single:
        y_arr = y_arr[None, :]
    z_n = (y_arr - xm) / xs
    with torch.no_grad():
        zt = torch.from_numpy(z_n).to(dtype=next(model.parameters()).dtype)
        gn = model(zt).cpu().numpy().astype(np.float64)
    out = ym + ys * gn
    return out[0] if single else out


def phys_jacobian_ad(model: MLPVectorField, y: np.ndarray, xm: np.ndarray, xs: np.ndarray, ym: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Physical-coordinate Jacobian via AD: J_phys = diag(sigma_y) @ J_g @ diag(1/sigma_x)."""
    dtype = next(model.parameters()).dtype
    z_n = ((np.asarray(y, dtype=np.float64) - xm) / xs)
    zt = torch.tensor(z_n, dtype=dtype, requires_grad=True)
    g = model(zt)
    rows = []
    for i in range(2):
        grad_i = torch.autograd.grad(g[i], zt, retain_graph=(i == 0))[0]
        rows.append(grad_i.detach().cpu().numpy().astype(np.float64))
    j_g = np.vstack(rows)
    return (ys[:, None] / xs[None, :]) * j_g


def phys_jacobian_fd(model: MLPVectorField, y: np.ndarray, xm: np.ndarray, xs: np.ndarray, ym: np.ndarray, ys: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Central finite-difference cross-check for physical-coordinate Jacobian."""
    y0 = np.asarray(y, dtype=np.float64)
    J = np.zeros((2, 2), dtype=np.float64)
    for j in range(2):
        dp = np.zeros(2, dtype=np.float64)
        dp[j] = eps * max(1.0, abs(y0[j]))
        fp = phys_rhs_np(model, y0 + dp, xm, xs, ym, ys)
        fm = phys_rhs_np(model, y0 - dp, xm, xs, ym, ys)
        J[:, j] = (fp - fm) / (2.0 * dp[j])
    return J


def jacobian_spectral_stats(jac_list: list[np.ndarray]) -> dict[str, Any]:
    if not jac_list:
        return {"count": 0}
    rhos, max_abs_re, gaps, min_re_all, max_re_all = [], [], [], [], []
    n_unstable, n_complex = 0, 0
    all_re, all_im = [], []
    for J in jac_list:
        if not np.all(np.isfinite(J)):
            continue
        ev = np.linalg.eigvals(J)
        mags = np.abs(ev)
        res = np.real(ev)
        ims = np.imag(ev)
        rhos.append(float(np.max(mags)))
        max_abs_re.append(float(np.max(np.abs(res))))
        min_re_all.append(float(np.min(res)))
        max_re_all.append(float(np.max(res)))
        if float(np.max(res)) > 0.0:
            n_unstable += 1
        if float(np.max(np.abs(ims))) > 1e-10:
            n_complex += 1
        mn = float(np.min(mags))
        if mn > 1e-6:
            gaps.append(float(np.max(mags) / mn))
        all_re.extend([float(x) for x in res])
        all_im.extend([float(x) for x in ims])
    if not rhos:
        return {"count": 0}
    return {
        "count": len(rhos),
        "rho_median": float(np.median(rhos)),
        "rho_p95": float(np.percentile(rhos, 95)),
        "rho_max": float(np.max(rhos)),
        "max_abs_real_median": float(np.median(max_abs_re)),
        "max_abs_real_p95": float(np.percentile(max_abs_re, 95)),
        "max_abs_real_max": float(np.max(max_abs_re)),
        "real_min": float(np.min(min_re_all)),
        "real_max": float(np.max(max_re_all)),
        "spectral_gap_median": float(np.median(gaps)) if gaps else None,
        "spectral_gap_p95": float(np.percentile(gaps, 95)) if gaps else None,
        "spectral_gap_max": float(np.max(gaps)) if gaps else None,
        "spectral_gap_valid_count": len(gaps),
        "unstable_fraction": float(n_unstable / len(rhos)),
        "complex_fraction": float(n_complex / len(rhos)),
        "eig_real_sample": all_re[:400],
        "eig_imag_sample": all_im[:400],
        "rho_profile": rhos,
    }


def _train_worker(mu: int, ds_path_str: str, out_dir_str: str, seed: int, q: Any) -> None:
    try:
        set_single_thread()
        t0 = time.perf_counter()
        z = np.load(ds_path_str, allow_pickle=True)
        tx, ty = z["train_x"], z["train_y"]
        vx, vy = z["val_x"], z["val_y"]
        xm, xs, ym, ys = z["x_mean"], z["x_std"], z["y_mean"], z["y_std"]

        tx_n = torch.tensor((tx - xm) / xs, dtype=torch.float32)
        ty_n = torch.tensor((ty - ym) / ys, dtype=torch.float32)
        vx_n = torch.tensor((vx - xm) / xs, dtype=torch.float32)
        vy_n = torch.tensor((vy - ym) / ys, dtype=torch.float32)

        model = build_model(seed=seed, dtype=torch.float32)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if n_params != 4482:
            raise AssertionError(f"Expected 4482 trainable params, got {n_params}")
        init_hash = sha256_state_dict(model.state_dict())

        gen = torch.Generator(device="cpu").manual_seed(seed)
        loader = DataLoader(TensorDataset(tx_n, ty_n), batch_size=256, shuffle=True, generator=gen)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0, betas=(0.9, 0.999), eps=1e-8)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=0.5, patience=50, threshold=1e-4, threshold_mode="rel", cooldown=0, min_lr=1e-6, eps=1e-8
        )
        crit = nn.MSELoss()

        best_val = float("inf")
        best_epoch = -1
        best_sd = None
        no_improve = 0
        train_hist, val_hist, lr_hist, grad_norms = [], [], [], []
        stop_epoch = 0

        for epoch in range(1, 2001):
            model.train()
            ep_loss_sum = 0.0
            ep_n = 0
            ep_gn_max = 0.0
            for bx, by in loader:
                opt.zero_grad(set_to_none=True)
                pred = model(bx)
                loss = crit(pred, by)
                loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float("inf")).item())
                if math.isfinite(gn):
                    ep_gn_max = max(ep_gn_max, gn)
                opt.step()
                bs = len(bx)
                ep_loss_sum += float(loss.item()) * bs
                ep_n += bs
            tr_loss = ep_loss_sum / max(ep_n, 1)

            model.eval()
            with torch.no_grad():
                v_loss = float(crit(model(vx_n), vy_n).item())
            lr_now = float(opt.param_groups[0]["lr"])
            train_hist.append(tr_loss)
            val_hist.append(v_loss)
            lr_hist.append(lr_now)
            grad_norms.append(ep_gn_max)

            if not (math.isfinite(tr_loss) and math.isfinite(v_loss)):
                q.put({"status": "FAILED", "reason": f"NON_FINITE_LOSS_AT_EPOCH_{epoch}", "mu": mu})
                return

            if v_loss < best_val:
                best_val = v_loss
                best_epoch = epoch
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1

            sched.step(v_loss)
            stop_epoch = epoch
            if no_improve >= 200:
                break

        dur = time.perf_counter() - t0
        m_dir = Path(out_dir_str) / f"mu_{mu}"
        m_dir.mkdir(parents=True, exist_ok=True)
        best_path = m_dir / f"vdp_mu{mu}_w64_best.pt"
        final_path = m_dir / f"vdp_mu{mu}_w64_final.pt"
        torch.save(best_sd, best_path)
        torch.save(model.state_dict(), final_path)

        q.put({
            "status": "SUCCESS",
            "mu": mu,
            "n_params": n_params,
            "init_weights_sha256": init_hash,
            "best_ckpt": str(best_path),
            "best_ckpt_sha256": sha256_file(best_path),
            "final_ckpt": str(final_path),
            "final_ckpt_sha256": sha256_file(final_path),
            "best_epoch": best_epoch,
            "stop_epoch": stop_epoch,
            "best_val_loss": best_val,
            "final_train_loss": train_hist[-1],
            "final_val_loss": val_hist[-1],
            "train_duration_sec": dur,
            "grad_norm_max": float(max(grad_norms)),
            "grad_norm_final": float(grad_norms[-1]),
            "train_history": train_hist,
            "val_history": val_hist,
            "lr_history": lr_hist,
            "grad_norm_history": grad_norms,
        })
    except Exception as e:
        q.put({"status": "FAILED", "mu": mu, "reason": f"{type(e).__name__}: {e}"})


def run_train_with_watchdog(mu: int, ds_path: Path, out_dir: Path, seed: int = 42, timeout_sec: float = 300.0) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_train_worker, args=(mu, str(ds_path), str(out_dir), seed, q))
    p.start()
    try:
        res = q.get(timeout=timeout_sec)
        p.join(timeout=10.0)
        return res
    except queue_mod.Empty:
        if p.is_alive():
            p.terminate()
            p.join(timeout=5.0)
        return {"status": "FAILED", "mu": mu, "reason": f"WATCHDOG_TIMEOUT_{timeout_sec}s"}
    except Exception as e:
        if p.is_alive():
            p.terminate()
            p.join(timeout=5.0)
        return {"status": "FAILED", "mu": mu, "reason": f"WATCHDOG_ERROR: {e}"}


def build_transition_grid(t_end: float, sol_a: Any, sol_l: Any, mu: float, level: int = 1) -> np.ndarray:
    """Build quadrature grid refining around BOTH analytical and learned rapid transitions."""
    n_base = int(800 * level)
    t_coarse = np.linspace(0.0, t_end, max(4000, n_base), dtype=np.float64)
    ya = sol_a(t_coarse)
    yl = sol_l(t_coarse)
    va = np.abs(ya[1])
    vl = np.abs(yl[1])
    # Mark regions where either analytical or learned velocity is in rapid jump
    thr_a = 0.08 * max(float(np.max(va)), 1e-12)
    thr_l = 0.08 * max(float(np.max(vl)), 1e-12)
    active = (va >= thr_a) | (vl >= thr_l)
    pts = [np.linspace(0.0, t_end, n_base + 1, dtype=np.float64)]
    if mu > 1.5 and np.any(active):
        idx = np.where(active)[0]
        dt_c = float(t_coarse[1] - t_coarse[0])
        splits = np.where(np.diff(idx) > 2)[0] + 1
        for chunk in np.split(idx, splits):
            t0 = max(0.0, float(t_coarse[chunk[0]]) - 2.0 * dt_c)
            t1 = min(t_end, float(t_coarse[chunk[-1]]) + 2.0 * dt_c)
            pts.append(np.linspace(t0, t1, int(300 * level) + 1, dtype=np.float64))
    grid = np.unique(np.concatenate(pts))
    return grid


def trapz_rel_l2(t: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    num = float(np.trapezoid(np.sum((a - b) ** 2, axis=0), t))
    den = float(np.trapezoid(np.sum(b ** 2, axis=0), t))
    return float(math.sqrt(max(num, 0.0) / max(den, 1e-30)))


def upward_zero_crossings(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    crossings = []
    for i in range(len(x) - 1):
        if x[i] <= 0.0 and x[i + 1] > 0.0 and (x[i + 1] - x[i]) > 1e-15:
            frac = -x[i] / (x[i + 1] - x[i])
            crossings.append(float(t[i] + frac * (t[i + 1] - t[i])))
    return np.asarray(crossings, dtype=np.float64)


def estimate_period_and_features(t: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    zc = upward_zero_crossings(t, y[0])
    period = float(np.median(np.diff(zc))) if len(zc) >= 2 else None
    v_pos = float(np.max(y[1]))
    v_neg = float(np.min(y[1]))
    # Transition duration proxy: total time fraction with |v| >= 0.1 * max|v|
    v_abs = np.abs(y[1])
    thr = 0.1 * max(float(np.max(v_abs)), 1e-12)
    mask = (v_abs >= thr).astype(np.float64)
    trans_dur = float(np.trapezoid(mask, t))
    return {
        "n_upward_zc": int(len(zc)),
        "first_zc": float(zc[0]) if len(zc) >= 1 else None,
        "period_est": period,
        "v_pos_peak": v_pos,
        "v_neg_peak": v_neg,
        "x_max_abs": float(np.max(np.abs(y[0]))),
        "trans_duration_proxy": trans_dur,
    }


def _rollout_eval_worker(
    mu: int,
    ckpt_path_str: str,
    ds_path_str: str,
    dur_2cyc: float,
    q: Any,
) -> None:
    try:
        set_single_thread()
        vdp = VanDerPol(mu=float(mu))
        z = np.load(ds_path_str, allow_pickle=True)
        xm, xs, ym, ys = z["x_mean"], z["x_std"], z["y_mean"], z["y_std"]
        model = build_model(seed=42, dtype=torch.float64)
        model.load_state_dict(torch.load(ckpt_path_str, map_location="cpu", weights_only=True))
        model.to(dtype=torch.float64).eval()

        def learned_rhs(t: float, y: np.ndarray) -> np.ndarray:
            return phys_rhs_np(model, y, xm, xs, ym, ys)

        def integrate_learned(y0: np.ndarray, t_end: float, rtol: float = 1e-9, atol: float = 1e-11, max_nfev: int = 200000):
            n_eval = [0]
            def wrapped(t: float, y: np.ndarray) -> np.ndarray:
                n_eval[0] += 1
                if n_eval[0] > max_nfev:
                    raise RuntimeError("MAX_NFEV_EXCEEDED")
                return learned_rhs(t, y)
            sol = solve_ivp(wrapped, (0.0, t_end), y0, method="Radau", rtol=rtol, atol=atol, dense_output=True)
            if not sol.success:
                return None, n_eval[0], f"SOLVER_FAILED: {sol.message}"
            if not np.all(np.isfinite(sol.y)):
                return None, n_eval[0], "NON_FINITE_SOLUTION"
            return sol, n_eval[0], "CONVERGED"

        def integrate_analytical(y0: np.ndarray, t_end: float):
            return solve_ivp(vdp.rhs, (0.0, t_end), y0, method="Radau", jac=vdp.jacobian, rtol=1e-12, atol=1e-14, dense_output=True)

        y0_cyc = np.array([2.0, 0.0], dtype=np.float64)
        period_ref = dur_2cyc / 2.0
        horizons = {
            "short": (y0_cyc, min(2.0, 0.25 * period_ref)),
            "hist_20": (y0_cyc, 20.0),
            "fixed_30": (y0_cyc, 30.0),
            "two_cycle": (y0_cyc, dur_2cyc),
            "held_out_val": (np.array([2.15, -0.10], dtype=np.float64), dur_2cyc),
            "held_out_test": (np.array([-2.12, 0.12], dtype=np.float64), dur_2cyc),
        }

        rollouts: dict[str, Any] = {}
        saved_trajs: dict[str, Any] = {}
        for name, (y0, t_end) in horizons.items():
            sa = integrate_analytical(y0, t_end)
            sl, nfev, status = integrate_learned(y0, t_end)
            if sl is None:
                rollouts[name] = {"status": status, "nfev": nfev, "t_end": t_end}
                continue
            # Quadrature refinement around BOTH analytical and learned transitions
            quad_vals = {}
            for lvl in (1, 2, 4, 8):
                tg = build_transition_grid(t_end, sa.sol, sl.sol, float(mu), level=lvl)
                ya = sa.sol(tg)
                yl = sl.sol(tg)
                quad_vals[f"{lvl}x"] = trapz_rel_l2(tg, yl, ya)
                if lvl == 4:
                    t_final_g, ya_g, yl_g = tg, ya, yl
            rel_12 = abs(quad_vals["2x"] - quad_vals["1x"]) / max(quad_vals["2x"], 1e-30)
            rel_24 = abs(quad_vals["4x"] - quad_vals["2x"]) / max(quad_vals["4x"], 1e-30)
            rel_48 = abs(quad_vals["8x"] - quad_vals["4x"]) / max(quad_vals["8x"], 1e-30)
            quad_converged = (rel_12 < 0.01 and rel_24 < 0.01) or (rel_24 < 0.01 and rel_48 < 0.01)

            # Component-wise errors
            x_err = float(math.sqrt(np.trapezoid((yl_g[0] - ya_g[0]) ** 2, t_final_g) / max(float(np.trapezoid(ya_g[0] ** 2, t_final_g)), 1e-30)))
            v_err = float(math.sqrt(np.trapezoid((yl_g[1] - ya_g[1]) ** 2, t_final_g) / max(float(np.trapezoid(ya_g[1] ** 2, t_final_g)), 1e-30)))

            fa = estimate_period_and_features(t_final_g, ya_g)
            fl = estimate_period_and_features(t_final_g, yl_g)
            period_err_pct = None
            if fa["period_est"] and fl["period_est"]:
                period_err_pct = float(100.0 * abs(fl["period_est"] - fa["period_est"]) / fa["period_est"])
            zc_err = None
            if fa["first_zc"] is not None and fl["first_zc"] is not None:
                zc_err = float(fl["first_zc"] - fa["first_zc"])
            vpos_err_pct = float(100.0 * abs(fl["v_pos_peak"] - fa["v_pos_peak"]) / max(abs(fa["v_pos_peak"]), 1e-12))
            vneg_err_pct = float(100.0 * abs(fl["v_neg_peak"] - fa["v_neg_peak"]) / max(abs(fa["v_neg_peak"]), 1e-12))
            peak_v_err_pct = max(vpos_err_pct, vneg_err_pct)
            tdur_err_pct = float(100.0 * abs(fl["trans_duration_proxy"] - fa["trans_duration_proxy"]) / max(fa["trans_duration_proxy"], 1e-12))

            # Phase-aligned diagnostic (circular shift on uniform 4000-pt grid for two_cycle only)
            phase_aligned_diag = None
            if name == "two_cycle" and fa["first_zc"] is not None and fl["first_zc"] is not None:
                dt_shift = fl["first_zc"] - fa["first_zc"]
                tu = np.linspace(0.0, t_end - abs(dt_shift), 2000, dtype=np.float64)
                if dt_shift >= 0:
                    phase_aligned_diag = trapz_rel_l2(tu, sl.sol(tu + dt_shift), sa.sol(tu))
                else:
                    phase_aligned_diag = trapz_rel_l2(tu, sl.sol(tu), sa.sol(tu - dt_shift))

            # Learned self-convergence check on two_cycle
            self_conv_err = None
            if name == "two_cycle":
                sl_hi, _, st_hi = integrate_learned(y0, t_end, rtol=1e-11, atol=1e-13)
                if sl_hi is not None:
                    self_conv_err = trapz_rel_l2(t_final_g, sl.sol(t_final_g), sl_hi.sol(t_final_g))

            rollouts[name] = {
                "status": status,
                "nfev": nfev,
                "t_end": t_end,
                "quad_rel_l2": quad_vals,
                "quad_rel_change": {"1x_2x": rel_12, "2x_4x": rel_24, "4x_8x": rel_48},
                "quad_converged": quad_converged,
                "primary_rel_l2": quad_vals["8x"],
                "x_rel_l2": x_err,
                "v_rel_l2": v_err,
                "period_ref": fa["period_est"],
                "period_learned": fl["period_est"],
                "period_err_pct": period_err_pct,
                "first_zc_err": zc_err,
                "n_upward_zc_ref": fa["n_upward_zc"],
                "n_upward_zc_learned": fl["n_upward_zc"],
                "v_pos_peak_err_pct": vpos_err_pct,
                "v_neg_peak_err_pct": vneg_err_pct,
                "peak_vel_err_pct": peak_v_err_pct,
                "trans_duration_err_pct": tdur_err_pct,
                "phase_aligned_diag_rel_l2": phase_aligned_diag,
                "learned_self_conv_rel_l2": self_conv_err,
            }
            if name in ("two_cycle", "held_out_val", "held_out_test"):
                # Save compact 800-pt trajectory + zoom around max velocity for plotting
                tp = np.linspace(0.0, t_end, 800, dtype=np.float64)
                saved_trajs[name] = {"t": tp, "ya": sa.sol(tp), "yl": sl.sol(tp)}
                if name == "two_cycle":
                    t_hi = np.linspace(0.0, t_end, 4000, dtype=np.float64)
                    ya_hi = sa.sol(t_hi)
                    yl_hi = sl.sol(t_hi)
                    saved_trajs["two_cycle_dense"] = {"t": t_hi, "ya": ya_hi, "yl": yl_hi}

        q.put({"status": "SUCCESS", "mu": mu, "rollouts": rollouts, "saved_trajs": saved_trajs})
    except Exception as e:
        q.put({"status": "FAILED", "mu": mu, "reason": f"{type(e).__name__}: {e}"})


def run_rollout_with_watchdog(mu: int, ckpt_path: Path, ds_path: Path, dur_2cyc: float, timeout_sec: float = 120.0) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_rollout_eval_worker, args=(mu, str(ckpt_path), str(ds_path), dur_2cyc, q))
    p.start()
    try:
        res = q.get(timeout=timeout_sec)
        p.join(timeout=10.0)
        return res
    except queue_mod.Empty:
        if p.is_alive():
            p.terminate()
            p.join(timeout=5.0)
        return {"status": "FAILED", "mu": mu, "reason": f"ROLLOUT_WATCHDOG_TIMEOUT_{timeout_sec}s"}
    except Exception as e:
        if p.is_alive():
            p.terminate()
            p.join(timeout=5.0)
        return {"status": "FAILED", "mu": mu, "reason": f"ROLLOUT_WATCHDOG_ERROR: {e}"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Experiment 5B Phase 2 Pilot Training & Validation")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.dry_run:
        m = build_model(seed=42)
        print(json.dumps({
            "dry_run": True,
            "pilot_mus": list(PILOT_MUS),
            "num_models": 4,
            "seed": 42,
            "trainable_params": sum(p.numel() for p in m.parameters() if p.requires_grad),
            "protocol": str(args.protocol),
            "data_dir": str(args.data_dir),
        }, indent=2))
        return 0

    if not args.execute or os.environ.get("CONFIRM_EXP5B_TRAIN") != "1":
        print("BLOCKED: pass --execute with CONFIRM_EXP5B_TRAIN=1 to authorize Phase 2 pilot training.")
        return 2

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.output_dir or (ROOT / "runs" / "exp5b_phase2_train" / f"{ts}_pilot_4model")
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"BLOCKED: output directory is non-empty: {out_dir}")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    # Verify protocol hash
    proto_sha = sha256_file(args.protocol)
    sidecar = Path(str(args.protocol) + ".sha256")
    if sidecar.exists():
        expected = sidecar.read_text(encoding="utf-8").split()[0].strip().lower()
        if proto_sha != expected:
            print(f"BLOCKED: protocol SHA mismatch: {proto_sha} != {expected}")
            return 2

    p1_meta = json.loads((args.data_dir / "phase1_dataset_summary.json").read_text(encoding="utf-8"))
    set_single_thread()

    summary: dict[str, Any] = {
        "schema_version": "exp5b_phase2_results_v1",
        "created_utc": ts,
        "protocol_file": str(args.protocol),
        "protocol_sha256": proto_sha,
        "data_dir": str(args.data_dir),
        "output_dir": str(out_dir),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "torch": torch.__version__,
            "cpu_threads": torch.get_num_threads(),
        },
        "models": {},
    }

    csv_rows = []
    for mu in PILOT_MUS:
        ds_info = p1_meta["by_mu"][str(mu)]
        ds_path = args.data_dir / ds_info["dataset_file"]
        ds_sha = sha256_file(ds_path)
        if ds_sha != ds_info["dataset_sha256"]:
            raise AssertionError(f"Dataset SHA mismatch for mu={mu}")
        dur_2cyc = float(ds_info["two_cycle_duration"])

        print(f"\n[TRAIN mu={mu}] starting (seed=42, W=64, L=2, Softplus, float32 CPU)...")
        tr = run_train_with_watchdog(mu, ds_path, out_dir, seed=42, timeout_sec=300.0)
        if tr["status"] != "SUCCESS":
            print(f"  [FAILED] {tr['reason']}")
            summary["models"][str(mu)] = {"mu": mu, "dataset_sha256": ds_sha, "training": tr, "status": "TRAIN_FAILED"}
            continue
        print(
            f"  [DONE] best_ep={tr['best_epoch']}/{tr['stop_epoch']} "
            f"best_val={tr['best_val_loss']:.3e} dur={tr['train_duration_sec']:.1f}s"
        )

        # Save full training history separately
        hist_path = out_dir / f"mu_{mu}" / "history.json"
        write_strict_json(hist_path, {
            "train_loss": tr.pop("train_history"),
            "val_loss": tr.pop("val_history"),
            "lr": tr.pop("lr_history"),
            "grad_norm_max": tr.pop("grad_norm_history"),
        })

        # Part 5: Derivative validation in float64 physical coordinates (best val checkpoint frozen!)
        z = np.load(ds_path, allow_pickle=True)
        xm, xs, ym, ys = z["x_mean"], z["x_std"], z["y_mean"], z["y_std"]
        model = build_model(seed=42, dtype=torch.float64)
        model.load_state_dict(torch.load(tr["best_ckpt"], map_location="cpu", weights_only=True))
        model.to(dtype=torch.float64).eval()
        vdp = VanDerPol(mu=float(mu))

        deriv: dict[str, Any] = {}
        for split, xa, ya, ca in (
            ("val", z["val_x"], z["val_y"], z["val_cats"]),
            ("test", z["test_x"], z["test_y"], z["test_cats"]),
        ):
            yp = phys_rhs_np(model, xa, xm, xs, ym, ys)
            deriv[split] = {
                "overall": derivative_metrics(ya, yp),
                "by_region": {
                    reg: derivative_metrics(ya[ca == reg], yp[ca == reg])
                    for reg in ("slow", "trans_pos", "trans_neg")
                    if np.any(ca == reg)
                },
                "pred_y_sample": yp,
                "true_y_sample": ya,
            }

        # Predeclared independent bounded diagnostic sets (transient & off-trajectory)
        rng_d = np.random.default_rng(202605 + mu)
        off_x = z["test_x"][:200] + rng_d.normal(0.0, 0.35 * xs, size=(200, 2))
        off_y = np.array([vdp.rhs(0.0, xi) for xi in off_x], dtype=np.float64)
        off_yp = phys_rhs_np(model, off_x, xm, xs, ym, ys)
        s_tr1 = solve_ivp(vdp.rhs, (0.0, min(5.0, 0.5 * dur_2cyc)), [2.8, 0.5], method="Radau", jac=vdp.jacobian, rtol=1e-11, atol=1e-13)
        s_tr2 = solve_ivp(vdp.rhs, (0.0, min(5.0, 0.5 * dur_2cyc)), [-2.6, -0.4], method="Radau", jac=vdp.jacobian, rtol=1e-11, atol=1e-13)
        tr_x = np.vstack([s_tr1.y.T, s_tr2.y.T])
        tr_y = np.array([vdp.rhs(0.0, xi) for xi in tr_x], dtype=np.float64)
        tr_yp = phys_rhs_np(model, tr_x, xm, xs, ym, ys)
        deriv["independent_diag"] = {
            "off_trajectory": derivative_metrics(off_y, off_yp),
            "transient_approach": derivative_metrics(tr_y, tr_yp),
        }

        # Part 6: Full-cycle float64 rollout validation
        print(f"  [ROLLOUT mu={mu}] integrating 6 horizons...")
        ro = run_rollout_with_watchdog(mu, Path(tr["best_ckpt"]), ds_path, dur_2cyc, timeout_sec=120.0)
        saved_trajs = ro.pop("saved_trajs", {}) if ro["status"] == "SUCCESS" else {}
        if saved_trajs:
            np.savez_compressed(
                out_dir / f"mu_{mu}" / "rollout_trajs.npz",
                **{f"{k}_{sub}": v[sub] for k, v in saved_trajs.items() for sub in v},
            )

        # Part 7: Learned stiffness preservation (AD vs FD verified!)
        print(f"  [STIFFNESS mu={mu}] computing AD vs FD Jacobians...")
        # A. Common analytical reference states (test split: 300 stratified slow+trans)
        xa_common = z["test_x"]
        ca_common = z["test_cats"]
        ja_common = [vdp.jacobian(0.0, xi) for xi in xa_common]
        jl_common = [phys_jacobian_ad(model, xi, xm, xs, ym, ys) for xi in xa_common]
        # FD cross-check on 10 representative states
        fd_errs = []
        for idx in np.linspace(0, len(xa_common) - 1, 10, dtype=int):
            jf = phys_jacobian_fd(model, xa_common[idx], xm, xs, ym, ys)
            fd_errs.append(float(np.linalg.norm(jl_common[idx] - jf) / max(float(np.linalg.norm(jl_common[idx])), 1e-12)))

        jac_frob_rels = [
            float(np.linalg.norm(jl - ja) / max(float(np.linalg.norm(ja)), 1e-12))
            for ja, jl in zip(ja_common, jl_common)
        ]
        stiff_common_ana = jacobian_spectral_stats(ja_common)
        stiff_common_lrn = jacobian_spectral_stats(jl_common)
        stiff_by_region = {}
        for reg in ("slow", "trans_pos", "trans_neg"):
            idxs = np.where(ca_common == reg)[0]
            sa_r = jacobian_spectral_stats([ja_common[i] for i in idxs])
            sl_r = jacobian_spectral_stats([jl_common[i] for i in idxs])
            stiff_by_region[reg] = {
                "analytical_rho_max": sa_r.get("rho_max"),
                "learned_rho_max": sl_r.get("rho_max"),
                "rho_max_ratio": (sl_r["rho_max"] / max(sa_r["rho_max"], 1e-12)) if (sa_r.get("rho_max") and sl_r.get("rho_max")) else None,
                "analytical_rho_median": sa_r.get("rho_median"),
                "learned_rho_median": sl_r.get("rho_median"),
            }

        # B. Along learned trajectory (if two_cycle converged)
        stiff_along_lrn = None
        if "two_cycle" in saved_trajs:
            yl_traj = saved_trajs["two_cycle"]["yl"].T  # (800, 2)
            idxs_t = np.linspace(0, len(yl_traj) - 1, 200, dtype=int)
            jl_along = [phys_jacobian_ad(model, yl_traj[i], xm, xs, ym, ys) for i in idxs_t]
            stiff_along_lrn = jacobian_spectral_stats(jl_along)

        # Save pred vs true derivatives compactly for plots
        np.savez_compressed(
            out_dir / f"mu_{mu}" / "test_deriv_preds.npz",
            true_y=deriv["test"].pop("true_y_sample"),
            pred_y=deriv["test"].pop("pred_y_sample"),
            cats=z["test_cats"],
        )
        deriv["val"].pop("true_y_sample", None)
        deriv["val"].pop("pred_y_sample", None)

        # Part 8: Separate acceptance classification
        to = deriv["test"]["overall"]
        deriv_pass = (to["r2_x"] >= 0.99) and (to["r2_v"] >= 0.99)
        tc_ro = ro.get("rollouts", {}).get("two_cycle", {}) if ro["status"] == "SUCCESS" else {}
        traj_pass = (
            ro["status"] == "SUCCESS"
            and tc_ro.get("status") == "CONVERGED"
            and (tc_ro.get("primary_rel_l2") is not None and tc_ro["primary_rel_l2"] <= 0.05)
            and (tc_ro.get("period_err_pct") is not None and tc_ro["period_err_pct"] <= 2.0)
            and (tc_ro.get("peak_vel_err_pct") is not None and tc_ro["peak_vel_err_pct"] <= 5.0)
        )
        admission = {
            "DERIVATIVE_FIDELITY": "PASS" if deriv_pass else "FAIL",
            "TRAJECTORY_FIDELITY": "PASS" if traj_pass else "FAIL",
            "STIFFNESS_PRESERVATION": "DIAGNOSTIC_ONLY",
            "GENERALIZATION": "ASSESSED_DIAGNOSTIC",
            "FUTURE_BENCHMARK_ELIGIBILITY": "ELIGIBLE" if (deriv_pass and traj_pass) else "NOT_ELIGIBLE",
        }
        rho_ratio = stiff_common_lrn["rho_max"] / max(stiff_common_ana["rho_max"], 1e-12)
        print(
            f"  [SUMMARY mu={mu}] test_R2=[{to['r2_x']:.4f},{to['r2_v']:.4f}] "
            f"2cyc_L2={tc_ro.get('primary_rel_l2')} rho_lrn/ana={stiff_common_lrn['rho_max']:.1f}/{stiff_common_ana['rho_max']:.1f} ({rho_ratio:.3f}x) "
            f"ADMIT={admission['FUTURE_BENCHMARK_ELIGIBILITY']}"
        )

        summary["models"][str(mu)] = {
            "mu": mu,
            "dataset_sha256": ds_sha,
            "x_norm": {"mean": xm.tolist(), "std": xs.tolist()},
            "y_norm": {"mean": ym.tolist(), "std": ys.tolist()},
            "training": tr,
            "derivative_validation": deriv,
            "rollout_validation": ro,
            "stiffness": {
                "ad_vs_fd_rel_err_max": float(max(fd_errs)),
                "jacobian_frob_rel_err_median": float(np.median(jac_frob_rels)),
                "jacobian_frob_rel_err_p95": float(np.percentile(jac_frob_rels, 95)),
                "common_states_analytical": stiff_common_ana,
                "common_states_learned": stiff_common_lrn,
                "rho_max_ratio_learned_to_analytical": rho_ratio,
                "rho_median_ratio_learned_to_analytical": stiff_common_lrn["rho_median"] / max(stiff_common_ana["rho_median"], 1e-12),
                "by_region": stiff_by_region,
                "along_learned_trajectory": stiff_along_lrn,
            },
            "admission": admission,
        }
        csv_rows.append({
            "mu": mu,
            "best_epoch": tr["best_epoch"],
            "stop_epoch": tr["stop_epoch"],
            "best_val_loss": tr["best_val_loss"],
            "test_r2_x": to["r2_x"],
            "test_r2_v": to["r2_v"],
            "test_r2_pooled_diag": to["r2_pooled_diagnostic"],
            "val_r2_x": deriv["val"]["overall"]["r2_x"],
            "val_r2_v": deriv["val"]["overall"]["r2_v"],
            "two_cycle_status": tc_ro.get("status"),
            "two_cycle_rel_l2": tc_ro.get("primary_rel_l2"),
            "period_err_pct": tc_ro.get("period_err_pct"),
            "peak_vel_err_pct": tc_ro.get("peak_vel_err_pct"),
            "rho_max_analytical": stiff_common_ana["rho_max"],
            "rho_max_learned": stiff_common_lrn["rho_max"],
            "rho_max_ratio": rho_ratio,
            "ad_vs_fd_max_rel_err": float(max(fd_errs)),
            "DERIVATIVE_FIDELITY": admission["DERIVATIVE_FIDELITY"],
            "TRAJECTORY_FIDELITY": admission["TRAJECTORY_FIDELITY"],
            "FUTURE_BENCHMARK_ELIGIBILITY": admission["FUTURE_BENCHMARK_ELIGIBILITY"],
        })

    # Write strict JSON + CSV + SHA-256 manifest
    sum_path = out_dir / "phase2_summary.json"
    write_strict_json(sum_path, summary)
    csv_path = out_dir / "phase2_summary.csv"
    if csv_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)
    (out_dir / "checksums.sha256").write_text(
        f"{sha256_file(sum_path)}  phase2_summary.json\n{sha256_file(csv_path)}  phase2_summary.csv\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"\n[COMPLETE] Phase 2 results saved to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
