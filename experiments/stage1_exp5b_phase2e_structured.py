"""Experiment 5B Phase 2E: Controlled Structure-Preserving Neural ODE Pilot (E1 & E2).

Trains EXACTLY 6 new models (E1, E2) x mu in [10, 50, 100]:
  E1 (second-order):       dx/dt = v,  dv/dt = a_mean + a_std * net(z_n)
  E2 (structured damping): dx/dt = v,  dv/dt = -x + v * (c_scale * net(z_n))
where c_scale = std(train_a) / std(train_v) is 100% training-data derived (NO mu!).
Both have 2->64->64->1 Softplus = 4,417 trainable params and IDENTICAL initial weights hash.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import queue as queue_mod
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.systems import VanDerPol
from experiments.stage1_exp5b_phase2_train import (
    build_transition_grid,
    jacobian_spectral_stats,
    r2_score_np,
    safe_json_val,
    set_single_thread,
    sha256_file,
    sha256_state_dict,
    trapz_rel_l2,
    upward_zero_crossings,
    write_strict_json,
)
from experiments.stage1_exp5b_phase2d_structural import classify_stability

DEFAULT_PROTOCOL = ROOT / "experiments" / "logs" / "exp5b" / "phase2e" / "frozen_phase2e_protocol.json"
DEFAULT_P1_DIR = ROOT / "runs" / "exp5b_phase1_data" / "pilot_v3"
PILOT_MUS = (10, 50, 100)


class ScalarMLP(nn.Module):
    """Autonomous 2 -> 64 -> 64 -> 1 Softplus MLP (exactly 4,417 trainable parameters)."""
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64),
            nn.Softplus(),
            nn.Linear(64, 64),
            nn.Softplus(),
            nn.Linear(64, 1),
        )

    def forward(self, z_n: torch.Tensor) -> torch.Tensor:
        return self.net(z_n).squeeze(-1)


def build_scalar_model(seed: int = 42, dtype: torch.dtype = torch.float32) -> ScalarMLP:
    torch.manual_seed(seed)
    np.random.seed(seed)
    return ScalarMLP().to(dtype=dtype)


def accel_phys_torch(
    arm: str, model: ScalarMLP, z_phys: torch.Tensor,
    xm: torch.Tensor, xs: torch.Tensor, am: float, a_std: float, c_scale: float,
) -> torch.Tensor:
    z_n = (z_phys - xm) / xs
    out = model(z_n)
    if arm == "E1":
        return am + a_std * out
    if arm == "E2":
        x, v = z_phys[..., 0], z_phys[..., 1]
        return -x + v * (c_scale * out)
    raise ValueError(f"Unknown arm: {arm}")


def g_theta_np(model: ScalarMLP, y: np.ndarray, xm: np.ndarray, xs: np.ndarray, c_scale: float) -> np.ndarray:
    y_arr = np.asarray(y, dtype=np.float64)
    single = y_arr.ndim == 1
    if single:
        y_arr = y_arr[None, :]
    z_n = (y_arr - xm) / xs
    with torch.no_grad():
        dt = next(model.parameters()).dtype
        g = (c_scale * model(torch.from_numpy(z_n).to(dtype=dt))).cpu().numpy().astype(np.float64)
    return g[0] if single else g


def structured_rhs_np(
    arm: str, model: ScalarMLP, y: np.ndarray,
    xm: np.ndarray, xs: np.ndarray, am: float, a_std: float, c_scale: float,
) -> np.ndarray:
    y_arr = np.asarray(y, dtype=np.float64)
    single = y_arr.ndim == 1
    if single:
        y_arr = y_arr[None, :]
    z_n = (y_arr - xm) / xs
    with torch.no_grad():
        dt = next(model.parameters()).dtype
        net_out = model(torch.from_numpy(z_n).to(dtype=dt)).cpu().numpy().astype(np.float64)
    v = y_arr[:, 1]
    if arm == "E1":
        a = am + a_std * net_out
    else:
        a = -y_arr[:, 0] + v * (c_scale * net_out)
    out = np.column_stack([v, a])
    return out[0] if single else out


def structured_jacobian_ad(
    arm: str, model: ScalarMLP, y: np.ndarray,
    xm: np.ndarray, xs: np.ndarray, am: float, a_std: float, c_scale: float,
) -> np.ndarray:
    """Exact physical-coordinate Jacobian via AD:
    E1: [[0, 1], [dh/dx, dh/dv]]
    E2: [[0, 1], [-1 + v*dg/dx, g + v*dg/dv]]
    """
    dt = next(model.parameters()).dtype
    zt = torch.tensor(np.asarray(y, dtype=np.float64), dtype=dt, requires_grad=True)
    xm_t = torch.tensor(xm, dtype=dt)
    xs_t = torch.tensor(xs, dtype=dt)
    a = accel_phys_torch(arm, model, zt, xm_t, xs_t, am, a_std, c_scale)
    grad = torch.autograd.grad(a, zt)[0].detach().cpu().numpy().astype(np.float64)
    return np.array([[0.0, 1.0], [grad[0], grad[1]]], dtype=np.float64)


def structured_jacobian_fd(
    arm: str, model: ScalarMLP, y: np.ndarray,
    xm: np.ndarray, xs: np.ndarray, am: float, a_std: float, c_scale: float, eps: float = 1e-6,
) -> np.ndarray:
    y0 = np.asarray(y, dtype=np.float64)
    J = np.zeros((2, 2), dtype=np.float64)
    for j in range(2):
        dp = np.zeros(2, dtype=np.float64)
        dp[j] = eps * max(1.0, abs(y0[j]))
        fp = structured_rhs_np(arm, model, y0 + dp, xm, xs, am, a_std, c_scale)
        fm = structured_rhs_np(arm, model, y0 - dp, xm, xs, am, a_std, c_scale)
        J[:, j] = (fp - fm) / (2.0 * dp[j])
    return J


def _exact_peak_v(sol: Any, t_end: float) -> float:
    t40 = np.linspace(0.0, t_end, 40_000, dtype=np.float64)
    v40 = np.abs(sol(t40)[1])
    idx = int(np.argmax(v40))
    lo, hi = float(t40[max(0, idx - 20)]), float(t40[min(len(t40) - 1, idx + 20)])
    if hi > lo + 1e-12:
        res = minimize_scalar(lambda t: -abs(float(sol(t)[1])), bounds=(lo, hi), method="bounded")
        return float(-res.fun)
    return float(v40[idx])


def _train_worker(arm: str, mu: int, ds_str: str, out_dir_str: str, seed: int, q: Any) -> None:
    try:
        set_single_thread()
        t0 = time.perf_counter()
        z = np.load(ds_str, allow_pickle=True)
        tx, ty = z["train_x"], z["train_y"]
        vx, vy = z["val_x"], z["val_y"]
        xm, xs = z["x_mean"], z["x_std"]
        am = float(np.mean(ty[:, 1]))
        a_std = float(np.std(ty[:, 1]))
        c_scale = float(a_std / max(float(xs[1]), 1e-6))

        tx_t = torch.tensor(tx, dtype=torch.float32)
        ta_t = torch.tensor(ty[:, 1], dtype=torch.float32)
        vx_t = torch.tensor(vx, dtype=torch.float32)
        va_t = torch.tensor(vy[:, 1], dtype=torch.float32)
        xm_t = torch.tensor(xm, dtype=torch.float32)
        xs_t = torch.tensor(xs, dtype=torch.float32)

        model = build_scalar_model(seed=seed, dtype=torch.float32)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if n_params != 4417:
            raise AssertionError(f"Expected 4417 params, got {n_params}")
        init_sha = sha256_state_dict(model.state_dict())

        gen = torch.Generator(device="cpu").manual_seed(seed)
        loader = DataLoader(TensorDataset(tx_t, ta_t), batch_size=256, shuffle=True, generator=gen)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0, betas=(0.9, 0.999), eps=1e-8)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=0.5, patience=50, threshold=1e-4, threshold_mode="rel", cooldown=0, min_lr=1e-6, eps=1e-8
        )
        crit = nn.MSELoss()

        best_val = float("inf")
        best_epoch = -1
        best_sd = None
        no_improve = 0
        tr_hist, val_hist, lr_hist, gn_hist = [], [], [], []
        stop_epoch = 0

        for epoch in range(1, 2001):
            model.train()
            ep_sum, ep_n, ep_gn = 0.0, 0, 0.0
            for bx, ba in loader:
                opt.zero_grad(set_to_none=True)
                ap = accel_phys_torch(arm, model, bx, xm_t, xs_t, am, a_std, c_scale)
                loss = crit((ap - am) / a_std, (ba - am) / a_std)
                loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf")).item())
                if math.isfinite(gn):
                    ep_gn = max(ep_gn, gn)
                opt.step()
                ep_sum += float(loss.item()) * len(bx)
                ep_n += len(bx)
            tr_hist.append(ep_sum / max(ep_n, 1))
            gn_hist.append(ep_gn)

            model.eval()
            with torch.no_grad():
                va_p = accel_phys_torch(arm, model, vx_t, xm_t, xs_t, am, a_std, c_scale)
                v_loss = float(crit((va_p - am) / a_std, (va_t - am) / a_std).item())
            val_hist.append(v_loss)
            lr_hist.append(float(opt.param_groups[0]["lr"]))

            if not (math.isfinite(tr_hist[-1]) and math.isfinite(v_loss)):
                q.put({"status": "FAILED", "arm": arm, "mu": mu, "reason": f"NON_FINITE_LOSS_EP_{epoch}"})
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
        m_dir = Path(out_dir_str) / f"{arm}_mu_{mu}"
        m_dir.mkdir(parents=True, exist_ok=True)
        bp = m_dir / f"vdp_mu{mu}_{arm}_best.pt"
        fp = m_dir / f"vdp_mu{mu}_{arm}_final.pt"
        torch.save(best_sd, bp)
        torch.save(model.state_dict(), fp)
        write_strict_json(m_dir / "history.json", {
            "train_loss": tr_hist, "val_loss": val_hist, "lr": lr_hist, "grad_norm_max": gn_hist
        })
        q.put({
            "status": "SUCCESS", "arm": arm, "mu": mu, "n_params": n_params,
            "init_weights_sha256": init_sha, "a_mean": am, "a_std": a_std, "c_scale": c_scale,
            "best_ckpt": str(bp), "best_ckpt_sha256": sha256_file(bp),
            "final_ckpt": str(fp), "final_ckpt_sha256": sha256_file(fp),
            "best_epoch": best_epoch, "stop_epoch": stop_epoch,
            "best_val_loss": best_val, "final_val_loss": val_hist[-1],
            "train_duration_sec": dur, "grad_norm_max": float(max(gn_hist)),
        })
    except Exception as e:
        q.put({"status": "FAILED", "arm": arm, "mu": mu, "reason": f"{type(e).__name__}: {e}"})


def run_train_watchdog(arm: str, mu: int, ds: Path, out_dir: Path, timeout_sec: float = 300.0) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_train_worker, args=(arm, mu, str(ds), str(out_dir), 42, q))
    p.start()
    try:
        res = q.get(timeout=timeout_sec)
        p.join(timeout=10.0)
        return res
    except queue_mod.Empty:
        if p.is_alive():
            p.terminate()
            p.join(timeout=5.0)
        return {"status": "FAILED", "arm": arm, "mu": mu, "reason": f"WATCHDOG_TIMEOUT_{timeout_sec}s"}


def evaluate_structured(arm: str, mu: int, tr: dict[str, Any], ds: Path, dur: float, out_traj: Path) -> dict[str, Any]:
    set_single_thread()
    vdp = VanDerPol(mu=float(mu))
    z = np.load(ds, allow_pickle=True)
    xm, xs = z["x_mean"], z["x_std"]
    am, a_std, c_scale = tr["a_mean"], tr["a_std"], tr["c_scale"]
    model = build_scalar_model(seed=42, dtype=torch.float64)
    model.load_state_dict(torch.load(tr["best_ckpt"], map_location="cpu", weights_only=True))
    model.eval()

    def lrhs(t: float, y: np.ndarray) -> np.ndarray:
        return structured_rhs_np(arm, model, y, xm, xs, am, a_std, c_scale)

    def ljac(t: float, y: np.ndarray) -> np.ndarray:
        return structured_jacobian_ad(arm, model, y, xm, xs, am, a_std, c_scale)

    # 1. Derivative metrics (acceleration component separately!)
    tx_e, ty_e, tc_e = z["test_x"], z["test_y"], z["test_cats"]
    yp_e = structured_rhs_np(arm, model, tx_e, xm, xs, am, a_std, c_scale)
    a_r2 = r2_score_np(ty_e[:, 1], yp_e[:, 1])
    a_rel = float(np.linalg.norm(yp_e[:, 1] - ty_e[:, 1]) / max(float(np.linalg.norm(ty_e[:, 1])), 1e-6))
    ms = tc_e == "slow"
    slow_a_rel = float(np.linalg.norm(yp_e[ms, 1] - ty_e[ms, 1]) / max(float(np.linalg.norm(ty_e[ms, 1])), 1e-6))
    slow_a_r2 = r2_score_np(ty_e[ms, 1], yp_e[ms, 1])

    # 2. AD vs FD Jacobian cross-check & origin check
    fd_errs = []
    for idx in np.linspace(0, len(tx_e) - 1, 10, dtype=int):
        ja = ljac(0.0, tx_e[idx])
        jf = structured_jacobian_fd(arm, model, tx_e[idx], xm, xs, am, a_std, c_scale)
        fd_errs.append(float(np.linalg.norm(ja - jf) / max(float(np.linalg.norm(ja)), 1e-12)))

    f0 = lrhs(0.0, np.array([0.0, 0.0]))
    j0 = ljac(0.0, np.array([0.0, 0.0]))
    ev0 = np.linalg.eigvals(j0)
    origin_res = float(np.linalg.norm(f0))
    origin_info = {
        "residual_norm": origin_res,
        "eig_real": [float(np.real(e)) for e in ev0],
        "eig_imag": [float(np.imag(e)) for e in ev0],
        "trace": float(np.trace(j0)),
        "det": float(np.linalg.det(j0)),
        "stability": classify_stability(ev0) if origin_res <= 1e-6 else "ORIGIN_NOT_EQUILIBRIUM",
        "g_theta_00": float(g_theta_np(model, np.array([0.0, 0.0]), xm, xs, c_scale)) if arm == "E2" else None,
    }

    # 3. Stiffness diagnostics on common test states
    ja_list = [vdp.jacobian(0.0, xi) for xi in tx_e]
    jl_list = [ljac(0.0, xi) for xi in tx_e]
    sa_s = jacobian_spectral_stats(ja_list)
    sl_s = jacobian_spectral_stats(jl_list)
    jfrob = [float(np.linalg.norm(j2 - j1) / max(float(np.linalg.norm(j1)), 1e-12)) for j1, j2 in zip(ja_list, jl_list)]

    # 4. E2 post-training damping & energy diagnostics
    e2_diag = None
    if arm == "E2":
        g_pred = g_theta_np(model, tx_e, xm, xs, c_scale)
        g_true = float(mu) * (1.0 - tx_e[:, 0] ** 2)
        dE_pred = g_pred * (tx_e[:, 1] ** 2)
        dE_true = g_true * (tx_e[:, 1] ** 2)
        e2_diag = {
            "g_theta_r2": r2_score_np(g_true, g_pred),
            "g_theta_rel_l2": float(np.linalg.norm(g_pred - g_true) / max(float(np.linalg.norm(g_true)), 1e-6)),
            "g_theta_slow_rel_l2": float(np.linalg.norm(g_pred[ms] - g_true[ms]) / max(float(np.linalg.norm(g_true[ms])), 1e-6)),
            "dEdt_r2": r2_score_np(dE_true, dE_pred),
            "dEdt_sign_agreement": float(np.mean(np.sign(dE_pred) == np.sign(dE_true))),
        }

    # 5. Full two-cycle rollout (float64 Radau + exact AD Jacobian + BDF cross-check)
    sa = solve_ivp(vdp.rhs, (0.0, dur), [2.0, 0.0], method="Radau", jac=vdp.jacobian, rtol=1e-12, atol=1e-14, dense_output=True)
    cnt = [0]
    def wr(t: float, y: np.ndarray) -> np.ndarray:
        cnt[0] += 1
        if cnt[0] > 300_000:
            raise RuntimeError("MAX_RHS_EVALS_300K")
        return lrhs(t, y)
    ro: dict[str, Any] = {}
    try:
        sl = solve_ivp(wr, (0.0, dur), [2.0, 0.0], method="Radau", jac=ljac, rtol=1e-9, atol=1e-11, dense_output=True)
        if sl.success and np.all(np.isfinite(sl.y)):
            tg = build_transition_grid(dur, sa.sol, sl.sol, float(mu), level=4)
            ya, yl = sa.sol(tg), sl.sol(tg)
            rel_l2 = trapz_rel_l2(tg, yl, ya)
            x_l2 = float(math.sqrt(np.trapezoid((yl[0] - ya[0]) ** 2, tg) / max(float(np.trapezoid(ya[0] ** 2, tg)), 1e-30)))
            v_l2 = float(math.sqrt(np.trapezoid((yl[1] - ya[1]) ** 2, tg) / max(float(np.trapezoid(ya[1] ** 2, tg)), 1e-30)))
            pk_a, pk_l = _exact_peak_v(sa.sol, dur), _exact_peak_v(sl.sol, dur)
            pk_err = 100.0 * abs(pk_l - pk_a) / max(pk_a, 1e-12)
            za, zl = upward_zero_crossings(tg, ya[0]), upward_zero_crossings(tg, yl[0])
            per_a = float(np.median(np.diff(za))) if len(za) >= 2 else None
            per_l = float(np.median(np.diff(zl))) if len(zl) >= 2 else None
            per_err = (100.0 * abs(per_l - per_a) / per_a) if (per_a and per_l) else None
            bdf_agree = None
            try:
                sb = solve_ivp(lrhs, (0.0, dur), [2.0, 0.0], method="BDF", jac=ljac, rtol=1e-9, atol=1e-11, dense_output=True)
                if sb.success and np.all(np.isfinite(sb.y)):
                    bdf_agree = trapz_rel_l2(tg, sl.sol(tg), sb.sol(tg))
            except Exception:
                pass
            ro = {
                "status": "CONVERGED", "actual_rhs": cnt[0], "accepted_steps": int(len(sl.t) - 1),
                "two_cycle_rel_l2": rel_l2, "x_rel_l2": x_l2, "v_rel_l2": v_l2,
                "peak_v_ana": pk_a, "peak_v_lrn": pk_l, "peak_vel_err_pct": pk_err,
                "n_upward_zc_ref": int(len(za)), "n_upward_zc_lrn": int(len(zl)),
                "period_ref": per_a, "period_lrn": per_l, "period_err_pct": per_err,
                "radau_vs_bdf_rel_l2": bdf_agree,
            }
            tp = np.linspace(0.0, dur, 1200, dtype=np.float64)
            np.savez_compressed(out_traj, t=tp, ya=sa.sol(tp), yl=sl.sol(tp))
        else:
            ro = {"status": f"SOLVER_FAILED: {sl.message}", "actual_rhs": cnt[0]}
    except Exception as e:
        ro = {"status": f"{type(e).__name__}: {e}", "actual_rhs": cnt[0]}

    deriv_pass = a_r2 >= 0.99
    traj_pass = (
        ro.get("status") == "CONVERGED"
        and ro.get("two_cycle_rel_l2") is not None and ro["two_cycle_rel_l2"] <= 0.05
        and ro.get("period_err_pct") is not None and ro["period_err_pct"] <= 2.0
        and ro.get("peak_vel_err_pct") is not None and ro["peak_vel_err_pct"] <= 5.0
    )
    return {
        "arm": arm, "mu": mu,
        "accel_test_r2": a_r2, "accel_test_rel_l2": a_rel,
        "slow_accel_test_r2": slow_a_r2, "slow_accel_test_rel_l2": slow_a_rel,
        "ad_vs_fd_jac_max_rel_err": float(max(fd_errs)),
        "origin": origin_info,
        "stiffness": {
            "ana_rho_max": sa_s["rho_max"], "lrn_rho_max": sl_s["rho_max"],
            "rho_max_ratio": sl_s["rho_max"] / max(sa_s["rho_max"], 1e-12),
            "j_frob_rel_med": float(np.median(jfrob)), "j_frob_rel_p95": float(np.percentile(jfrob, 95)),
        },
        "e2_damping_energy_diag": e2_diag,
        "rollout": ro,
        "admission": {
            "DERIVATIVE_FIDELITY": "PASS" if deriv_pass else "FAIL",
            "TRAJECTORY_FIDELITY": "PASS" if traj_pass else "FAIL",
            "FUTURE_BENCHMARK_ELIGIBILITY": "ELIGIBLE" if (deriv_pass and traj_pass) else "NOT_ELIGIBLE",
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--p1-dir", type=Path, default=DEFAULT_P1_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.dry_run:
        m = build_scalar_model(seed=42)
        print(json.dumps({
            "dry_run": True, "arms": ["E1", "E2"], "mus": list(PILOT_MUS),
            "total_new_models": 6, "trainable_params": sum(p.numel() for p in m.parameters() if p.requires_grad),
        }, indent=2))
        return 0

    if not args.execute or os.environ.get("CONFIRM_EXP5B_PHASE2E") != "1":
        print("BLOCKED: pass --execute with CONFIRM_EXP5B_PHASE2E=1.")
        return 2

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.output_dir or (ROOT / "runs" / "exp5b_phase2e_struct" / f"{ts}_e1e2_6model")
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"BLOCKED: non-empty output dir: {out_dir}")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "trajs").mkdir(parents=True, exist_ok=True)

    proto_sha = sha256_file(args.protocol)
    sidecar = Path(str(args.protocol) + ".sha256")
    if sidecar.exists() and proto_sha != sidecar.read_text(encoding="utf-8").split()[0].strip().lower():
        print("BLOCKED: protocol SHA mismatch.")
        return 2

    p1 = json.loads((args.p1_dir / "phase1_dataset_summary.json").read_text(encoding="utf-8"))
    train_res: dict[str, Any] = {}
    eval_res: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []

    for mu in PILOT_MUS:
        ds = args.p1_dir / f"vdp_mu{mu}_dataset.npz"
        dur = float(p1["by_mu"][str(mu)]["two_cycle_duration"])
        init_hashes = {}
        for arm in ("E1", "E2"):
            print(f"\n[TRAIN {arm} mu={mu:3d}] (seed=42, 4417 params, float32)...")
            tr = run_train_watchdog(arm, mu, ds, out_dir, timeout_sec=300.0)
            train_res[f"{arm}_{mu}"] = tr
            if tr["status"] != "SUCCESS":
                print(f"  [FAILED] {tr['reason']}")
                continue
            init_hashes[arm] = tr["init_weights_sha256"]
            print(f"  [DONE] best_ep={tr['best_epoch']}/{tr['stop_epoch']} best_val={tr['best_val_loss']:.3e} dur={tr['train_duration_sec']:.1f}s")
            ev = evaluate_structured(arm, mu, tr, ds, dur, out_dir / "trajs" / f"{arm}_mu{mu}.npz")
            eval_res[f"{arm}_{mu}"] = ev
            ro = ev["rollout"]
            print(
                f"  [EVAL {arm} mu={mu:3d}] a_R2={ev['accel_test_r2']:.5f} slow_a_rel={100*ev['slow_accel_test_rel_l2']:5.2f}% "
                f"orig={ev['origin']['stability']} L2={ro.get('two_cycle_rel_l2')} per%={ro.get('period_err_pct')} "
                f"pk%={ro.get('peak_vel_err_pct')} ADMIT={ev['admission']['FUTURE_BENCHMARK_ELIGIBILITY']}"
            )
            csv_rows.append({
                "key": f"{arm}_{mu}", "arm": arm, "mu": mu,
                "best_epoch": tr["best_epoch"], "best_val_loss": tr["best_val_loss"],
                "accel_test_r2": ev["accel_test_r2"], "slow_accel_test_rel_l2": ev["slow_accel_test_rel_l2"],
                "origin_stability": ev["origin"]["stability"],
                "two_cycle_rel_l2": ro.get("two_cycle_rel_l2"),
                "period_err_pct": ro.get("period_err_pct"), "peak_vel_err_pct": ro.get("peak_vel_err_pct"),
                "n_upward_zc_lrn": ro.get("n_upward_zc_lrn"),
                "rho_max_ratio": ev["stiffness"]["rho_max_ratio"],
                "j_frob_rel_med": ev["stiffness"]["j_frob_rel_med"],
                "ADMIT": ev["admission"]["FUTURE_BENCHMARK_ELIGIBILITY"],
            })
        if "E1" in init_hashes and "E2" in init_hashes and init_hashes["E1"] != init_hashes["E2"]:
            raise AssertionError(f"Matched init hash mismatch for mu={mu}")

    summary = {
        "schema_version": "exp5b_phase2e_results_v1",
        "created_utc": ts,
        "protocol_file": str(args.protocol),
        "protocol_sha256": proto_sha,
        "new_models_trained": len([v for v in train_res.values() if v.get("status") == "SUCCESS"]),
        "training": train_res,
        "evaluations": eval_res,
    }
    sp = out_dir / "phase2e_summary.json"
    write_strict_json(sp, summary)
    cp = out_dir / "phase2e_summary.csv"
    with cp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(safe_json_val(csv_rows))
    (out_dir / "checksums.sha256").write_text(
        f"{sha256_file(sp)}  phase2e_summary.json\n{sha256_file(cp)}  phase2e_summary.csv\n",
        encoding="utf-8", newline="\n",
    )
    print(f"\n[COMPLETE] Phase 2E results saved to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
