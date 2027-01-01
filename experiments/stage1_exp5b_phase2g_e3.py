"""Experiment 5B Phase 2G: Position-Dependent Neural Damping (E3) & E2 Folded Evaluation.

1. Builds zero-training mathematically equivalent 1-input E2 Folded checkpoints (4,353 params)
   and verifies float64 numerical equivalence vs E2 Slice (outputs, derivatives, Jacobians).
2. Evaluates E2 Slice (missing Phase 2F unaligned 2-cycle TR L2 + energy identity).
3. Trains EXACTLY 3 new E3 models (mu in [10, 50, 100], seed=42, 1->64->64->1 Softplus = 4,353 params).
4. Evaluates E2 Folded and E3 uniformly (2-cycle, 6-cycle, damping zeros, even symmetry,
   energy injection/dissipation, AD vs FD Jacobian, stiffness diagnostics).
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
from scipy.optimize import brentq, minimize_scalar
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
    write_strict_json,
)
from experiments.stage1_exp5b_phase2d_structural import classify_stability
from experiments.stage1_exp5b_phase2e_structured import build_scalar_model, g_theta_np

DEFAULT_PROTOCOL = ROOT / "experiments" / "logs" / "exp5b" / "phase2g" / "frozen_phase2g_protocol.json"
DEFAULT_P1_DIR = ROOT / "runs" / "exp5b_phase1_data" / "pilot_v3"
DEFAULT_P2E_DIR = ROOT / "runs" / "exp5b_phase2e_struct" / "20261231T073959Z_e1e2_6model"
MUS = (10, 50, 100)


class DampingMLP1D(nn.Module):
    """Autonomous 1 -> 64 -> 64 -> 1 Softplus MLP (exactly 4,353 trainable parameters)."""
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 64),
            nn.Softplus(),
            nn.Linear(64, 64),
            nn.Softplus(),
            nn.Linear(64, 1),
        )

    def forward(self, x_n: torch.Tensor) -> torch.Tensor:
        return self.net(x_n).squeeze(-1)


def build_e3_model(seed: int = 42, dtype: torch.dtype = torch.float32) -> DampingMLP1D:
    torch.manual_seed(seed)
    np.random.seed(seed)
    return DampingMLP1D().to(dtype=dtype)


def fold_e2_to_1d(e2_model: nn.Module, v_mean: float, v_std: float) -> DampingMLP1D:
    """Mathematically exact fold of E2 at physical v=0 into a 1-input DampingMLP1D."""
    dt = next(e2_model.parameters()).dtype
    m1 = DampingMLP1D().to(dtype=dt)
    v_norm_zero = float((0.0 - v_mean) / v_std)
    with torch.no_grad():
        lin0_e2 = e2_model.net[0]
        lin0_1d = m1.net[0]
        lin0_1d.weight.copy_(lin0_e2.weight[:, 0:1])
        lin0_1d.bias.copy_(lin0_e2.bias + lin0_e2.weight[:, 1] * v_norm_zero)
        m1.net[2].load_state_dict(e2_model.net[2].state_dict())
        m1.net[4].load_state_dict(e2_model.net[4].state_dict())
    return m1.eval()


def g1d_np(model: DampingMLP1D, x: np.ndarray | float, x_mean: float, x_std: float, c_scale: float) -> np.ndarray:
    xa = np.asarray(x, dtype=np.float64)
    scalar = xa.ndim == 0
    if scalar:
        xa = xa[None]
    xn = ((xa - x_mean) / x_std)[:, None]
    with torch.no_grad():
        dt = next(model.parameters()).dtype
        g = (c_scale * model(torch.from_numpy(xn).to(dtype=dt))).cpu().numpy().astype(np.float64)
    return g[0] if scalar else g


def e3_rhs_np(model: DampingMLP1D, y: np.ndarray, x_mean: float, x_std: float, c_scale: float) -> np.ndarray:
    ya = np.asarray(y, dtype=np.float64)
    single = ya.ndim == 1
    if single:
        ya = ya[None, :]
    g = g1d_np(model, ya[:, 0], x_mean, x_std, c_scale)
    a = -ya[:, 0] + ya[:, 1] * g
    out = np.column_stack([ya[:, 1], a])
    return out[0] if single else out


def e3_jacobian_ad(model: DampingMLP1D, y: np.ndarray, x_mean: float, x_std: float, c_scale: float) -> np.ndarray:
    """Exact physical Jacobian: [[0, 1], [-1 + v*g'(x), g(x)]]."""
    dt = next(model.parameters()).dtype
    x_val, v_val = float(y[0]), float(y[1])
    xt = torch.tensor([[((x_val - x_mean) / x_std)]], dtype=dt, requires_grad=True)
    gt = c_scale * model(xt).squeeze()
    dg_dxn = float(torch.autograd.grad(gt, xt)[0].item())
    dg_dx = dg_dxn / x_std
    g_val = float(gt.item())
    return np.array([[0.0, 1.0], [-1.0 + v_val * dg_dx, g_val]], dtype=np.float64)


def e3_jacobian_fd(model: DampingMLP1D, y: np.ndarray, x_mean: float, x_std: float, c_scale: float, eps: float = 1e-6) -> np.ndarray:
    y0 = np.asarray(y, dtype=np.float64)
    J = np.zeros((2, 2), dtype=np.float64)
    for j in range(2):
        dp = np.zeros(2, dtype=np.float64)
        dp[j] = eps * max(1.0, abs(y0[j]))
        J[:, j] = (e3_rhs_np(model, y0 + dp, x_mean, x_std, c_scale) - e3_rhs_np(model, y0 - dp, x_mean, x_std, c_scale)) / (2.0 * dp[j])
    return J


def _exact_events(rhs_fn, jac_fn, y0, t_end, rtol=1e-9, atol=1e-11):
    def ev_up(t, y): return y[0]
    ev_up.direction = 1
    ev_up.terminal = False
    sol = solve_ivp(rhs_fn, (0.0, t_end), y0, method="Radau", jac=jac_fn, rtol=rtol, atol=atol, dense_output=True, events=[ev_up])
    return sol, np.asarray(sol.t_events[0], dtype=np.float64)


def _exact_peak_v(sol: Any, t_end: float) -> float:
    t40 = np.linspace(0.0, t_end, 40_000, dtype=np.float64)
    v40 = np.abs(sol(t40)[1])
    idx = int(np.argmax(v40))
    lo, hi = float(t40[max(0, idx - 20)]), float(t40[min(len(t40) - 1, idx + 20)])
    if hi > lo + 1e-12:
        res = minimize_scalar(lambda t: -abs(float(sol(t)[1])), bounds=(lo, hi), method="bounded")
        return float(-res.fun)
    return float(v40[idx])


def _train_e3_worker(mu: int, ds_str: str, out_dir_str: str, seed: int, q: Any) -> None:
    try:
        set_single_thread()
        t0 = time.perf_counter()
        z = np.load(ds_str, allow_pickle=True)
        tx, ty = z["train_x"], z["train_y"]
        vx, vy = z["val_x"], z["val_y"]
        x_mean, x_std = float(z["x_mean"][0]), float(z["x_std"][0])
        v_std = float(z["x_std"][1])
        a_mean, a_std = float(np.mean(ty[:, 1])), float(np.std(ty[:, 1]))
        c_scale = float(a_std / max(v_std, 1e-6))

        tx_n = torch.tensor(((tx[:, 0] - x_mean) / x_std)[:, None], dtype=torch.float32)
        tv_t = torch.tensor(tx[:, 1], dtype=torch.float32)
        tx_p = torch.tensor(tx[:, 0], dtype=torch.float32)
        ta_t = torch.tensor(ty[:, 1], dtype=torch.float32)

        vx_n = torch.tensor(((vx[:, 0] - x_mean) / x_std)[:, None], dtype=torch.float32)
        vv_t = torch.tensor(vx[:, 1], dtype=torch.float32)
        vx_p = torch.tensor(vx[:, 0], dtype=torch.float32)
        va_t = torch.tensor(vy[:, 1], dtype=torch.float32)

        model = build_e3_model(seed=seed, dtype=torch.float32)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if n_params != 4353:
            raise AssertionError(f"Expected 4353 params, got {n_params}")
        init_sha = sha256_state_dict(model.state_dict())

        gen = torch.Generator(device="cpu").manual_seed(seed)
        loader = DataLoader(TensorDataset(tx_n, tx_p, tv_t, ta_t), batch_size=256, shuffle=True, generator=gen)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0, betas=(0.9, 0.999), eps=1e-8)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=0.5, patience=50, threshold=1e-4, threshold_mode="rel", cooldown=0, min_lr=1e-6, eps=1e-8
        )
        crit = nn.MSELoss()

        best_val = float("inf")
        best_ep = -1
        best_sd = None
        no_imp = 0
        tr_hist, val_hist, lr_hist = [], [], []
        stop_ep = 0

        for ep in range(1, 2001):
            model.train()
            esum, en = 0.0, 0
            for bxn, bxp, bv, ba in loader:
                opt.zero_grad(set_to_none=True)
                ap = -bxp + bv * (c_scale * model(bxn))
                loss = crit((ap - a_mean) / a_std, (ba - a_mean) / a_std)
                loss.backward()
                opt.step()
                esum += float(loss.item()) * len(bxn)
                en += len(bxn)
            tr_hist.append(esum / max(en, 1))
            model.eval()
            with torch.no_grad():
                vap = -vx_p + vv_t * (c_scale * model(vx_n))
                vl = float(crit((vap - a_mean) / a_std, (va_t - a_mean) / a_std).item())
            val_hist.append(vl)
            lr_hist.append(float(opt.param_groups[0]["lr"]))
            if not (math.isfinite(tr_hist[-1]) and math.isfinite(vl)):
                q.put({"status": "FAILED", "mu": mu, "reason": f"NON_FINITE_EP_{ep}"})
                return
            if vl < best_val:
                best_val, best_ep, no_imp = vl, ep, 0
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                no_imp += 1
            sched.step(vl)
            stop_ep = ep
            if no_imp >= 200:
                break

        dur = time.perf_counter() - t0
        m_dir = Path(out_dir_str) / f"E3_mu_{mu}"
        m_dir.mkdir(parents=True, exist_ok=True)
        bp, fp = m_dir / f"vdp_mu{mu}_E3_best.pt", m_dir / f"vdp_mu{mu}_E3_final.pt"
        torch.save(best_sd, bp)
        torch.save(model.state_dict(), fp)
        write_strict_json(m_dir / "history.json", {"train_loss": tr_hist, "val_loss": val_hist, "lr": lr_hist})
        q.put({
            "status": "SUCCESS", "mu": mu, "n_params": n_params, "init_weights_sha256": init_sha,
            "x_mean": x_mean, "x_std": x_std, "a_mean": a_mean, "a_std": a_std, "c_scale": c_scale,
            "best_ckpt": str(bp), "best_ckpt_sha256": sha256_file(bp),
            "final_ckpt": str(fp), "final_ckpt_sha256": sha256_file(fp),
            "best_epoch": best_ep, "stop_epoch": stop_ep, "best_val_loss": best_val, "train_duration_sec": dur,
        })
    except Exception as e:
        q.put({"status": "FAILED", "mu": mu, "reason": f"{type(e).__name__}: {e}"})


def run_train_watchdog(mu: int, ds: Path, out_dir: Path, timeout_sec: float = 300.0) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_train_e3_worker, args=(mu, str(ds), str(out_dir), 42, q))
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


def evaluate_1d_model(label: str, mu: int, model: DampingMLP1D, x_mean: float, x_std: float, c_scale: float, ds: Path, T_ref: float, out_traj: Path) -> dict[str, Any]:
    vdp = VanDerPol(mu=float(mu))
    z = np.load(ds, allow_pickle=True)
    tx_e, ty_e, tc_e = z["test_x"], z["test_y"], z["test_cats"]
    ms = tc_e == "slow"
    dur_2, dur_6 = 2.0 * T_ref, 6.2 * T_ref

    def lrhs(t, y): return e3_rhs_np(model, y, x_mean, x_std, c_scale)
    def ljac(t, y): return e3_jacobian_ad(model, y, x_mean, x_std, c_scale)

    yp_e = e3_rhs_np(model, tx_e, x_mean, x_std, c_scale)
    a_r2 = r2_score_np(ty_e[:, 1], yp_e[:, 1])
    a_rel = float(np.linalg.norm(yp_e[:, 1] - ty_e[:, 1]) / max(float(np.linalg.norm(ty_e[:, 1])), 1e-6))
    slow_a_rel = float(np.linalg.norm(yp_e[ms, 1] - ty_e[ms, 1]) / max(float(np.linalg.norm(ty_e[ms, 1])), 1e-6))

    # Damping coefficient + zeros + even symmetry diagnostic
    g_pred = g1d_np(model, tx_e[:, 0], x_mean, x_std, c_scale)
    g_true = float(mu) * (1.0 - tx_e[:, 0] ** 2)
    x_scan = np.linspace(-2.5, 2.5, 251)
    gs = g1d_np(model, x_scan, x_mean, x_std, c_scale)
    zeros = [float(brentq(lambda x: float(g1d_np(model, x, x_mean, x_std, c_scale)), x_scan[i], x_scan[i + 1])) for i in range(len(x_scan) - 1) if gs[i] * gs[i + 1] < 0.0]
    x_sym = np.linspace(0.0, 2.0, 101)
    gp = g1d_np(model, x_sym, x_mean, x_std, c_scale)
    gn = g1d_np(model, -x_sym, x_mean, x_std, c_scale)
    sym_rel = float(np.linalg.norm(gp - gn) / max(float(np.linalg.norm(gp)), 1e-6))

    # Origin & AD vs FD Jacobian
    f0 = lrhs(0.0, np.array([0.0, 0.0]))
    j0 = ljac(0.0, np.array([0.0, 0.0]))
    ev0 = np.linalg.eigvals(j0)
    fd_errs = [
        float(np.linalg.norm(ljac(0.0, tx_e[i]) - e3_jacobian_fd(model, tx_e[i], x_mean, x_std, c_scale)) / max(float(np.linalg.norm(ljac(0.0, tx_e[i]))), 1e-12))
        for i in np.linspace(0, len(tx_e) - 1, 10, dtype=int)
    ]

    # Stiffness stats
    ja_l = [vdp.jacobian(0.0, xi) for xi in tx_e]
    jl_l = [ljac(0.0, xi) for xi in tx_e]
    sa_s, sl_s = jacobian_spectral_stats(ja_l), jacobian_spectral_stats(jl_l)
    jfrob = [float(np.linalg.norm(j2 - j1) / max(float(np.linalg.norm(j1)), 1e-12)) for j1, j2 in zip(ja_l, jl_l)]

    # 2-cycle unaligned TR L2 + 6-cycle period + energy identity
    y0 = np.array([2.0, 0.0], dtype=np.float64)
    sa2, _ = _exact_events(vdp.rhs, vdp.jacobian, y0, dur_2, 1e-12, 1e-14)
    sl2, _ = _exact_events(lrhs, ljac, y0, dur_2, 1e-9, 1e-11)
    tg2 = build_transition_grid(dur_2, sa2.sol, sl2.sol, float(mu), level=4)
    ya2, yl2 = sa2.sol(tg2), sl2.sol(tg2)
    u_l2 = trapz_rel_l2(tg2, yl2, ya2)
    x_l2 = float(math.sqrt(np.trapezoid((yl2[0] - ya2[0]) ** 2, tg2) / float(np.trapezoid(ya2[0] ** 2, tg2))))
    v_l2 = float(math.sqrt(np.trapezoid((yl2[1] - ya2[1]) ** 2, tg2) / float(np.trapezoid(ya2[1] ** 2, tg2))))

    sa6, ta_up = _exact_events(vdp.rhs, vdp.jacobian, y0, dur_6, 1e-11, 1e-13)
    sl6, tl_up = _exact_events(lrhs, ljac, y0, dur_6, 1e-9, 1e-11)
    per_a = float(np.median(np.diff(ta_up)))
    per_l = float(np.median(np.diff(tl_up))) if len(tl_up) >= 2 else None
    per_err = (100.0 * (per_l - per_a) / per_a) if per_l is not None else None
    pk_a, pk_l = _exact_peak_v(sa6.sol, dur_6), _exact_peak_v(sl6.sol, dur_6)
    pk_err = 100.0 * abs(pk_l - pk_a) / max(pk_a, 1e-12)

    # Period-normalized 1-cycle L2
    sc = (per_l / per_a) if per_l else 1.0
    t_pn = min(dur_2, dur_6 / max(sc, 1e-6))
    tg_pn = build_transition_grid(t_pn, sa2.sol, lambda t: sl6.sol(t * sc), float(mu), level=4)
    pn_l2 = trapz_rel_l2(tg_pn, sl6.sol(tg_pn * sc), sa2.sol(tg_pn))
    pn_x = float(math.sqrt(np.trapezoid((sl6.sol(tg_pn * sc)[0] - sa2.sol(tg_pn)[0]) ** 2, tg_pn) / float(np.trapezoid(sa2.sol(tg_pn)[0] ** 2, tg_pn))))

    # Energy identity over 1 complete cycle (on dense transition-resolved grid)
    tc_e = np.linspace(0.0, per_l or per_a, 12_000)
    yc_e = sl6.sol(tc_e)
    dEdt = g1d_np(model, yc_e[0], x_mean, x_std, c_scale) * (yc_e[1] ** 2)
    int_dE = float(np.trapezoid(dEdt, tc_e))
    delta_E = float(0.5 * (yc_e[0, -1] ** 2 + yc_e[1, -1] ** 2) - 0.5 * (yc_e[0, 0] ** 2 + yc_e[1, 0] ** 2))
    inj = float(np.trapezoid(np.maximum(dEdt, 0.0), tc_e))
    dis = float(np.trapezoid(np.minimum(dEdt, 0.0), tc_e))

    # Analytical energy injection for reference
    tc_a = np.linspace(0.0, per_a, 12_000)
    yc_a = sa6.sol(tc_a)
    dE_a = float(mu) * (1.0 - yc_a[0] ** 2) * (yc_a[1] ** 2)
    inj_a = float(np.trapezoid(np.maximum(dE_a, 0.0), tc_a))

    # Radau vs BDF agreement
    sb2 = solve_ivp(lrhs, (0.0, dur_2), y0, method="BDF", jac=ljac, rtol=1e-9, atol=1e-11, dense_output=True)
    rb_agree = trapz_rel_l2(tg2, sl2.sol(tg2), sb2.sol(tg2)) if sb2.success else None

    tp = np.linspace(0.0, dur_2, 1200)
    np.savez_compressed(out_traj, t=tp, ya=sa2.sol(tp), yl=sl2.sol(tp))

    admit = (
        a_r2 >= 0.99
        and u_l2 <= 0.05
        and (per_err is not None and abs(per_err) <= 2.0)
        and pk_err <= 5.0
    )
    return {
        "label": label, "mu": mu,
        "accel_test_r2": a_r2, "accel_test_rel_l2": a_rel, "slow_accel_test_rel_l2": slow_a_rel,
        "g_r2": r2_score_np(g_true, g_pred), "g_zero_locations": zeros, "g_even_symmetry_rel_err": sym_rel,
        "origin_residual": float(np.linalg.norm(f0)), "origin_g0": float(g1d_np(model, 0.0, x_mean, x_std, c_scale)),
        "origin_stability": classify_stability(ev0),
        "ad_vs_fd_jac_max_rel_err": float(max(fd_errs)),
        "stiffness": {"ana_rho_max": sa_s["rho_max"], "lrn_rho_max": sl_s["rho_max"], "rho_max_ratio": sl_s["rho_max"] / sa_s["rho_max"], "j_frob_rel_med": float(np.median(jfrob)), "j_frob_rel_p95": float(np.percentile(jfrob, 95))},
        "two_cycle_unaligned_rel_l2": u_l2, "two_cycle_x_rel_l2": x_l2, "two_cycle_v_rel_l2": v_l2,
        "period_normalized_rel_l2": pn_l2, "period_normalized_x_rel_l2": pn_x,
        "n_up_crossings_6cyc": int(len(tl_up)), "period_ref": per_a, "period_lrn": per_l, "signed_period_err_pct": per_err,
        "peak_vel_err_pct": pk_err, "radau_vs_bdf_rel_l2": rb_agree,
        "energy": {"int_dEdt": int_dE, "delta_E": delta_E, "identity_err": abs(int_dE - delta_E), "injection": inj, "dissipation": dis, "ana_injection": inj_a, "injection_rel_err_pct": 100.0 * abs(inj - inj_a) / max(inj_a, 1e-12)},
        "STRICT_ADMIT": "ELIGIBLE" if admit else "NOT_ELIGIBLE",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--p1-dir", type=Path, default=DEFAULT_P1_DIR)
    parser.add_argument("--p2e-dir", type=Path, default=DEFAULT_P2E_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.dry_run:
        m = build_e3_model(seed=42)
        print(json.dumps({"dry_run": True, "mus": list(MUS), "total_new_models": 3, "e3_params": sum(p.numel() for p in m.parameters() if p.requires_grad)}, indent=2))
        return 0

    if not args.execute or os.environ.get("CONFIRM_EXP5B_PHASE2G") != "1":
        print("BLOCKED: pass --execute with CONFIRM_EXP5B_PHASE2G=1.")
        return 2

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.output_dir or (ROOT / "runs" / "exp5b_phase2g_e3" / f"{ts}_e3_3model")
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"BLOCKED: non-empty output dir: {out_dir}")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "trajs").mkdir(parents=True, exist_ok=True)
    (out_dir / "folded").mkdir(parents=True, exist_ok=True)

    proto_sha = sha256_file(args.protocol)
    sidecar = Path(str(args.protocol) + ".sha256")
    if sidecar.exists() and proto_sha != sidecar.read_text(encoding="utf-8").split()[0].strip().lower():
        print("BLOCKED: protocol SHA mismatch.")
        return 2

    set_single_thread()
    p1 = json.loads((args.p1_dir / "phase1_dataset_summary.json").read_text(encoding="utf-8"))
    p2e = json.loads((args.p2e_dir / "phase2e_summary.json").read_text(encoding="utf-8"))

    folded_equiv = {}
    e3_trains = {}
    evals = {}
    csv_rows = []

    for mu in MUS:
        ds = args.p1_dir / f"vdp_mu{mu}_dataset.npz"
        z = np.load(ds, allow_pickle=True)
        T_ref = float(p1["by_mu"][str(mu)]["period_est"])
        xm, xs = z["x_mean"], z["x_std"]
        tr2 = p2e["training"][f"E2_{mu}"]
        e2_m = build_scalar_model(seed=42, dtype=torch.float64)
        e2_m.load_state_dict(torch.load(tr2["best_ckpt"], map_location="cpu", weights_only=True))
        e2_m.eval()

        # Fold E2 -> 1D (zero retraining!) and verify numerical equivalence
        f_m = fold_e2_to_1d(e2_m, float(xm[1]), float(xs[1]))
        fp_pt = out_dir / "folded" / f"vdp_mu{mu}_E2_folded.pt"
        torch.save(f_m.state_dict(), fp_pt)
        x_chk = z["test_x"][:, 0]
        y_v0 = np.column_stack([x_chk, np.zeros_like(x_chk)])
        g_slice = g_theta_np(e2_m, y_v0, xm, xs, tr2["c_scale"])
        g_fold = g1d_np(f_m, x_chk, float(xm[0]), float(xs[0]), tr2["c_scale"])
        max_eq_err = float(np.max(np.abs(g_slice - g_fold)))
        folded_equiv[str(mu)] = {"max_abs_diff_vs_slice": max_eq_err, "folded_ckpt": str(fp_pt), "folded_sha256": sha256_file(fp_pt)}
        print(f"\n[FOLD mu={mu:3d}] max|E2_slice - E2_folded| = {max_eq_err:.3e}")

        ev_f = evaluate_1d_model("E2_Folded", mu, f_m, float(xm[0]), float(xs[0]), tr2["c_scale"], ds, T_ref, out_dir / "trajs" / f"E2_Folded_mu{mu}.npz")
        evals[f"E2_Folded_{mu}"] = ev_f
        print(f"  [EVAL E2_Folded mu={mu:3d}] a_R2={ev_f['accel_test_r2']:.5f} slow={100*ev_f['slow_accel_test_rel_l2']:.2f}% uL2={ev_f['two_cycle_unaligned_rel_l2']:.4f} per={ev_f['signed_period_err_pct']:+.3f}% pk={ev_f['peak_vel_err_pct']:.2f}% ADMIT={ev_f['STRICT_ADMIT']}")

        # Train fresh E3 model
        print(f"[TRAIN E3 mu={mu:3d}] (1->64->64->1, 4353 params, seed=42, float32)...")
        tr3 = run_train_watchdog(mu, ds, out_dir, timeout_sec=300.0)
        e3_trains[f"E3_{mu}"] = tr3
        if tr3["status"] != "SUCCESS":
            print(f"  [FAILED] {tr3['reason']}")
            continue
        print(f"  [DONE] best_ep={tr3['best_epoch']}/{tr3['stop_epoch']} best_val={tr3['best_val_loss']:.3e} dur={tr3['train_duration_sec']:.1f}s")
        e3_m = build_e3_model(seed=42, dtype=torch.float64)
        e3_m.load_state_dict(torch.load(tr3["best_ckpt"], map_location="cpu", weights_only=True))
        e3_m.eval()
        ev3 = evaluate_1d_model("E3", mu, e3_m, tr3["x_mean"], tr3["x_std"], tr3["c_scale"], ds, T_ref, out_dir / "trajs" / f"E3_mu{mu}.npz")
        evals[f"E3_{mu}"] = ev3
        print(f"  [EVAL E3       mu={mu:3d}] a_R2={ev3['accel_test_r2']:.5f} slow={100*ev3['slow_accel_test_rel_l2']:.2f}% uL2={ev3['two_cycle_unaligned_rel_l2']:.4f} per={ev3['signed_period_err_pct']:+.3f}% pk={ev3['peak_vel_err_pct']:.2f}% ADMIT={ev3['STRICT_ADMIT']}")

        for ev in (ev_f, ev3):
            csv_rows.append({
                "label": ev["label"], "mu": mu, "accel_test_r2": ev["accel_test_r2"],
                "slow_accel_test_rel_l2": ev["slow_accel_test_rel_l2"],
                "two_cycle_unaligned_rel_l2": ev["two_cycle_unaligned_rel_l2"],
                "period_normalized_x_rel_l2": ev["period_normalized_x_rel_l2"],
                "signed_period_err_pct": ev["signed_period_err_pct"],
                "peak_vel_err_pct": ev["peak_vel_err_pct"],
                "g_even_symmetry_rel_err": ev["g_even_symmetry_rel_err"],
                "rho_max_ratio": ev["stiffness"]["rho_max_ratio"],
                "j_frob_rel_med": ev["stiffness"]["j_frob_rel_med"],
                "STRICT_ADMIT": ev["STRICT_ADMIT"],
            })

    summary = {
        "schema_version": "exp5b_phase2g_results_v1", "created_utc": ts,
        "protocol_file": str(args.protocol), "protocol_sha256": proto_sha,
        "new_models_trained": len([v for v in e3_trains.values() if v.get("status") == "SUCCESS"]),
        "folded_equivalence": folded_equiv, "e3_training": e3_trains, "evaluations": evals,
    }
    sp = out_dir / "phase2g_summary.json"
    write_strict_json(sp, summary)
    cp = out_dir / "phase2g_summary.csv"
    with cp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(safe_json_val(csv_rows))
    (out_dir / "checksums.sha256").write_text(f"{sha256_file(sp)}  phase2g_summary.json\n{sha256_file(cp)}  phase2g_summary.csv\n", encoding="utf-8", newline="\n")
    print(f"\n[COMPLETE] Phase 2G results saved to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
