"""Experiment 5B Phase 2C: Controlled 5-Model Ablation Runner (Arms B & C vs Frozen Arm A).

Arm A (existing, NO retraining): mu in [10, 50, 100] from Phase 2 pilot.
Arm B (extended budget only):    mu in [50, 100], max_epochs=5000, global std MSE.
Arm C (region-RMS loss only):    mu in [10, 50, 100], max_epochs=2000, region-RMS norm MSE.

Controlled invariants:
  - Identical W=64, L=2, Softplus, 4,482 params, seed=42, init_weights_sha256 verified vs Phase 2
  - Identical training datasets (pilot_v3), batch_size=256, AdamW(1e-3), ReduceLROnPlateau, patience=200
  - Original global standardized validation MSE used for checkpoint selection, LR & early stopping
  - Per-horizon exception isolation in rollout evaluation (with AD Jacobian for Radau/BDF)
  - Exact peak velocity via local extremum optimization (minimize_scalar)
  - Artificial equilibrium detection (scipy.optimize.root) on every model
  - Sealed confirmatory ICs ([2.25,-0.15], [-2.20,0.15]) are NEVER used here.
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
from scipy.optimize import minimize_scalar, root
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.systems import VanDerPol
from experiments.stage1_exp5b_phase2_train import (
    build_model,
    build_transition_grid,
    derivative_metrics,
    jacobian_spectral_stats,
    phys_jacobian_ad,
    phys_rhs_np,
    safe_json_val,
    set_single_thread,
    sha256_file,
    sha256_state_dict,
    trapz_rel_l2,
    upward_zero_crossings,
    write_strict_json,
)

DEFAULT_PROTOCOL = ROOT / "experiments" / "logs" / "exp5b" / "phase2c" / "frozen_phase2c_ablation_protocol.json"
DEFAULT_P1_DIR = ROOT / "runs" / "exp5b_phase1_data" / "pilot_v3"
DEFAULT_P2_DIR = ROOT / "runs" / "exp5b_phase2_train" / "20261231T063736Z_pilot_4model"
REGIONS = ("slow", "trans_pos", "trans_neg", "transient", "off_traj")


def compute_region_rms_scales(train_y: np.ndarray, train_cats: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Compute s[r, j] = sqrt(mean(f[r, j]^2)) and eps[j] = 0.01 * global_rms[j] strictly from train labels."""
    eps = 0.01 * np.sqrt(np.mean(train_y ** 2, axis=0))
    scales = {}
    for r in REGIONS:
        mk = train_cats == r
        if np.any(mk):
            scales[r] = np.sqrt(np.mean(train_y[mk] ** 2, axis=0))
        else:
            scales[r] = np.sqrt(np.mean(train_y ** 2, axis=0))
    return scales, eps


def _exact_peak_v(sol: Any, t_end: float) -> float:
    t40 = np.linspace(0.0, t_end, 40_000, dtype=np.float64)
    v40 = np.abs(sol(t40)[1])
    idx = int(np.argmax(v40))
    lo, hi = float(t40[max(0, idx - 20)]), float(t40[min(len(t40) - 1, idx + 20)])
    if hi > lo + 1e-12:
        res = minimize_scalar(lambda t: -abs(float(sol(t)[1])), bounds=(lo, hi), method="bounded")
        return float(-res.fun)
    return float(v40[idx])


def _train_ablation_worker(
    arm: str,
    mu: int,
    loss_mode: str,
    max_epochs: int,
    expected_init_sha: str,
    ds_path_str: str,
    out_dir_str: str,
    seed: int,
    q: Any,
) -> None:
    try:
        set_single_thread()
        t0 = time.perf_counter()
        z = np.load(ds_path_str, allow_pickle=True)
        tx, ty, tc = z["train_x"], z["train_y"], z["train_cats"]
        vx, vy, vc = z["val_x"], z["val_y"], z["val_cats"]
        xm, xs, ym, ys = z["x_mean"], z["x_std"], z["y_mean"], z["y_std"]

        # Map region strings to integer ids
        reg_to_id = {r: i for i, r in enumerate(REGIONS)}
        tc_id = np.array([reg_to_id[str(c)] for c in tc], dtype=np.int64)
        vc_id = np.array([reg_to_id[str(c)] for c in vc], dtype=np.int64)

        scales_dict, eps_np = compute_region_rms_scales(ty, tc)
        # Precompute per-sample normalized denominator tensor for physical-space loss C:
        # L_i = mean_j ( (f_pred_phys[i,j] - f_true_phys[i,j])^2 / (s[r_i,j]^2 + eps[j]^2) )
        # Since f_pred_phys - f_true_phys = y_std * (g_pred - g_true):
        # weight[r, j] = (y_std[j]^2) / (s[r, j]^2 + eps[j]^2)
        w_mat = np.zeros((len(REGIONS), 2), dtype=np.float32)
        for i, r in enumerate(REGIONS):
            w_mat[i] = ((ys ** 2) / (scales_dict[r] ** 2 + eps_np ** 2)).astype(np.float32)
        w_mat_t = torch.from_numpy(w_mat)

        tx_n = torch.tensor((tx - xm) / xs, dtype=torch.float32)
        ty_n = torch.tensor((ty - ym) / ys, dtype=torch.float32)
        tc_t = torch.from_numpy(tc_id)
        vx_n = torch.tensor((vx - xm) / xs, dtype=torch.float32)
        vy_n = torch.tensor((vy - ym) / ys, dtype=torch.float32)
        vc_t = torch.from_numpy(vc_id)

        model = build_model(seed=seed, dtype=torch.float32)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        init_sha = sha256_state_dict(model.state_dict())
        if n_params != 4482:
            raise AssertionError(f"Param count mismatch: {n_params}")
        if init_sha != expected_init_sha:
            raise AssertionError(f"Init weights SHA mismatch for mu={mu}: {init_sha} != {expected_init_sha}")

        gen = torch.Generator(device="cpu").manual_seed(seed)
        loader = DataLoader(TensorDataset(tx_n, ty_n, tc_t), batch_size=256, shuffle=True, generator=gen)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0, betas=(0.9, 0.999), eps=1e-8)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=0.5, patience=50, threshold=1e-4, threshold_mode="rel", cooldown=0, min_lr=1e-6, eps=1e-8
        )
        crit = nn.MSELoss()

        def region_rms_loss(pred: torch.Tensor, target: torch.Tensor, r_ids: torch.Tensor) -> torch.Tensor:
            sq = (pred - target) ** 2
            w = w_mat_t[r_ids]  # (B, 2)
            per_sample = torch.mean(sq * w, dim=1)  # (B,)
            present = []
            for i in range(len(REGIONS)):
                mk = r_ids == i
                if bool(mk.any()):
                    present.append(per_sample[mk].mean())
            return torch.stack(present).mean()

        best_val = float("inf")
        best_epoch = -1
        best_sd = None
        no_improve = 0
        tr_hist, val_hist, val_reg_hist, lr_hist = [], [], [], []
        stop_epoch = 0

        for epoch in range(1, max_epochs + 1):
            model.train()
            ep_sum, ep_n = 0.0, 0
            for bx, by, br in loader:
                opt.zero_grad(set_to_none=True)
                pred = model(bx)
                if loss_mode == "global_std_mse":
                    loss = crit(pred, by)
                else:
                    loss = region_rms_loss(pred, by, br)
                loss.backward()
                opt.step()
                ep_sum += float(loss.item()) * len(bx)
                ep_n += len(bx)
            tr_hist.append(ep_sum / max(ep_n, 1))

            model.eval()
            with torch.no_grad():
                vp = model(vx_n)
                # ALWAYS select checkpoint / step LR / early stop on ORIGINAL global std val MSE!
                v_loss = float(crit(vp, vy_n).item())
                v_reg = float(region_rms_loss(vp, vy_n, vc_t).item())
            val_hist.append(v_loss)
            val_reg_hist.append(v_reg)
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
            "train_loss": tr_hist, "val_loss_global_std": val_hist, "val_loss_region_rms_diag": val_reg_hist, "lr": lr_hist
        })
        q.put({
            "status": "SUCCESS", "arm": arm, "mu": mu, "loss_mode": loss_mode, "max_epochs": max_epochs,
            "n_params": n_params, "init_weights_sha256": init_sha,
            "best_ckpt": str(bp), "best_ckpt_sha256": sha256_file(bp),
            "final_ckpt": str(fp), "final_ckpt_sha256": sha256_file(fp),
            "best_epoch": best_epoch, "stop_epoch": stop_epoch,
            "best_val_loss_global_std": best_val,
            "final_val_loss_global_std": val_hist[-1],
            "val_loss_region_rms_at_best": val_reg_hist[best_epoch - 1],
            "train_duration_sec": dur,
            "region_rms_scales": {k: v.tolist() for k, v in scales_dict.items()},
            "epsilon": eps_np.tolist(),
        })
    except Exception as e:
        q.put({"status": "FAILED", "arm": arm, "mu": mu, "reason": f"{type(e).__name__}: {e}"})


def run_train_watchdog(arm: str, mu: int, loss_mode: str, max_epochs: int, init_sha: str, ds: Path, out_dir: Path, timeout_sec: float = 600.0) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_train_ablation_worker, args=(arm, mu, loss_mode, max_epochs, init_sha, str(ds), str(out_dir), 42, q))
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


def evaluate_model(arm: str, mu: int, ckpt: Path, ds: Path, dur: float, out_traj: Path | None) -> dict[str, Any]:
    """Unified float64 scientific evaluation with AD Jacobian, per-horizon isolation, and eq detection."""
    set_single_thread()
    vdp = VanDerPol(mu=float(mu))
    z = np.load(ds, allow_pickle=True)
    xm, xs, ym, ys = z["x_mean"], z["x_std"], z["y_mean"], z["y_std"]
    model = build_model(seed=42, dtype=torch.float64)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.to(dtype=torch.float64).eval()

    def lrhs(t: float, y: np.ndarray) -> np.ndarray:
        return phys_rhs_np(model, y, xm, xs, ym, ys)

    def ljac(t: float, y: np.ndarray) -> np.ndarray:
        return phys_jacobian_ad(model, y, xm, xs, ym, ys)

    # 1. Derivative metrics (exploratory test split + slow/trans breakdown)
    tx_e, ty_e, tc_e = z["test_x"], z["test_y"], z["test_cats"]
    yp_e = phys_rhs_np(model, tx_e, xm, xs, ym, ys)
    dm_all = derivative_metrics(ty_e, yp_e)
    dm_slow = derivative_metrics(ty_e[tc_e == "slow"], yp_e[tc_e == "slow"])
    dm_tp = derivative_metrics(ty_e[tc_e == "trans_pos"], yp_e[tc_e == "trans_pos"])
    dm_tn = derivative_metrics(ty_e[tc_e == "trans_neg"], yp_e[tc_e == "trans_neg"])
    # Slow physical v_dot relative L2 (explicit component-specific!)
    slow_v_rel = float(np.linalg.norm(yp_e[tc_e == "slow", 1] - ty_e[tc_e == "slow", 1]) / max(float(np.linalg.norm(ty_e[tc_e == "slow", 1])), 1e-6))

    # 2. Two-cycle rollout with AD Jacobian & per-horizon exception isolation
    sa = solve_ivp(vdp.rhs, (0.0, dur), [2.0, 0.0], method="Radau", jac=vdp.jacobian, rtol=1e-12, atol=1e-14, dense_output=True)
    peak_ana = _exact_peak_v(sa.sol, dur)

    def safe_solve(method: str, rtol: float, atol: float, cap: int = 500_000):
        cnt = [0]
        def wr(t: float, y: np.ndarray) -> np.ndarray:
            cnt[0] += 1
            if cnt[0] > cap:
                raise RuntimeError("MAX_NFEV_CAP")
            return lrhs(t, y)
        try:
            sol = solve_ivp(wr, (0.0, dur), [2.0, 0.0], method=method, jac=ljac, rtol=rtol, atol=atol, dense_output=True)
            if not sol.success or not np.all(np.isfinite(sol.y)):
                return None, cnt[0], f"FAILED: {sol.message}"
            return sol, cnt[0], "CONVERGED"
        except Exception as e:
            return None, cnt[0], f"{type(e).__name__}: {e}"

    sl, n_rhs, st = safe_solve("Radau", 1e-9, 1e-11)
    sl_bdf, _, st_bdf = safe_solve("BDF", 1e-9, 1e-11)

    ro_out: dict[str, Any] = {"status": st, "actual_rhs": n_rhs, "bdf_status": st_bdf}
    if sl is not None:
        tg = build_transition_grid(dur, sa.sol, sl.sol, float(mu), level=4)
        ya, yl = sa.sol(tg), sl.sol(tg)
        rel_l2 = trapz_rel_l2(tg, yl, ya)
        x_l2 = float(math.sqrt(np.trapezoid((yl[0] - ya[0]) ** 2, tg) / max(float(np.trapezoid(ya[0] ** 2, tg)), 1e-30)))
        v_l2 = float(math.sqrt(np.trapezoid((yl[1] - ya[1]) ** 2, tg) / max(float(np.trapezoid(ya[1] ** 2, tg)), 1e-30)))
        peak_lrn = _exact_peak_v(sl.sol, dur)
        pk_err = 100.0 * abs(peak_lrn - peak_ana) / max(peak_ana, 1e-12)
        za = upward_zero_crossings(tg, ya[0])
        zl = upward_zero_crossings(tg, yl[0])
        per_a = float(np.median(np.diff(za))) if len(za) >= 2 else dur / 2.0
        per_l = float(np.median(np.diff(zl))) if len(zl) >= 2 else None
        per_err = (100.0 * abs(per_l - per_a) / per_a) if per_l is not None else None
        # Artificial equilibrium check near end state
        y_end = sl.y[:, -1]
        eq_sol = root(lambda y: lrhs(0.0, y), y_end)
        eq_found = bool(eq_sol.success and np.linalg.norm(eq_sol.fun) < 1e-6 and float(np.max(np.abs(eq_sol.x))) > 0.2)
        # Radau vs BDF agreement
        rb_agree = trapz_rel_l2(tg, sl.sol(tg), sl_bdf.sol(tg)) if sl_bdf is not None else None
        ro_out.update({
            "two_cycle_rel_l2": rel_l2, "x_rel_l2": x_l2, "v_rel_l2": v_l2,
            "peak_v_ana": peak_ana, "peak_v_lrn": peak_lrn, "peak_vel_err_pct": pk_err,
            "period_ana": per_a, "period_lrn": per_l, "period_err_pct": per_err,
            "n_upward_zc_ref": int(len(za)), "n_upward_zc_lrn": int(len(zl)),
            "radau_vs_bdf_rel_l2": rb_agree,
            "y_end": y_end.tolist(), "f_end_norm": float(np.linalg.norm(lrhs(0.0, y_end))),
            "artificial_eq_found": eq_found,
            "artificial_eq_state": eq_sol.x.tolist() if eq_found else None,
            "artificial_eq_eig_real": [float(np.real(e)) for e in np.linalg.eigvals(ljac(0.0, eq_sol.x))] if eq_found else None,
        })
        if out_traj is not None:
            tp = np.linspace(0.0, dur, 1200, dtype=np.float64)
            np.savez_compressed(out_traj, t=tp, ya=sa.sol(tp), yl=sl.sol(tp))

    # 3. Stiffness diagnostics on common exploratory test states
    ja = [vdp.jacobian(0.0, xi) for xi in tx_e]
    jl = [ljac(0.0, xi) for xi in tx_e]
    sa_s = jacobian_spectral_stats(ja)
    sl_s = jacobian_spectral_stats(jl)
    jfrob = [float(np.linalg.norm(j2 - j1) / max(float(np.linalg.norm(j1)), 1e-12)) for j1, j2 in zip(ja, jl)]
    rho_ratio = sl_s["rho_max"] / max(sa_s["rho_max"], 1e-12)

    deriv_pass = dm_all["r2_x"] >= 0.99 and dm_all["r2_v"] >= 0.99
    traj_pass = (
        ro_out["status"] == "CONVERGED"
        and ro_out.get("two_cycle_rel_l2") is not None and ro_out["two_cycle_rel_l2"] <= 0.05
        and ro_out.get("period_err_pct") is not None and ro_out["period_err_pct"] <= 2.0
        and ro_out.get("peak_vel_err_pct") is not None and ro_out["peak_vel_err_pct"] <= 5.0
    )
    return {
        "arm": arm, "mu": mu, "ckpt": str(ckpt),
        "deriv_all": dm_all, "deriv_slow": dm_slow, "deriv_trans_pos": dm_tp, "deriv_trans_neg": dm_tn,
        "slow_v_rel_l2": slow_v_rel,
        "rollout": ro_out,
        "stiffness": {
            "ana_rho_max": sa_s["rho_max"], "lrn_rho_max": sl_s["rho_max"], "rho_max_ratio": rho_ratio,
            "j_frob_rel_med": float(np.median(jfrob)), "j_frob_rel_p95": float(np.percentile(jfrob, 95)),
            "ana_unstable_frac": sa_s["unstable_fraction"], "lrn_unstable_frac": sl_s["unstable_fraction"],
        },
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
    parser.add_argument("--p2-dir", type=Path, default=DEFAULT_P2_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "arm_A_frozen": [10, 50, 100],
            "arm_B_train": [50, 100],
            "arm_C_train": [10, 50, 100],
            "total_new_models": 5,
        }, indent=2))
        return 0

    if not args.execute or os.environ.get("CONFIRM_EXP5B_PHASE2C") != "1":
        print("BLOCKED: pass --execute with CONFIRM_EXP5B_PHASE2C=1.")
        return 2

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.output_dir or (ROOT / "runs" / "exp5b_phase2c_ablation" / f"{ts}_abc_5model")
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
    p2 = json.loads((args.p2_dir / "phase2_summary.json").read_text(encoding="utf-8"))

    # Train EXACTLY 5 new models (Arm B: 2, Arm C: 3)
    plan = [
        ("B", 50, "global_std_mse", 5000),
        ("B", 100, "global_std_mse", 5000),
        ("C", 10, "region_rms_norm_mse", 2000),
        ("C", 50, "region_rms_norm_mse", 2000),
        ("C", 100, "region_rms_norm_mse", 2000),
    ]
    train_results: dict[str, Any] = {}
    eval_results: dict[str, Any] = {}

    # Evaluate frozen Arm A baseline on identical unified harness (NO retraining)
    for mu in (10, 50, 100):
        dur = float(p1["by_mu"][str(mu)]["two_cycle_duration"])
        ds = args.p1_dir / f"vdp_mu{mu}_dataset.npz"
        ckpt_a = args.p2_dir / f"mu_{mu}" / f"vdp_mu{mu}_w64_best.pt"
        ev = evaluate_model("A", mu, ckpt_a, ds, dur, out_dir / "trajs" / f"A_mu{mu}.npz")
        eval_results[f"A_{mu}"] = ev
        print(f"[EVAL A mu={mu:3d}] slow_v_rel={100*ev['slow_v_rel_l2']:5.2f}% L2={ev['rollout'].get('two_cycle_rel_l2')} pk%={ev['rollout'].get('peak_vel_err_pct')} eq={ev['rollout'].get('artificial_eq_found')}")

    # Train and evaluate the 5 new models
    for arm, mu, lmode, max_ep in plan:
        ds = args.p1_dir / f"vdp_mu{mu}_dataset.npz"
        dur = float(p1["by_mu"][str(mu)]["two_cycle_duration"])
        init_sha = p2["models"][str(mu)]["training"]["init_weights_sha256"]
        print(f"\n[TRAIN {arm} mu={mu:3d}] loss={lmode} max_ep={max_ep} ...")
        tr = run_train_watchdog(arm, mu, lmode, max_ep, init_sha, ds, out_dir, timeout_sec=600.0)
        train_results[f"{arm}_{mu}"] = tr
        if tr["status"] != "SUCCESS":
            print(f"  [FAILED] {tr['reason']}")
            continue
        print(f"  [DONE] best_ep={tr['best_epoch']}/{tr['stop_epoch']} best_val={tr['best_val_loss_global_std']:.3e} dur={tr['train_duration_sec']:.1f}s")
        ev = evaluate_model(arm, mu, Path(tr["best_ckpt"]), ds, dur, out_dir / "trajs" / f"{arm}_mu{mu}.npz")
        eval_results[f"{arm}_{mu}"] = ev
        print(f"  [EVAL {arm} mu={mu:3d}] slow_v_rel={100*ev['slow_v_rel_l2']:5.2f}% L2={ev['rollout'].get('two_cycle_rel_l2')} per%={ev['rollout'].get('period_err_pct')} pk%={ev['rollout'].get('peak_vel_err_pct')} ADMIT={ev['admission']['FUTURE_BENCHMARK_ELIGIBILITY']}")

    summary = {
        "schema_version": "exp5b_phase2c_results_v1",
        "created_utc": ts,
        "protocol_file": str(args.protocol),
        "protocol_sha256": proto_sha,
        "new_models_trained": len([v for v in train_results.values() if v.get("status") == "SUCCESS"]),
        "training": train_results,
        "evaluations": eval_results,
    }
    sp = out_dir / "phase2c_summary.json"
    write_strict_json(sp, summary)
    csv_rows = []
    for k, ev in eval_results.items():
        ro = ev["rollout"]
        st = ev["stiffness"]
        csv_rows.append({
            "key": k, "arm": ev["arm"], "mu": ev["mu"],
            "test_r2_x": ev["deriv_all"]["r2_x"], "test_r2_v": ev["deriv_all"]["r2_v"],
            "slow_v_rel_l2": ev["slow_v_rel_l2"],
            "rollout_status": ro["status"], "two_cycle_rel_l2": ro.get("two_cycle_rel_l2"),
            "period_err_pct": ro.get("period_err_pct"), "peak_vel_err_pct": ro.get("peak_vel_err_pct"),
            "n_upward_zc_lrn": ro.get("n_upward_zc_lrn"),
            "artificial_eq_found": ro.get("artificial_eq_found"),
            "rho_max_ratio": st["rho_max_ratio"], "j_frob_rel_med": st["j_frob_rel_med"],
            "ADMIT": ev["admission"]["FUTURE_BENCHMARK_ELIGIBILITY"],
        })
    cp = out_dir / "phase2c_summary.csv"
    with cp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(safe_json_val(csv_rows))
    (out_dir / "checksums.sha256").write_text(
        f"{sha256_file(sp)}  phase2c_summary.json\n{sha256_file(cp)}  phase2c_summary.csv\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"\n[COMPLETE] Phase 2C results saved to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
