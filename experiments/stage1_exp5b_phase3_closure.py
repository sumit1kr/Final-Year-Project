"""Experiment 5B Phase 3: Untimed Closure (Augmented Energy State, Decomposition & Confirmatory ICs).

Uses the sanitized public architecture manifest (frozen_e3_architecture_manifest_public.json)
and published Exp 5B evidence defaults with explicit CLI overrides.
ZERO training, ZERO optimizer updates, ZERO timing benchmarks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.systems import VanDerPol
from experiments.stage1_exp5b_phase2_train import (
    build_transition_grid,
    jacobian_spectral_stats,
    r2_score_np,
    set_single_thread,
    sha256_file,
    trapz_rel_l2,
    write_strict_json,
)
from experiments.stage1_exp5b_phase2g_e3 import (
    build_e3_model,
    e3_jacobian_ad,
    e3_rhs_np,
    g1d_np,
)

MANIFEST = ROOT / "experiments" / "logs" / "exp5b" / "phase3" / "frozen_e3_architecture_manifest_public.json"
ORIG_MANIFEST_SIDECAR = ROOT / "experiments" / "logs" / "exp5b" / "phase3" / "frozen_e3_architecture_manifest.json.sha256"
EXPECTED_ORIG_MANIFEST_SHA = "c9ac0991ec23b0df8b2b30564b1610b454dd5bfa83b37e6b448c27fc0254ce90"
P1_DIR = ROOT / "experiments" / "logs" / "exp5b" / "phase1"
P2G_DIR = ROOT / "experiments" / "logs" / "exp5b" / "phase2g"
CKPT_DIR = P2G_DIR / "checkpoints"


def resolve_ckpt(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (ROOT / p).resolve()


def _exact_events(rhs_fn, jac_fn, y0, t_end, rtol=1e-10, atol=1e-12):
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


def augmented_energy_integrals(mu: int, T: float, model=None, xm=None, xs=None, cs=None) -> dict[str, float]:
    """Integrate augmented 4-state ODE [x, v, E_inj, E_dis] so energy identity is adaptive-solver accurate."""
    vdp = VanDerPol(mu=float(mu))
    def rhs4(t, s):
        x, v = float(s[0]), float(s[1])
        if model is None:
            g = float(mu) * (1.0 - x * x)
        else:
            g = float(g1d_np(model, x, xm, xs, cs))
        dE = g * v * v
        return np.array([v, -x + v * g, max(dE, 0.0), min(dE, 0.0)], dtype=np.float64)
    s0 = np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float64)
    sol = solve_ivp(rhs4, (0.0, T), s0, method="Radau", rtol=1e-10, atol=1e-12)
    xT, vT, inj, dis = [float(sol.y[i, -1]) for i in range(4)]
    E0 = 0.5 * (2.0 ** 2 + 0.0 ** 2)
    ET = 0.5 * (xT ** 2 + vT ** 2)
    net_int = inj + dis
    dE = ET - E0
    return {
        "injection": inj, "dissipation": dis, "int_dEdt": net_int, "delta_E": dE,
        "abs_identity_residual": abs(net_int - dE),
        "norm_identity_residual": abs(net_int - dE) / max(inj, 1e-12),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exp 5B Phase 3 untimed closure")
    parser.add_argument("--dry-run", action="store_true", help="Verify manifest/inputs without running integrations or writing files")
    parser.add_argument("--execute", action="store_true", help="Execute untimed closure (requires CONFIRM_EXP5B_PHASE3_CLOSURE=1)")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--p1-dir", type=Path, default=P1_DIR)
    parser.add_argument("--p2g-dir", type=Path, default=P2G_DIR)
    parser.add_argument("--ckpt-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    manifest_path = args.manifest.resolve()
    p1_dir = args.p1_dir.resolve()
    p2g_dir = args.p2g_dir.resolve()
    if args.ckpt_dir is not None:
        ckpt_dir = args.ckpt_dir.resolve()
        if not ckpt_dir.is_dir():
            raise FileNotFoundError(f"Explicitly supplied checkpoint directory does not exist: {ckpt_dir}")
    else:
        ckpt_dir = (p2g_dir / "checkpoints").resolve()
        if not ckpt_dir.is_dir():
            raise FileNotFoundError(f"Default checkpoint directory does not exist: {ckpt_dir}")

    for summary_p in (p1_dir / "phase1_dataset_summary.json", p2g_dir / "phase2g_summary.json"):
        if not summary_p.is_file():
            raise FileNotFoundError(f"Missing required input summary: {summary_p}")
    for mu_s in ("10", "50", "100"):
        ds_p = p1_dir / f"vdp_mu{mu_s}_dataset.npz"
        if not ds_p.is_file():
            raise FileNotFoundError(f"Missing required dataset: {ds_p}")

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    m_sha = sha256_file(manifest_path)
    orig_sha = None
    if ORIG_MANIFEST_SIDECAR.is_file():
        orig_sha = ORIG_MANIFEST_SIDECAR.read_text(encoding="utf-8").split()[0].strip().lower()
        if orig_sha != EXPECTED_ORIG_MANIFEST_SHA:
            raise AssertionError(f"Original manifest provenance SHA mismatch: {orig_sha}")
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    ckpts_verified: dict[str, str] = {}
    for mu_s in ("10", "50", "100"):
        ck = ckpt_dir / f"vdp_mu{mu_s}_E3_best.pt"
        if not ck.is_file():
            raise FileNotFoundError(f"Missing checkpoint {ck} in {ckpt_dir} (no fallback to historical paths)")
        if sha256_file(ck) != man["checkpoints"][mu_s]["sha256"].lower():
            raise AssertionError(f"E3 checkpoint SHA mismatch for mu={mu_s}: {ck}")
        ckpts_verified[mu_s] = str(ck)

    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "manifest_path": str(manifest_path),
            "manifest_sha256": m_sha,
            "original_manifest_sha256_provenance": orig_sha,
            "p1_dir": str(p1_dir),
            "p2g_dir": str(p2g_dir),
            "ckpt_dir": str(ckpt_dir),
            "checkpoints_verified": ckpts_verified,
            "integrations_executed": 0,
            "files_written": 0,
        }, indent=2))
        return 0

    if not args.execute or os.environ.get("CONFIRM_EXP5B_PHASE3_CLOSURE") != "1":
        print("BLOCKED: pass --execute with CONFIRM_EXP5B_PHASE3_CLOSURE=1.")
        return 2

    set_single_thread()
    p1 = json.loads((p1_dir / "phase1_dataset_summary.json").read_text(encoding="utf-8"))
    p2g = json.loads((p2g_dir / "phase2g_summary.json").read_text(encoding="utf-8"))

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.output_dir or (ROOT / "runs" / "exp5b_phase3_closure" / f"{ts}_closure")
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"BLOCKED: non-empty output dir: {out_dir}")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {}
    for mu in (10, 50, 100):
        print(f"\n=== [PHASE 3 CLOSURE mu={mu}] ===")
        vdp = VanDerPol(mu=float(mu))
        T_ref = float(p1["by_mu"][str(mu)]["period_est"])
        dur_2 = 2.0 * T_ref
        tr = p2g["e3_training"][f"E3_{mu}"]
        xm, xs, cs = tr["x_mean"], tr["x_std"], tr["c_scale"]
        model = build_e3_model(seed=42, dtype=torch.float64)
        model.load_state_dict(torch.load(ckpts_verified[str(mu)], map_location="cpu", weights_only=True))
        model.eval()
        def lrhs(t, y): return e3_rhs_np(model, y, xm, xs, cs)
        def ljac(t, y): return e3_jacobian_ad(model, y, xm, xs, cs)

        # PART 2: Augmented energy ODE cross-check (adaptive solver!)
        e_ana = augmented_energy_integrals(mu, T_ref)
        e_lrn = augmented_energy_integrals(mu, float(p2g["evaluations"][f"E3_{mu}"]["period_lrn"]), model, xm, xs, cs)
        inj_err_pct = 100.0 * abs(e_lrn["injection"] - e_ana["injection"]) / max(e_ana["injection"], 1e-12)
        print(f"  ENERGY (augmented ODE): ana_inj={e_ana['injection']:.2f} (res={e_ana['norm_identity_residual']:.2e}) | lrn_inj={e_lrn['injection']:.2f} (res={e_lrn['norm_identity_residual']:.2e}) | err={inj_err_pct:.2f}%")

        # PART 3: Phase-aligned & period-normalized combined/x/v decomposition + self-conv
        y0 = np.array([2.0, 0.0], dtype=np.float64)
        sa2, _ = _exact_events(vdp.rhs, vdp.jacobian, y0, dur_2, 1e-12, 1e-14)
        sl2, _ = _exact_events(lrhs, ljac, y0, dur_2, 1e-10, 1e-12)
        sl2_9, _ = _exact_events(lrhs, ljac, y0, dur_2, 1e-9, 1e-11)
        per_l = float(p2g["evaluations"][f"E3_{mu}"]["period_lrn"])
        sc = per_l / T_ref
        tg = build_transition_grid(dur_2, sa2.sol, sl2.sol, float(mu), level=4)
        self_conv = trapz_rel_l2(tg, sl2_9.sol(tg), sl2.sol(tg))
        t_pn = min(dur_2, dur_2 / sc)
        tg_pn = build_transition_grid(t_pn, sa2.sol, lambda t: sl2.sol(t * sc), float(mu), level=4)
        ya_p, yl_p = sa2.sol(tg_pn), sl2.sol(tg_pn * sc)
        pn_comb = trapz_rel_l2(tg_pn, yl_p, ya_p)
        pn_x = float(math.sqrt(np.trapezoid((yl_p[0] - ya_p[0]) ** 2, tg_pn) / float(np.trapezoid(ya_p[0] ** 2, tg_pn))))
        pn_v = float(math.sqrt(np.trapezoid((yl_p[1] - ya_p[1]) ** 2, tg_pn) / float(np.trapezoid(ya_p[1] ** 2, tg_pn))))
        print(f"  DECOMP: pnorm_comb={pn_comb:.4f} (x={pn_x:.4f}, v={pn_v:.4f}) | self_conv(1e-9 vs 1e-10)={self_conv:.2e}")

        # PART 4: Independent SEALED confirmatory IC evaluation ([2.25,-0.15] & [-2.20,0.15])
        conf = {}
        for ic in man["sealed_confirmatory_ics"]:
            ic_arr = np.array(ic, dtype=np.float64)
            ic_k = f"ic_{ic[0]}_{ic[1]}"
            sa_c, ta_up = _exact_events(vdp.rhs, vdp.jacobian, ic_arr, dur_2, 1e-11, 1e-13)
            sl_c, tl_up = _exact_events(lrhs, ljac, ic_arr, dur_2, 1e-9, 1e-11)
            tg_c = build_transition_grid(dur_2, sa_c.sol, sl_c.sol, float(mu), level=4)
            u_l2_c = trapz_rel_l2(tg_c, sl_c.sol(tg_c), sa_c.sol(tg_c))
            x_l2_c = float(math.sqrt(np.trapezoid((sl_c.sol(tg_c)[0] - sa_c.sol(tg_c)[0]) ** 2, tg_c) / float(np.trapezoid(sa_c.sol(tg_c)[0] ** 2, tg_c))))
            pk_a_c, pk_l_c = _exact_peak_v(sa_c.sol, dur_2), _exact_peak_v(sl_c.sol, dur_2)
            pk_err_c = 100.0 * abs(pk_l_c - pk_a_c) / max(pk_a_c, 1e-12)
            # Derivative R2 & Jacobian error along confirmatory reference trajectory
            yc_pts = sa_c.sol(np.linspace(0.0, dur_2, 400)).T
            fa_pts = np.array([vdp.rhs(0.0, y) for y in yc_pts])
            fl_pts = e3_rhs_np(model, yc_pts, xm, xs, cs)
            a_r2_c = r2_score_np(fa_pts[:, 1], fl_pts[:, 1])
            jf_c = [float(np.linalg.norm(ljac(0.0, y) - vdp.jacobian(0.0, y)) / max(float(np.linalg.norm(vdp.jacobian(0.0, y))), 1e-12)) for y in yc_pts[::4]]
            sa_sp = jacobian_spectral_stats([vdp.jacobian(0.0, y) for y in yc_pts[::4]])
            sl_sp = jacobian_spectral_stats([ljac(0.0, y) for y in yc_pts[::4]])
            conf[ic_k] = {
                "y0": ic, "unaligned_2cyc_l2": u_l2_c, "x_rel_l2": x_l2_c,
                "peak_v_err_pct": pk_err_c, "accel_r2_along_ref": a_r2_c,
                "j_frob_rel_med": float(np.median(jf_c)),
                "rho_max_ratio": sl_sp["rho_max"] / max(sa_sp["rho_max"], 1e-12),
                "n_up_zc_lrn": int(len(tl_up)), "n_up_zc_ref": int(len(ta_up)),
                "STRICT_PHYSICAL_FIDELITY": "FAILED" if u_l2_c > 0.05 else "PASS",
            }
            print(f"  CONFIRMATORY {ic}: uL2={u_l2_c:.4f} xL2={x_l2_c:.4f} pk_err={pk_err_c:.2f}% a_R2={a_r2_c:.5f} J_med={100*np.median(jf_c):.2f}% rho_r={sl_sp['rho_max']/sa_sp['rho_max']:.3f}x")

        results[str(mu)] = {
            "STRICT_PHYSICAL_FIDELITY": "FAILED",
            "DIAGNOSTIC_COMPUTATIONAL_STUDY": "CANDIDATE",
            "augmented_energy_ana": e_ana, "augmented_energy_lrn": e_lrn,
            "energy_injection_rel_err_pct": inj_err_pct,
            "decomp": {"pnorm_comb": pn_comb, "pnorm_x": pn_x, "pnorm_v": pn_v, "self_conv_1e9_vs_1e10": self_conv},
            "confirmatory_evals": conf,
        }

    sp = out_dir / "phase3_closure_summary.json"
    write_strict_json(sp, {"schema_version": "exp5b_phase3_closure_v1", "manifest_sha256": m_sha, "by_mu": results})
    (out_dir / "checksums.sha256").write_text(f"{sha256_file(sp)}  phase3_closure_summary.json\n", encoding="utf-8", newline="\n")
    print(f"\n[COMPLETE] Phase 3 closure saved to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
