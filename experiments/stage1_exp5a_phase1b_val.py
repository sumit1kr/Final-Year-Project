"""Experiment 5A Phase 1B: Untimed Reference Validation, Time-Shift Equivalence,
BDF Failure Investigation & Independent Cross-Checks ONLY.

Reads Phase 1 evidence strictly read-only. Never modifies Phase 1.
No timed benchmarks, warmups, pilot runs, training, commits, pushes, or merges.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.integrate import solve_ivp

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.systems import VanDerPol

P1_DIR = ROOT_DIR / "runs" / "exp5a_phase1" / "20261230T072634Z_exp5a_phase1"
MU_VALUES = (1, 2, 5, 10, 25, 50, 100)
REF_RTOL, REF_ATOL = 1e-12, 1e-14
TIGHT_RTOL, TIGHT_ATOL = 5e-14, 1e-14
ACCEPT_REL_L2 = 1e-9
BDF_TOL_SWEEP = ((1e-12, 1e-14), (1e-11, 1e-13), (1e-10, 1e-12), (1e-9, 1e-11), (1e-7, 1e-9), (1e-5, 1e-7))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def err_metrics(y_a: np.ndarray, y_b: np.ndarray) -> dict[str, Any]:
    diff = y_a - y_b
    nb = float(np.linalg.norm(y_b))
    rel_l2 = float(np.linalg.norm(diff) / nb) if nb > 0 else float(np.linalg.norm(diff))
    comp = [
        float(np.linalg.norm(diff[c]) / float(np.linalg.norm(y_b[c])))
        if float(np.linalg.norm(y_b[c])) > 0 else float(np.linalg.norm(diff[c]))
        for c in range(y_b.shape[0])
    ]
    return {
        "rel_l2": rel_l2,
        "component_rel_l2": comp,
        "max_abs_diff": float(np.max(np.abs(diff))),
        "endpoint_abs_diff": [float(abs(diff[0, -1])), float(abs(diff[1, -1]))],
    }


def make_ev(direction: float):
    def ev(t: float, y: np.ndarray) -> float:
        return float(y[0])
    ev.direction = direction
    ev.terminal = False
    return ev


def main() -> int:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_exp5a_phase1b"
    out_dir = ROOT_DIR / "runs" / "exp5a_phase1b" / run_id
    pdir = out_dir / "plots"
    pdir.mkdir(parents=True, exist_ok=True)

    p1_proto = json.loads((P1_DIR / "frozen_phase1_protocol.json").read_text(encoding="utf-8"))
    p1_sum = json.loads((P1_DIR / "phase1_summary.json").read_text(encoding="utf-8"))

    results: dict[str, Any] = {
        "run_id": run_id,
        "source_phase1_dir": P1_DIR.relative_to(ROOT_DIR).as_posix(),
        "source_phase1_summary_sha256": sha256_file(P1_DIR / "phase1_summary.json"),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "cases_14": [],
        "time_shift_5aii": {},
        "bdf_failure_investigation": {},
        "dop853_crosscheck": {},
        "error_concentration": {},
    }

    shift_plot_data = {}
    err_conc_data = {}
    bdf_fail_plot_data = {}

    for mu in MU_VALUES:
        print(f"[Phase 1B] mu={mu} ...")
        vdp = VanDerPol(mu=float(mu))
        rec = p1_sum["by_mu"][str(mu)]
        cyc = rec["cycle_discovery"]
        t_start = float(cyc["cycle_t_start"])
        t_end = float(cyc["cycle_t_end"])
        dur = t_end - t_start
        y0_cyc = np.asarray(cyc["y0_cycle"], dtype=np.float64)

        # 1. Original 14-case audit
        for st_key, st_label in (("study_5ai", "5A-I"), ("study_5aii", "5A-II")):
            r_ref = rec[st_key]["reference"]
            results["cases_14"].append({
                "study": st_label,
                "mu": mu,
                "original_accepted": bool(r_ref["accepted"]),
                "tight_self_conv_ok": bool(r_ref["tight_self_convergence_ok"]),
                "bdf_cross_check_ok": bool(r_ref["bdf_cross_check_ok"]),
                "radau_vs_bdf_rel_l2": r_ref["radau_vs_bdf"].get("rel_l2"),
                "radau_vs_tight_rel_l2": r_ref["radau_vs_radau_tight"].get("rel_l2"),
                "radau_vs_lsoda_rel_l2": r_ref["radau_vs_lsoda"].get("rel_l2"),
            })

        # 2. Autonomous time-shift equivalence for 5A-II: [t_start, t_end] vs [0, dur]
        t_orig = np.linspace(t_start, t_end, 300, dtype=np.float64)
        t_shift = np.linspace(0.0, dur, 300, dtype=np.float64)
        s_orig = solve_ivp(vdp.rhs, (t_start, t_end), y0_cyc, method="Radau", jac=vdp.jacobian, t_eval=t_orig, rtol=REF_RTOL, atol=REF_ATOL)
        s_shift = solve_ivp(vdp.rhs, (0.0, dur), y0_cyc, method="Radau", jac=vdp.jacobian, t_eval=t_shift, rtol=REF_RTOL, atol=REF_ATOL)
        m_shift = err_metrics(s_shift.y, s_orig.y)

        # Zero-crossing timing difference (rising)
        e_orig = solve_ivp(vdp.rhs, (t_start, t_end), y0_cyc, method="Radau", jac=vdp.jacobian, rtol=REF_RTOL, atol=REF_ATOL, events=[make_ev(1.0)])
        e_shift = solve_ivp(vdp.rhs, (0.0, dur), y0_cyc, method="Radau", jac=vdp.jacobian, rtol=REF_RTOL, atol=REF_ATOL, events=[make_ev(1.0)])
        cx_diff = None
        if len(e_orig.t_events[0]) == len(e_shift.t_events[0]) and len(e_orig.t_events[0]) > 0:
            cx_diff = float(np.max(np.abs((e_orig.t_events[0] - t_start) - e_shift.t_events[0])))

        # Top-5% rapid transition diff
        thr = float(np.percentile(np.abs(s_orig.y[1]), 95))
        msk = np.abs(s_orig.y[1]) >= thr
        rt_diff = float(np.linalg.norm(s_shift.y[:, msk] - s_orig.y[:, msk]) / max(np.linalg.norm(s_orig.y[:, msk]), 1e-12))

        results["time_shift_5aii"][str(mu)] = {
            **m_shift,
            "max_rising_crossing_diff": cx_diff,
            "rapid_transition_top5pct_rel_l2": rt_diff,
            "orig_t_span": [t_start, t_end],
            "shifted_t_span": [0.0, dur],
        }
        if mu in (1, 10, 50, 100):
            shift_plot_data[mu] = {"t": t_shift, "diff": np.abs(s_shift.y - s_orig.y)}

        # 3. Error concentration around fast transitions (5A-II Radau vs Radau-tight, plus BDF where it succeeds)
        s_shift_tight = solve_ivp(vdp.rhs, (0.0, dur), y0_cyc, method="Radau", jac=vdp.jacobian, t_eval=t_shift, rtol=TIGHT_RTOL, atol=TIGHT_ATOL)
        s_shift_bdf = solve_ivp(vdp.rhs, (0.0, dur), y0_cyc, method="BDF", jac=vdp.jacobian, t_eval=t_shift, rtol=REF_RTOL, atol=REF_ATOL)
        pt_err = np.linalg.norm(s_shift_tight.y - s_shift.y, axis=0)
        results["error_concentration"][str(mu)] = {
            "shifted_radau_vs_tight_rel_l2": err_metrics(s_shift_tight.y, s_shift.y)["rel_l2"],
            "shifted_radau_vs_bdf_status": "SUCCESS" if s_shift_bdf.success else "FAILED",
            "shifted_radau_vs_bdf_rel_l2": err_metrics(s_shift_bdf.y, s_shift.y)["rel_l2"] if s_shift_bdf.success else None,
            "shifted_bdf_message": str(s_shift_bdf.message),
            "peak_err_location_t": float(t_shift[int(np.argmax(pt_err))]),
            "peak_y2_location_t": float(t_shift[int(np.argmax(np.abs(s_shift.y[1])))]),
        }
        if mu in (25, 50, 100):
            err_conc_data[mu] = {"t": t_shift, "y2": np.abs(s_shift.y[1]), "err": pt_err}

        # 4. BDF failure investigation & tolerance sweep for mu = 50, 100
        if mu in (50, 100):
            diag_cases = {}
            for label, span in (("original_interval", (t_start, t_end)), ("shifted_interval", (0.0, dur))):
                sweep = []
                for rtol, atol in BDF_TOL_SWEEP:
                    sb = solve_ivp(vdp.rhs, span, y0_cyc, method="BDF", jac=vdp.jacobian, rtol=rtol, atol=atol)
                    entry: dict[str, Any] = {
                        "rtol": rtol, "atol": atol, "success": bool(sb.success),
                        "message": str(sb.message), "nfev": int(sb.nfev), "njev": int(sb.njev), "nlu": int(sb.nlu),
                    }
                    if not sb.success and len(sb.t) > 0:
                        tf = float(sb.t[-1])
                        yf = sb.y[:, -1]
                        dt_last = float(sb.t[-1] - sb.t[-2]) if len(sb.t) >= 2 else None
                        entry.update({
                            "failure_t": tf,
                            "spacing_at_failure_t": float(np.spacing(tf)),
                            "last_successful_dt": dt_last,
                            "state_at_failure": [float(yf[0]), float(yf[1])],
                            "rhs_at_failure": [float(x) for x in vdp.rhs(tf, yf)],
                            "rel_y2_to_peak": float(abs(yf[1]) / max(float(np.max(np.abs(s_shift.y[1]))), 1e-12)),
                        })
                        if label == "original_interval" and rtol == REF_RTOL:
                            bdf_fail_plot_data[mu] = {"t": t_orig - t_start, "y1": s_orig.y[0], "y2": s_orig.y[1], "t_fail_rel": tf - t_start, "y_fail": yf}
                    elif sb.success:
                        t_chk = np.linspace(span[0], span[1], 300, dtype=np.float64)
                        sb_eval = solve_ivp(vdp.rhs, span, y0_cyc, method="BDF", jac=vdp.jacobian, t_eval=t_chk, rtol=rtol, atol=atol)
                        ref_y = s_orig.y if label == "original_interval" else s_shift.y
                        if sb_eval.success and sb_eval.y.shape == ref_y.shape:
                            entry["rel_l2_vs_radau_ref"] = err_metrics(sb_eval.y, ref_y)["rel_l2"]
                    sweep.append(entry)
                diag_cases[label] = sweep
            results["bdf_failure_investigation"][str(mu)] = diag_cases

        # 5. Independent DOP853 cross-check on feasible mu (1, 2, 5, 10, 25)
        if mu <= 25:
            s_d8 = solve_ivp(vdp.rhs, (0.0, dur), y0_cyc, method="DOP853", t_eval=t_shift, rtol=REF_RTOL, atol=REF_ATOL)
            results["dop853_crosscheck"][str(mu)] = {
                "success": bool(s_d8.success),
                "nfev": int(s_d8.nfev),
                "rel_l2_vs_radau": err_metrics(s_d8.y, s_shift.y)["rel_l2"] if s_d8.success else None,
                "max_abs_diff_vs_radau": err_metrics(s_d8.y, s_shift.y)["max_abs_diff"] if s_d8.success else None,
            }

        print(f"  shift_rel_l2={m_shift['rel_l2']:.2e} | shifted_bdf={results['error_concentration'][str(mu)]['shifted_radau_vs_bdf_status']} ({results['error_concentration'][str(mu)]['shifted_radau_vs_bdf_rel_l2']})")

    # Save JSON
    (out_dir / "phase1b_validation.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Generate 4 clear plots
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 180, "font.size": 9.3, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})

    # Plot 1: Original vs shifted pointwise |diff|
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    for mu, d in shift_plot_data.items():
        ax.plot(d["t"] / d["t"][-1], np.linalg.norm(d["diff"], axis=0) + 1e-18, lw=1.5, label=f"μ={mu}")
    ax.set_yscale("log")
    ax.set_xlabel("Normalized cycle fraction (0 to 1 = 2 complete cycles)")
    ax.set_ylabel("||y_shifted − y_orig||₂ (log scale)")
    ax.set_title("Autonomous Time-Shift Equivalence (5A-II: [0, dur] vs [t_start, t_end])")
    ax.legend(frameon=True, ncol=4)
    fig.tight_layout(); fig.savefig(pdir / "01_original_vs_shifted.png", facecolor="white"); plt.close(fig)

    # Plot 2: Reference disagreement vs mu
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), sharey=True)
    for ax, st, title in zip(axes, ("5A-I", "5A-II"), ("5A-I Fixed [0, 30]", "5A-II Comparable Cycles")):
        sub = [c for c in results["cases_14"] if c["study"] == st]
        ms = [c["mu"] for c in sub]
        rb_x = [c["mu"] for c in sub if c["radau_vs_bdf_rel_l2"] is not None]
        rb_y = [c["radau_vs_bdf_rel_l2"] for c in sub if c["radau_vs_bdf_rel_l2"] is not None]
        rt_y = [c["radau_vs_tight_rel_l2"] for c in sub]
        ax.plot(rb_x, rb_y, "o-", lw=1.8, label="Radau vs BDF (orig)")
        ax.plot(ms, rt_y, "^--", lw=1.6, label="Radau vs Radau-tight")
        ax.axhline(ACCEPT_REL_L2, color="#b54322", ls=":", lw=1.3, label="Original target 1e-9")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(ms, [str(m) for m in ms])
        ax.set_xlabel("μ (log scale)"); ax.set_title(title); ax.legend(fontsize=8, frameon=True)
    axes[0].set_ylabel("Relative L2 disagreement")
    fig.suptitle("Phase 1B Reference Disagreement Across All 14 Cases", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(pdir / "02_reference_disagreement_vs_mu.png", facecolor="white"); plt.close(fig)

    # Plot 3: BDF failure locations
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    for ax, mu in zip(axes, (50, 100)):
        d = bdf_fail_plot_data.get(mu)
        if d:
            ax.plot(d["t"], d["y2"], color="#265ba5", lw=1.3, label="Radau y2 reference")
            ax.axvline(d["t_fail_rel"], color="#b54322", ls="--", lw=1.6, label=f"BDF fail @ Δt={d['t_fail_rel']:.2f}")
            ax.scatter([d["t_fail_rel"]], [d["y_fail"][1]], color="#b54322", s=60, zorder=5)
        ax.set_title(f"μ = {mu}: BDF (1e-12/1e-14) Failure Location")
        ax.set_xlabel("Relative time t − t_start"); ax.set_ylabel("Velocity y2"); ax.legend(fontsize=8, frameon=True)
    fig.suptitle("BDF Step-Size Underflow Locations Relative to Rapid Transitions", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(pdir / "03_bdf_failure_locations.png", facecolor="white"); plt.close(fig)

    # Plot 4: Error concentration around fast transitions
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1))
    for ax, mu in zip(axes, (25, 50, 100)):
        d = err_conc_data[mu]
        ax2 = ax.twinx()
        ax.plot(d["t"], d["y2"], color="#8aa0b4", lw=1.1, label="|y2|")
        ax2.plot(d["t"], d["err"] + 1e-18, color="#b54322", lw=1.3, label="||Radau−tight||₂")
        ax2.set_yscale("log")
        ax.set_title(f"μ = {mu}"); ax.set_xlabel("Shifted time t"); ax.set_ylabel("|y2|", color="#526577")
        ax2.set_ylabel("Pointwise diff", color="#b54322")
    fig.suptitle("Error Concentration Coincides With Rapid-Transition Spikes (5A-II)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(pdir / "04_error_concentration_transitions.png", facecolor="white"); plt.close(fig)

    # Checksums
    csums = [f"{sha256_file(p)}  {p.relative_to(out_dir).as_posix()}" for p in sorted(out_dir.rglob("*")) if p.is_file() and p.name != "checksums.sha256"]
    (out_dir / "checksums.sha256").write_text("\n".join(csums) + "\n", encoding="utf-8")
    print(f"\n[DONE] Phase 1B saved to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
