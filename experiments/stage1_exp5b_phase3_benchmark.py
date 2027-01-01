"""Experiment 5B Phase 3: Portable Computational Stiffness Benchmark Runner (Protocol & Dry-Run Ready).

NOT executed in Phase 3 (only --dry-run and synthetic tests are authorized).
Full matrix:
  mu in [10, 50, 100] x {analytical, E3} x {RK45, DOP853, Radau_AD, Radau_FD, BDF_AD, BDF_FD}
  x {primary: 1e-5/1e-7, secondary: 1e-7/1e-9} x {fixed_30: [0,30], two_cycle: [0, 2*T_ref]}
  = 144 configurations x (20 warmups + 15 measured) = 5,040 planned solves.

Minimal feasibility pilot (staged separately):
  mu=10, 100 x {analytical, E3} x {DOP853, Radau_AD, BDF_AD} x {1e-5/1e-7} x {two_cycle}
  = 12 configurations x (5 warmups + 5 measured) = 120 planned solves.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import queue as queue_mod
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.stage1_exp5b_phase2g_e3 import DampingMLP1D, e3_jacobian_ad, g1d_np

DEFAULT_MANIFEST = ROOT / "experiments" / "logs" / "exp5b" / "phase3" / "frozen_e3_architecture_manifest_public.json"
DEFAULT_ORIG_MANIFEST_SIDECAR = ROOT / "experiments" / "logs" / "exp5b" / "phase3" / "frozen_e3_architecture_manifest.json.sha256"
EXPECTED_ORIG_MANIFEST_SHA = "c9ac0991ec23b0df8b2b30564b1610b454dd5bfa83b37e6b448c27fc0254ce90"
DEFAULT_ESTIMATORS = ROOT / "experiments" / "logs" / "exp5a" / "phase4_frozen_estimators" / "frozen_phase4_estimators.json"
MUS = (10, 50, 100)
SYSTEMS = ("analytical", "E3")
SOLVERS = ("RK45", "DOP853", "Radau_AD", "Radau_FD", "BDF_AD", "BDF_FD")
TIERS = (("primary", 1e-5, 1e-7), ("secondary", 1e-7, 1e-9))
HORIZONS = ("fixed_30", "two_cycle")
WARMUPS = 20
MEASURED = 15


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_frozen_estimators(path: Path = DEFAULT_ESTIMATORS) -> dict[str, Any]:
    sidecar = path.with_suffix(".sha256")
    actual = sha256_file(path)
    expected = sidecar.read_text(encoding="utf-8").split()[0].strip().lower()
    if actual != expected:
        raise AssertionError(f"Frozen Phase 4 estimator SHA mismatch: {actual} != {expected}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return {"path": str(path), "sha256": actual, "verified": True, "keys": list(data.keys())}


def verify_checkpoint_hash(ckpt_path: Path, expected_sha256: str) -> bool:
    actual = sha256_file(ckpt_path)
    if actual != expected_sha256.lower():
        raise AssertionError(f"Checkpoint SHA mismatch for {ckpt_path.name}: {actual} != {expected_sha256}")
    return True


def resolve_manifest_checkpoint(ckpt_path_str: str, repo_root: Path = ROOT) -> Path:
    """Resolve a manifest checkpoint path against repo_root independently of CWD."""
    p = Path(ckpt_path_str)
    return p if p.is_absolute() else (repo_root / p).resolve()


class InstrumentedE3Counter:
    """Tracks RHS callbacks, state vectors, NN forward calls (RHS vs AD jac separately; zero double-count)."""
    def __init__(self, model: DampingMLP1D, x_mean: float, x_std: float, c_scale: float) -> None:
        self.model = model
        self.x_mean = x_mean
        self.x_std = x_std
        self.c_scale = c_scale
        self.reset()

    def reset(self) -> None:
        self.rhs_callbacks = 0
        self.state_vectors_eval = 0
        self.nn_fwd_in_rhs = 0
        self.nn_fwd_in_ad_jac = 0
        self.ad_jac_calls = 0

    def rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        self.rhs_callbacks += 1
        ya = np.asarray(y, dtype=np.float64)
        n_vec = 1 if ya.ndim == 1 else int(ya.shape[-1])
        self.state_vectors_eval += n_vec
        self.nn_fwd_in_rhs += 1
        if ya.ndim == 1:
            g = float(g1d_np(self.model, ya[0], self.x_mean, self.x_std, self.c_scale))
            return np.array([ya[1], -ya[0] + ya[1] * g], dtype=np.float64)
        g = g1d_np(self.model, ya[0], self.x_mean, self.x_std, self.c_scale)
        return np.vstack([ya[1], -ya[0] + ya[1] * g])

    def jac_ad(self, t: float, y: np.ndarray) -> np.ndarray:
        self.ad_jac_calls += 1
        self.nn_fwd_in_ad_jac += 1
        return e3_jacobian_ad(self.model, y, self.x_mean, self.x_std, self.c_scale)

    def snapshot(self, reported_nfev: int) -> dict[str, int]:
        hidden_fd = max(0, self.state_vectors_eval - reported_nfev)
        return {
            "reported_nfev": int(reported_nfev),
            "rhs_callbacks": self.rhs_callbacks,
            "state_vectors_eval": self.state_vectors_eval,
            "hidden_fd_evals": hidden_fd,
            "nn_fwd_in_rhs": self.nn_fwd_in_rhs,
            "nn_fwd_in_ad_jac": self.nn_fwd_in_ad_jac,
            "nn_fwd_total_no_double_count": self.nn_fwd_in_rhs + self.nn_fwd_in_ad_jac,
            "ad_jac_calls": self.ad_jac_calls,
        }


def build_full_matrix() -> list[dict[str, Any]]:
    rows = []
    for mu in MUS:
        for sys_name in SYSTEMS:
            for solver in SOLVERS:
                for tier, rtol, atol in TIERS:
                    for horizon in HORIZONS:
                        rows.append({
                            "mu": mu, "system": sys_name, "solver": solver,
                            "tier": tier, "rtol": rtol, "atol": atol, "horizon": horizon,
                            "warmups": WARMUPS, "measured": MEASURED,
                        })
    return rows


def build_pilot_matrix() -> list[dict[str, Any]]:
    rows = []
    for mu in (10, 100):
        for sys_name in SYSTEMS:
            for solver in ("DOP853", "Radau_AD", "BDF_AD"):
                rows.append({
                    "mu": mu, "system": sys_name, "solver": solver,
                    "tier": "primary", "rtol": 1e-5, "atol": 1e-7, "horizon": "two_cycle",
                    "warmups": 5, "measured": 5,
                })
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--pilot-dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--estimators", type=Path, default=DEFAULT_ESTIMATORS)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.dry_run or args.pilot_dry_run:
        est = verify_frozen_estimators(args.estimators)
        man_sha = sha256_file(args.manifest)
        orig_sha = None
        if DEFAULT_ORIG_MANIFEST_SIDECAR.is_file():
            orig_sha = DEFAULT_ORIG_MANIFEST_SIDECAR.read_text(encoding="utf-8").split()[0].strip().lower()
        mat = build_pilot_matrix() if args.pilot_dry_run else build_full_matrix()
        w_sum = sum(r["warmups"] for r in mat)
        m_sum = sum(r["measured"] for r in mat)
        print(json.dumps({
            "dry_run": True,
            "mode": "feasibility_pilot" if args.pilot_dry_run else "full_benchmark",
            "manifest_path": str(args.manifest),
            "manifest_sha256": man_sha,
            "original_manifest_sha256_provenance": orig_sha,
            "frozen_estimators_verified": est["verified"],
            "frozen_estimators_sha256": est["sha256"],
            "configurations": len(mat),
            "analytical_configs": sum(1 for r in mat if r["system"] == "analytical"),
            "learned_e3_configs": sum(1 for r in mat if r["system"] == "E3"),
            "planned_warmups": w_sum,
            "planned_measured": m_sum,
            "planned_total_solves": w_sum + m_sum,
            "proxies_defined": ["P1_reported_nfev", "P2_actual_rhs", "P3_nfev_x_rhs_lat", "P4_actual_rhs_x_rhs_lat", "P5_rhs_plus_jac_lat"],
        }, indent=2))
        return 0

    if not args.execute or os.environ.get("CONFIRM_EXP5B_BENCHMARK") != "1":
        print("BLOCKED: pass --execute with CONFIRM_EXP5B_BENCHMARK=1 to authorize timed computational benchmarking.")
        return 2
    if args.output_dir is not None and args.output_dir.exists() and any(args.output_dir.iterdir()):
        print(f"BLOCKED: non-empty output directory: {args.output_dir}")
        return 2
    print("BLOCKED: benchmark execution is not enabled in Phase 3 protocol-preparation mode.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
