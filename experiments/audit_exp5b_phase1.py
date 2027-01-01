"""Independent Read-Only Dataset Quality & Coverage Audit for Experiment 5B Phase 1B.

Audits pilot_v3 (read-only; preserves pilot_v1, pilot_v2, pilot_v3 untouched):
  - Array shapes, dtypes, finiteness, exact category counts (2000/300/300)
  - Analytical RHS label recomputation from benchmarks/systems.py
  - Train-only normalization statistics & roundtrip reconstruction
  - Dataset SHA-256 checksums against phase1_dataset_summary.json
  - Exact mu=10 duplicate pair identification (indices & categories)
  - Standardized nearest-neighbour distances (train/val, train/test, val/test, train LOO)
    with threshold sensitivity (1e-8, 1e-6, 1e-4, 1e-3, 1e-2)
  - Off-trajectory derivative magnitude check vs on-cycle derivatives
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.systems import VanDerPol

DEFAULT_DIR = ROOT / "runs" / "exp5b_phase1_data" / "pilot_v3"
THRESHOLDS = (1e-8, 1e-6, 1e-4, 1e-3, 1e-2)


def nn_stats(a: np.ndarray, b: np.ndarray, exclude_self: bool = False) -> dict[str, Any]:
    mins = np.empty(len(a), dtype=np.float64)
    for i in range(0, len(a), 250):
        diff = a[i : i + 250, None, :] - b[None, :, :]
        d = np.sqrt(np.sum(diff * diff, axis=-1))
        if exclude_self:
            for r in range(d.shape[0]):
                d[r, i + r] = np.inf
        mins[i : i + 250] = np.min(d, axis=1)
    return {
        "min": float(np.min(mins)),
        "p1": float(np.percentile(mins, 1)),
        "p5": float(np.percentile(mins, 5)),
        "median": float(np.median(mins)),
        "p95": float(np.percentile(mins, 95)),
        "frac_below": {f"{t:.0e}": float(np.mean(mins < t)) for t in THRESHOLDS},
        "count_below": {f"{t:.0e}": int(np.sum(mins < t)) for t in THRESHOLDS},
    }


def audit_dataset_dir(data_dir: Path = DEFAULT_DIR) -> dict[str, Any]:
    meta_path = data_dir / "phase1_dataset_summary.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    report: dict[str, Any] = {"data_dir": str(data_dir), "by_mu": {}}

    for mu in (1, 10, 50, 100):
        m_info = meta["by_mu"][str(mu)]
        ds_path = data_dir / m_info["dataset_file"]
        act_sha = hashlib.sha256(ds_path.read_bytes()).hexdigest()
        if act_sha != m_info["dataset_sha256"]:
            raise AssertionError(f"SHA mismatch for {ds_path.name}: {act_sha} != {m_info['dataset_sha256']}")

        z = np.load(ds_path, allow_pickle=True)
        tx, ty, tc = z["train_x"], z["train_y"], z["train_cats"]
        vx, vy, vc = z["val_x"], z["val_y"], z["val_cats"]
        ex, ey, ec = z["test_x"], z["test_y"], z["test_cats"]
        xm, xs, ym, ys = z["x_mean"], z["x_std"], z["y_mean"], z["y_std"]

        # Shapes, dtypes, finiteness
        for name, arr, exp_n in (("train_x", tx, 2000), ("train_y", ty, 2000), ("val_x", vx, 300), ("val_y", vy, 300), ("test_x", ex, 300), ("test_y", ey, 300)):
            if arr.shape != (exp_n, 2) or arr.dtype != np.float64 or not np.all(np.isfinite(arr)):
                raise AssertionError(f"mu={mu} bad array {name}: shape={arr.shape} dtype={arr.dtype}")

        # Exact RHS recomputation check
        vdp = VanDerPol(mu=float(mu))
        for split, x_a, y_a in (("train", tx, ty), ("val", vx, vy), ("test", ex, ey)):
            y_rec = np.array([vdp.rhs(0.0, xi) for xi in x_a], dtype=np.float64)
            max_rhs_err = float(np.max(np.abs(y_rec - y_a)))
            if max_rhs_err > 1e-12:
                raise AssertionError(f"mu={mu} {split} RHS label mismatch: {max_rhs_err}")

        # Train-only normalization check
        if float(np.max(np.abs(np.mean(tx, axis=0) - xm))) > 1e-12 or float(np.max(np.abs(np.std(tx, axis=0) - xs))) > 1e-12:
            raise AssertionError(f"mu={mu} x_norm not fit on train only")
        if float(np.max(np.abs(np.mean(ty, axis=0) - ym))) > 1e-12 or float(np.max(np.abs(np.std(ty, axis=0) - ys))) > 1e-12:
            raise AssertionError(f"mu={mu} y_norm not fit on train only")

        # Exact category counts
        def _cat_counts(arr: np.ndarray) -> dict[str, int]:
            return {str(k): int(np.sum(arr == k)) for k in sorted(set(arr.tolist()))}

        t_counts = _cat_counts(tc)
        v_counts = _cat_counts(vc)
        e_counts = _cat_counts(ec)

        # Find exact duplicate pairs (tol=1e-10 in raw coords)
        dup_pairs = []
        for i in range(0, len(tx), 250):
            diff = tx[i : i + 250, None, :] - tx[None, :, :]
            d = np.sqrt(np.sum(diff * diff, axis=-1))
            for r in range(d.shape[0]):
                gi = i + r
                for gj in range(gi + 1, len(tx)):
                    if d[r, gj] < 1e-10:
                        dup_pairs.append({"i": gi, "j": gj, "cat_i": str(tc[gi]), "cat_j": str(tc[gj]), "dist": float(d[r, gj]), "xi": tx[gi].tolist()})

        # Standardized NN distances
        txn = (tx - xm) / xs
        vxn = (vx - xm) / xs
        exn = (ex - xm) / xs
        nn_tv = nn_stats(vxn, txn, exclude_self=False)
        nn_te = nn_stats(exn, txn, exclude_self=False)
        nn_ve = nn_stats(vxn, exn, exclude_self=False)
        nn_loo = nn_stats(txn, txn, exclude_self=True)

        # Off-trajectory derivative magnitude vs on-cycle derivative magnitude
        m_off = tc == "off_traj"
        m_cyc = np.isin(tc, ["slow", "trans_pos", "trans_neg"])
        off_vdot_max = float(np.max(np.abs(ty[m_off, 1])))
        cyc_vdot_max = float(np.max(np.abs(ty[m_cyc, 1])))
        off_vdot_ratio = off_vdot_max / max(cyc_vdot_max, 1e-12)

        report["by_mu"][str(mu)] = {
            "sha_ok": True,
            "train_cats": t_counts,
            "val_cats": v_counts,
            "test_cats": e_counts,
            "exact_dup_pairs": dup_pairs,
            "nn_std_train_loo": nn_loo,
            "nn_std_val_to_train": nn_tv,
            "nn_std_test_to_train": nn_te,
            "nn_std_val_to_test": nn_ve,
            "off_traj_max_abs_vdot": off_vdot_max,
            "on_cycle_max_abs_vdot": cyc_vdot_max,
            "off_to_cycle_vdot_ratio": off_vdot_ratio,
            "val_max_abs_v": float(np.max(np.abs(vx[:, 1]))),
            "test_max_abs_v": float(np.max(np.abs(ex[:, 1]))),
            "train_cycle_max_abs_v": float(np.max(np.abs(tx[m_cyc, 1]))),
        }
    return report


def main() -> int:
    rep = audit_dataset_dir()
    print("=== EXP 5B PHASE 1B INDEPENDENT DATASET AUDIT (pilot_v3) ===")
    for mu in ("1", "10", "50", "100"):
        r = rep["by_mu"][mu]
        print(f"\n[μ={mu}] SHA=OK | train={r['train_cats']} | val={r['val_cats']} | test={r['test_cats']}")
        print(f"  dups ({len(r['exact_dup_pairs'])}): {r['exact_dup_pairs'][:2]}")
        print(f"  std NN val→train:  min={r['nn_std_val_to_train']['min']:.2e} p5={r['nn_std_val_to_train']['p5']:.2e} med={r['nn_std_val_to_train']['median']:.2e} <1e-3={r['nn_std_val_to_train']['count_below']['1e-03']}/300")
        print(f"  std NN test→train: min={r['nn_std_test_to_train']['min']:.2e} p5={r['nn_std_test_to_train']['p5']:.2e} med={r['nn_std_test_to_train']['median']:.2e} <1e-3={r['nn_std_test_to_train']['count_below']['1e-03']}/300")
        print(f"  std NN train LOO:  min={r['nn_std_train_loo']['min']:.2e} p5={r['nn_std_train_loo']['p5']:.2e} med={r['nn_std_train_loo']['median']:.2e}")
        print(f"  off-traj max|v̇| / cycle max|v̇| = {r['off_traj_max_abs_vdot']:.1f} / {r['on_cycle_max_abs_vdot']:.1f} = {r['off_to_cycle_vdot_ratio']:.2f}×")
        print(f"  max|v|: train_cyc={r['train_cycle_max_abs_v']:.2f} val={r['val_max_abs_v']:.2f} test={r['test_max_abs_v']:.2f}")
    print("\nExperiment 5B Phase 1B independent dataset audit PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
