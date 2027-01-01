"""Synthetic regression tests for Experiment 5B Phase 1 & 1B dataset utilities (zero VdP runs)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.systems import VanDerPol
from experiments.audit_exp5b_phase1 import audit_dataset_dir, nn_stats
from experiments.stage1_exp5b_phase1_datasets import (
    apply_standardizer,
    duplicate_and_leakage_check,
    fit_standardizer,
    inverse_standardizer,
    main,
    recover_physical_jacobian,
    sample_stratified_cycle,
)


def _write_synthetic_audit_dir(tmp: Path, *, bad_rhs: bool = False, bad_norm: bool = False, bad_sha: bool = False) -> None:
    """Create a minimal valid 4-mu synthetic dataset directory for audit negative tests."""
    by_mu = {}
    rng = np.random.default_rng(123)
    for mu in (1, 10, 50, 100):
        vdp = VanDerPol(mu=float(mu))
        tx = rng.normal(size=(2000, 2))
        vx = rng.normal(loc=5.0, size=(300, 2))
        ex = rng.normal(loc=-5.0, size=(300, 2))
        ty = np.array([vdp.rhs(0.0, xi) for xi in tx], dtype=np.float64)
        vy = np.array([vdp.rhs(0.0, xi) for xi in vx], dtype=np.float64)
        ey = np.array([vdp.rhs(0.0, xi) for xi in ex], dtype=np.float64)
        if bad_rhs and mu == 10:
            ty[0, 1] += 1.0
        tc = np.array(["slow"] * 600 + ["trans_pos"] * 300 + ["trans_neg"] * 300 + ["transient"] * 400 + ["off_traj"] * 400)
        vc = np.array(["slow"] * 150 + ["trans_pos"] * 75 + ["trans_neg"] * 75)
        ec = np.array(["slow"] * 150 + ["trans_pos"] * 75 + ["trans_neg"] * 75)
        xm = np.mean(np.vstack([tx, vx]), axis=0) if (bad_norm and mu == 1) else np.mean(tx, axis=0)
        xs = np.std(tx, axis=0)
        ym = np.mean(ty, axis=0)
        ys = np.std(ty, axis=0)
        ds_path = tmp / f"vdp_mu{mu}_dataset.npz"
        np.savez_compressed(
            ds_path,
            train_x=tx, train_y=ty, train_cats=tc,
            val_x=vx, val_y=vy, val_cats=vc,
            test_x=ex, test_y=ey, test_cats=ec,
            x_mean=xm, x_std=xs, y_mean=ym, y_std=ys,
        )
        sha = hashlib.sha256(ds_path.read_bytes()).hexdigest()
        if bad_sha and mu == 50:
            sha = "0" * 64
        by_mu[str(mu)] = {"dataset_file": ds_path.name, "dataset_sha256": sha}
    (tmp / "phase1_dataset_summary.json").write_text(json.dumps({"by_mu": by_mu}), encoding="utf-8")


class TestExp5BPhase1(unittest.TestCase):
    def test_standardizer_roundtrip_and_physical_jacobian(self):
        rng = np.random.default_rng(7)
        x = rng.normal(loc=[1.0, -2.0], scale=[0.5, 10.0], size=(200, 2))
        y = np.column_stack([x[:, 1], -x[:, 0] * 3.0 + x[:, 1] * 2.0])
        xs = fit_standardizer(x)
        ys = fit_standardizer(y)
        x_rec = inverse_standardizer(apply_standardizer(x, xs), xs)
        np.testing.assert_allclose(x_rec, x, atol=1e-12)
        j_phys_true = np.array([[0.0, 1.0], [-3.0, 2.0]])
        j_norm = (np.asarray(xs["std"])[None, :] / np.asarray(ys["std"])[:, None]) * j_phys_true
        np.testing.assert_allclose(recover_physical_jacobian(j_norm, xs, ys), j_phys_true, atol=1e-12)

    def test_duplicate_and_cross_split_contamination(self):
        a = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        b = np.array([[5.0, 5.0]])
        c = np.array([[10.0, 10.0]])
        clean = duplicate_and_leakage_check(a, b, c)
        self.assertFalse(clean["exact_leakage_detected"])
        self.assertEqual(clean["train_exact_dup_pairs"], 0)
        leaked_val = duplicate_and_leakage_check(a, np.array([[1.0, 0.0]]), c)
        self.assertTrue(leaked_val["exact_leakage_detected"])
        leaked_test = duplicate_and_leakage_check(a, b, np.array([[2.0, 0.0]]))
        self.assertTrue(leaked_test["exact_leakage_detected"])

    def test_near_duplicate_nn_detection(self):
        a = np.array([[0.0, 0.0], [1.0, 0.0], [1.0 + 5e-5, 0.0]])
        b = np.array([[1.0 + 2e-7, 0.0]])
        st = nn_stats(b, a, exclude_self=False)
        self.assertEqual(st["count_below"]["1e-08"], 0)
        self.assertEqual(st["count_below"]["1e-06"], 1)
        loo = nn_stats(a, a, exclude_self=True)
        self.assertAlmostEqual(loo["min"], 5e-5, places=10)

    def test_transition_sampling_without_integer_index_collapse(self):
        # Synthetic narrow-spike oscillator: only ~12 grid points out of 40,000 exceed threshold
        def fake_sol(t: np.ndarray) -> np.ndarray:
            t = np.asarray(t, dtype=np.float64)
            x = np.sin(2.0 * np.pi * t)
            v = 100.0 * (np.exp(-((t - 0.25) / 0.0005) ** 2) - np.exp(-((t - 0.75) / 0.0005) ** 2))
            return np.vstack([x, v])

        vdp = VanDerPol(mu=100.0)
        rng = np.random.default_rng(42)
        t_all, y_all, cats, _, _ = sample_stratified_cycle(fake_sol, vdp, 1.0, 100, 100, 100.0, rng)
        self.assertEqual(len(t_all), 200)
        self.assertEqual(int(np.sum(cats == "trans_pos")), 50)
        self.assertEqual(int(np.sum(cats == "trans_neg")), 50)
        # Continuous resampling must yield 50 unique positive and 50 unique negative timestamps
        self.assertEqual(len(np.unique(t_all[cats == "trans_pos"])), 50)
        self.assertEqual(len(np.unique(t_all[cats == "trans_neg"])), 50)
        self.assertTrue(np.all(np.isfinite(y_all)))

    def test_audit_rejects_bad_rhs_labels(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            _write_synthetic_audit_dir(p, bad_rhs=True)
            with self.assertRaisesRegex(AssertionError, "RHS label mismatch"):
                audit_dataset_dir(p)

    def test_audit_rejects_train_norm_pollution(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            _write_synthetic_audit_dir(p, bad_norm=True)
            with self.assertRaisesRegex(AssertionError, "x_norm not fit on train only"):
                audit_dataset_dir(p)

    def test_audit_rejects_checksum_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            _write_synthetic_audit_dir(p, bad_sha=True)
            with self.assertRaisesRegex(AssertionError, "SHA mismatch"):
                audit_dataset_dir(p)

    def test_audit_reports_missing_sampling_categories(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            _write_synthetic_audit_dir(p)
            # Remove 'transient' category from mu=100
            ds = p / "vdp_mu100_dataset.npz"
            z = dict(np.load(ds, allow_pickle=True))
            z["train_cats"] = np.where(z["train_cats"] == "transient", "slow", z["train_cats"])
            np.savez_compressed(ds, **z)
            meta = json.loads((p / "phase1_dataset_summary.json").read_text(encoding="utf-8"))
            meta["by_mu"]["100"]["dataset_sha256"] = hashlib.sha256(ds.read_bytes()).hexdigest()
            (p / "phase1_dataset_summary.json").write_text(json.dumps(meta), encoding="utf-8")
            rep = audit_dataset_dir(p)
            self.assertNotIn("transient", rep["by_mu"]["100"]["train_cats"])
            self.assertEqual(rep["by_mu"]["100"]["train_cats"]["slow"], 1000)

    def test_dry_run_guard_and_overwrite_protection(self):
        self.assertEqual(main(["--dry-run"]), 0)
        self.assertEqual(main(["--execute"]), 2)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "existing.txt").write_text("keep", encoding="utf-8")
            with mock.patch.dict(os.environ, {"CONFIRM_EXP5B_DATA": "1"}):
                self.assertEqual(main(["--execute", "--output-dir", str(p)]), 2)


if __name__ == "__main__":
    unittest.main()
