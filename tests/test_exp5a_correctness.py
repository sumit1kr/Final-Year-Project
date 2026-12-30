"""Synthetic-only correctness tests for Experiment 5A Phase 0 (zero VdP integrations)."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.systems import VanDerPol
import experiments.stage1_exp5a_runner as exp5a


class TestExp5ACorrectness(unittest.TestCase):
    def test_vdp_rhs_and_analytical_jacobian_match_finite_diff(self):
        for mu in (1.0, 10.0, 100.0):
            vdp = VanDerPol(mu=mu)
            y = np.array([1.3, -0.7], dtype=np.float64)
            j_ana = vdp.jacobian(0.0, y)
            eps = 1e-7
            j_fd = np.zeros((2, 2), dtype=np.float64)
            for col in range(2):
                dy = np.zeros(2, dtype=np.float64)
                dy[col] = eps
                j_fd[:, col] = (vdp.rhs(0.0, y + dy) - vdp.rhs(0.0, y - dy)) / (2.0 * eps)
            np.testing.assert_allclose(j_ana, j_fd, rtol=1e-6, atol=1e-6)

    def test_synthetic_zero_crossings_and_complete_cycles(self):
        period = 4.0
        t = np.linspace(0.0, 20.0, 2001)
        y = np.sin(2.0 * math.pi * t / period)
        cross = exp5a.detect_same_direction_crossings(t, y, direction="rising")
        self.assertGreaterEqual(len(cross), 4)
        np.testing.assert_allclose(np.diff(cross[:4]), period, rtol=1e-3, atol=1e-3)

        info = exp5a.extract_complete_cycles(t, y, skip_initial_cycles=1, num_cycles=2, period_rel_tol=0.01)
        self.assertEqual(info["status"], "CONVERGED")
        self.assertAlmostEqual(info["mean_period"], period, places=3)
        self.assertAlmostEqual(info["duration"], 2.0 * period, places=3)

        bad = exp5a.extract_complete_cycles(t[:100], y[:100], skip_initial_cycles=1, num_cycles=2)
        self.assertEqual(bad["status"], "CYCLE_CONVERGENCE_FAILED")

    def test_diagnostic_rhs_wrapper_counts_and_cap(self):
        def linear(t, y):
            return -y

        wrap = exp5a.DiagnosticRHSWrapper(linear, max_evals=5)
        wrap(0.0, np.array([1.0, 2.0]))
        wrap(0.0, np.array([[1.0, 2.0], [3.0, 4.0]]))  # 2 state vectors
        self.assertEqual(wrap.rhs_callbacks, 2)
        self.assertEqual(wrap.state_vectors_evaluated, 3)

        with self.assertRaises(exp5a.EvaluationCapExceeded):
            wrap(0.0, np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))  # total 6 > 5

        wrap.reset()
        self.assertEqual(wrap.rhs_callbacks, 0)
        self.assertEqual(wrap.state_vectors_evaluated, 0)

    def test_spectral_diagnostics_synthetic_linear(self):
        def jac(t, y):
            return np.array([[-10.0, 0.0], [0.0, -1.0]], dtype=np.float64)

        t = np.linspace(0.0, 1.0, 10)
        y = np.zeros((10, 2), dtype=np.float64)
        spec = exp5a.compute_spectral_diagnostics(jac, t, y)
        self.assertAlmostEqual(spec["spectral_radius_max"], 10.0)
        self.assertAlmostEqual(spec["real_envelope"][0], -10.0)
        self.assertAlmostEqual(spec["real_envelope"][1], -1.0)

    def test_configuration_matrix_counts_and_interleaved_schedule(self):
        all_cfgs = exp5a.build_configurations(study="both", tol_tier="both")
        self.assertEqual(len(all_cfgs), 168)
        p_cfgs = exp5a.build_configurations(study="5A-I", tol_tier="primary")
        self.assertEqual(len(p_cfgs), 42)
        self.assertEqual(len({c["config_id"] for c in all_cfgs}), 168)

        s1 = exp5a.build_interleaved_schedule([c["config_id"] for c in p_cfgs], rounds=15, seed=42)
        s2 = exp5a.build_interleaved_schedule([c["config_id"] for c in p_cfgs], rounds=15, seed=42)
        self.assertEqual(s1, s2)
        self.assertEqual(len(s1), 42 * 15)

    def test_execution_guard_and_nonempty_output_protection(self):
        self.assertEqual(exp5a.main(["--execute-exp5a"]), 2)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "fresh_out"
            self.assertEqual(exp5a.main(["--dry-run", "--output-dir", str(out_dir)]), 0)
            self.assertFalse(out_dir.exists())

    def test_spawn_watchdog_ok_and_timeout(self):
        status, res = exp5a.run_with_watchdog(exp5a._timed_probe_worker, ({"marker": "ok", "sleep_s": 0.0},), timeout_s=10.0)
        self.assertEqual(status, "OK")
        self.assertEqual(res["marker"], "ok")

        status_to, res_to = exp5a.run_with_watchdog(exp5a._timed_probe_worker, ({"sleep_s": 5.0},), timeout_s=0.4)
        self.assertEqual(status_to, "VALIDATION_TIMEOUT")
        self.assertIsNone(res_to)

    def test_tie_compatible_ranking_permutation_invariant(self):
        import itertools
        import experiments.audit_exp5a as aud
        grp = [
            {"solver_key": "BDF_fd", "reported_nfev": 279, "runtime_ms_median": 3.0},
            {"solver_key": "BDF_ana", "reported_nfev": 279, "runtime_ms_median": 3.1},
            {"solver_key": "Radau_ana", "reported_nfev": 533, "runtime_ms_median": 4.0},
        ]
        results = {aud.is_tie_compatible_ranking(list(perm)) for perm in itertools.permutations(grp)}
        self.assertEqual(results, {True})

    def test_phase3_portable_dry_run_and_guard(self):
        import experiments.stage1_exp5a_phase3_full as p3
        self.assertEqual(p3.main(["--dry-run"]), 0)
        self.assertEqual(p3.main(["--execute-phase3"]), 2)


if __name__ == "__main__":
    unittest.main()
