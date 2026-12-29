"""Clean-checkout portability, manifest validation, and spawn propagation tests for Exp 4B."""
from __future__ import annotations

import hashlib
import inspect
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import experiments.stage1_exp4b_bench as bench
import experiments.stage1_exp4b_p2b_prelim as prelim
import experiments.stage1_exp4b_p2c_bench as p2c_bench
import experiments.stage1_exp4b_prepare_p2c as prep_p2c

PUB_P2B = ROOT / "experiments" / "logs" / "exp4b" / "p2b"
PUB_REF = ROOT / "experiments" / "logs" / "exp4b" / "p1a" / "trajectories"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _spawn_probe_child(ref_dir_str: str, out_q: mp.Queue) -> None:
    """Real spawned child process verifying explicit custom path and .npz loading."""
    import numpy as np
    p = Path(ref_dir_str)
    marker = (p / "marker.txt").read_text(encoding="utf-8") if (p / "marker.txt").is_file() else ""
    loaded_keys: list[str] = []
    npz_path = p / "ref_lv_float64.npz"
    if npz_path.is_file():
        with np.load(npz_path) as d:
            loaded_keys = sorted(d.files)
            val = float(d["y_neural"][0, 0])
    else:
        val = None
    out_q.put({"received_path": str(p), "marker": marker, "loaded_keys": loaded_keys, "sample_val": val})


class TestExp4BPortability(unittest.TestCase):
    def _run_dry(self, script_name: str, extra_args: list[str] | None = None) -> subprocess.CompletedProcess:
        cmd = [sys.executable, "-B", str(ROOT / "experiments" / script_name), "--dry-run"]
        if extra_args:
            cmd.extend(extra_args)
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=30)

    def test_default_dry_runs_succeed_without_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "should_stay_empty"
            for script in (
                "stage1_exp4b_calibrate.py",
                "stage1_exp4b_refine.py",
                "stage1_exp4b_prepare_p2a.py",
                "stage1_exp4b_bench.py",
                "stage1_exp4b_p2b_prelim.py",
                "stage1_exp4b_prepare_p2c.py",
                "stage1_exp4b_p2c_bench.py",
            ):
                extra = ["--output-dir", str(out_dir)] if script != "stage1_exp4b_calibrate.py" else []
                proc = self._run_dry(script, extra)
                self.assertEqual(proc.returncode, 0, f"{script} failed:\n{proc.stdout}\n{proc.stderr}")
            self.assertFalse(out_dir.exists(), "Dry-run must not create output directory or write files")

    def test_historical_manifest_exact_hash_preserved(self):
        elig, p2b, orig_p2c, sha = prep_p2c.validate_inputs(PUB_P2B, mode="historical")
        self.assertEqual(sha, prep_p2c.EXPECTED_ORIG_SHA)
        self.assertEqual(len(p2b["records"]), 105)
        self.assertEqual(int(orig_p2c["config_count"]), 30)

    def test_fresh_manifest_valid_sidecar_and_tampered_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            p2b_copy = Path(tmp) / "p2b_fresh"
            out_dir = Path(tmp) / "out_dry"
            shutil.copytree(PUB_P2B, p2b_copy)

            # Simulate a fresh Phase 2B run ID in BOTH results and manifest + update sidecar
            new_id = "20990101T000000Z_exp4b_p2b_fresh"
            res_path = p2b_copy / "exp4b_p2b_prelim_results.json"
            man_path = p2b_copy / "locked_phase2c_manifest.json"
            sc_path = p2b_copy / "locked_phase2c_manifest.sha256"

            res_data = json.loads(res_path.read_text(encoding="utf-8"))
            res_data["run_id"] = new_id
            res_path.write_text(json.dumps(res_data, indent=2) + "\n", encoding="utf-8")

            man_data = json.loads(man_path.read_text(encoding="utf-8"))
            man_data["source_p2b_run_id"] = new_id
            man_path.write_text(json.dumps(man_data, indent=2) + "\n", encoding="utf-8")

            new_sha = _sha256(man_path)
            sc_path.write_text(f"{new_sha}  locked_phase2c_manifest.json\n", encoding="utf-8")

            # Historical mode MUST reject fresh manifest
            with self.assertRaises(AssertionError):
                prep_p2c.validate_inputs(p2b_copy, mode="historical")

            # Fresh mode MUST pass both validate_inputs and --dry-run (parity, zero writes)
            proc = self._run_dry(
                "stage1_exp4b_prepare_p2c.py",
                ["--p2b-dir", str(p2b_copy), "--output-dir", str(out_dir), "--mode", "fresh"],
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertFalse(out_dir.exists())

            # Tampering manifest MUST fail BOTH --dry-run and validate_inputs in fresh mode
            man_data["source_p2b_run_id"] = "tampered_run_id"
            man_path.write_text(json.dumps(man_data, indent=2) + "\n", encoding="utf-8")
            with self.assertRaises(AssertionError):
                prep_p2c.validate_inputs(p2b_copy, mode="fresh")
            proc_bad = self._run_dry(
                "stage1_exp4b_prepare_p2c.py",
                ["--p2b-dir", str(p2b_copy), "--mode", "fresh"],
            )
            self.assertNotEqual(proc_bad.returncode, 0)

    def test_missing_reference_directory_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing_ref = Path(tmp) / "does_not_exist"
            proc = self._run_dry("stage1_exp4b_bench.py", ["--ref-dir", str(missing_ref)])
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("missing reference file", proc.stdout.lower())

    def test_custom_cli_ref_dir_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            custom_ref = Path(tmp) / "custom_refs"
            shutil.copytree(PUB_REF, custom_ref)
            proc = self._run_dry("stage1_exp4b_bench.py", ["--ref-dir", str(custom_ref)])
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_worker_signatures_accept_explicit_ref_dir(self):
        for fn in (bench._interleaved_worker, prelim._prelim_worker, p2c_bench._worker):
            params = list(inspect.signature(fn).parameters.keys())
            self.assertIn("ref_dir_str", params, f"{fn.__name__} must accept explicit ref_dir_str")

    def _make_fresh_p2b(self, base: Path, mutate_fn=None) -> Path:
        p2b_copy = base / "p2b_fresh"
        if p2b_copy.exists():
            shutil.rmtree(p2b_copy)
        shutil.copytree(PUB_P2B, p2b_copy)
        new_id = "20990101T000000Z_exp4b_p2b_fresh"
        res_path = p2b_copy / "exp4b_p2b_prelim_results.json"
        man_path = p2b_copy / "locked_phase2c_manifest.json"
        sc_path = p2b_copy / "locked_phase2c_manifest.sha256"

        res_data = json.loads(res_path.read_text(encoding="utf-8"))
        res_data["run_id"] = new_id
        man_data = json.loads(man_path.read_text(encoding="utf-8"))
        man_data["source_p2b_run_id"] = new_id
        if mutate_fn is not None:
            mutate_fn(res_data, man_data)
        res_path.write_text(json.dumps(res_data, indent=2) + "\n", encoding="utf-8")
        man_path.write_text(json.dumps(man_data, indent=2) + "\n", encoding="utf-8")
        sc_path.write_text(f"{_sha256(man_path)}  locked_phase2c_manifest.json\n", encoding="utf-8")
        return p2b_copy

    def test_fresh_manifest_rejects_duplicate_missing_extra_and_mismatched_configs(self):
        cases = [
            ("duplicate_config", lambda r, m: m["configs"].__setitem__(0, dict(m["configs"][1]))),
            ("missing_group", lambda r, m: (m["configs"].pop(), m.__setitem__("config_count", len(m["configs"])))),
            ("extra_config", lambda r, m: (m["configs"].append(dict(m["configs"][0], config_id="extra_cfg")), m.__setitem__("config_count", len(m["configs"])))),
            ("wrong_candidate_id", lambda r, m: m["configs"][0].__setitem__("candidate_id", m["configs"][1]["candidate_id"])),
            ("wrong_step_size", lambda r, m: m["configs"][0].__setitem__("step_size", 0.123456)),
            ("wrong_checkpoint_sha", lambda r, m: m["configs"][0].__setitem__("checkpoint_sha256", "0" * 64)),
            ("wrong_nfe", lambda r, m: m["configs"][0].__setitem__("calib_total_nfe", int(m["configs"][0]["calib_total_nfe"]) + 1)),
            ("wrong_error", lambda r, m: m["configs"][0].__setitem__("calib_num_rel_l2", 9.99)),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for label, mut in cases:
                with self.subTest(case=label):
                    p2b_copy = self._make_fresh_p2b(Path(tmp), mutate_fn=mut)
                    with self.assertRaises(AssertionError):
                        prep_p2c.validate_inputs(p2b_copy, mode="fresh")
                    proc = self._run_dry("stage1_exp4b_prepare_p2c.py", ["--p2b-dir", str(p2b_copy), "--mode", "fresh"])
                    self.assertNotEqual(proc.returncode, 0, f"Expected failure for {label}")

    def test_real_spawn_propagates_custom_directory(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            custom = Path(tmp) / "custom_worker_dir"
            custom.mkdir()
            (custom / "marker.txt").write_text("spawn_ok_123", encoding="utf-8")
            np.savez(custom / "ref_lv_float64.npz", t_eval=np.array([0.0]), y_neural=np.array([[42.5, 0.0]]), y_phys=np.array([[1.0, 0.0]]))
            ctx = mp.get_context("spawn")
            q = ctx.Queue()
            proc = ctx.Process(target=_spawn_probe_child, args=(str(custom.resolve()), q))
            proc.start()
            res = q.get(timeout=15)
            proc.join(timeout=10)
            self.assertEqual(proc.exitcode, 0)
            self.assertEqual(res["received_path"], str(custom.resolve()))
            self.assertEqual(res["marker"], "spawn_ok_123")
            self.assertEqual(res["loaded_keys"], ["t_eval", "y_neural", "y_phys"])
            self.assertEqual(res["sample_val"], 42.5)


if __name__ == "__main__":
    unittest.main()
