"""Freeze Experiment 5A Phase 4 exploratory estimators (Models A–E, linear & log-log).

Saves full-data fitted coefficients (strictly separate from LOMO fold coefficients),
exact feature ordering, transformations, encoding, tie-handling rules, training evidence
SHA-256, source commit, and script SHA-256 BEFORE any Phase 5 data are collected.

Verifies exact reproduction of full-fit predictions against published solver-aware summary.
No independent external validation is claimed.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.exp5a_phase4_solver_aware import (
    FAMILIES,
    build_design,
    compute_r2,
)

P3_JSON = ROOT / "experiments" / "logs" / "exp5a" / "phase3_full" / "exp5a_full_168_results.json"
SA_JSON = ROOT / "experiments" / "logs" / "exp5a" / "phase4_solver_aware" / "exp5a_phase4_solver_aware_summary.json"
OUT_DIR = ROOT / "experiments" / "logs" / "exp5a" / "phase4_frozen_estimators"
MANIFEST_NAME = "frozen_phase4_estimators.json"
SHA_NAME = "frozen_phase4_estimators.sha256"

CORE_SPECS = (
    ("A_nfe", "A: runtime ~ NFE"),
    ("B_nfe_njev_nlu", "B: runtime ~ NFE + njev + nlu"),
    ("C_nfe_plus_fam", "C: runtime ~ NFE + C(family)"),
    ("D_nfe_x_fam", "D: runtime ~ NFE * C(family)"),
    ("E_nfe_x_fam_plus_njev_nlu", "E: runtime ~ NFE * C(family) + njev + nlu"),
)


def sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "UNKNOWN"


def main() -> int:
    p3 = json.loads(P3_JSON.read_text(encoding="utf-8"))
    sa = json.loads(SA_JSON.read_text(encoding="utf-8"))
    recs = p3["records"]
    assert len(recs) == 168

    y_ms = np.array([float(r["runtime_ms_median"]) for r in recs], dtype=np.float64)
    lin_by = {m["spec"]: m for m in sa["linear_models"]}
    log_by = {m["spec"]: m for m in sa["log_models"]}

    estimators: list[dict[str, Any]] = []
    for log_space, ref_by in ((False, lin_by), (True, log_by)):
        y_fit = np.log(y_ms) if log_space else y_ms
        for sp, lbl in CORE_SPECS:
            X, names = build_design(recs, sp, log_space=log_space)
            beta, *_ = np.linalg.lstsq(X, y_fit, rcond=None)
            yhat_fit = X @ beta
            yhat_ms = np.exp(yhat_fit) if log_space else yhat_fit

            r2_ms = compute_r2(y_ms, yhat_ms)
            r2_t = compute_r2(y_fit, yhat_fit)
            assert abs(r2_ms - ref_by[sp]["in_sample_r2_runtime_scale"]) < 1e-10
            assert abs(r2_t - ref_by[sp]["in_sample_r2_transformed_scale"]) < 1e-10

            estimators.append({
                "estimator_id": f"{'log' if log_space else 'lin'}_{sp}",
                "spec": sp,
                "label": lbl + (" [log]" if log_space else ""),
                "log_space": log_space,
                "coefficient_scope": "full_data_168_configs (NOT LOMO fold coefficients)",
                "target": "log(runtime_ms_median)" if log_space else "runtime_ms_median",
                "target_units": "log(ms)" if log_space else "ms",
                "feature_transform": "log1p(x) for numeric counters; 0/1 indicators" if log_space else "identity (raw counters); 0/1 indicators",
                "inverse_transform": "exp(yhat) (naive back-transform, ms)" if log_space else "identity (ms)",
                "feature_names_ordered": names,
                "coefficients_ordered": [float(v) for v in beta],
                "intercept": float(beta[0]),
                "matrix_rank": int(np.linalg.matrix_rank(X)),
                "n_params": int(X.shape[1]),
                "verified_in_sample_r2_runtime_scale": float(r2_ms),
                "verified_in_sample_r2_transformed_scale": float(r2_t),
            })

    manifest = {
        "schema_version": "exp5a_phase4_frozen_estimators_v1",
        "freeze_purpose": "Freeze exploratory Models A–E (linear & log-log) prior to any Phase 5 matched-accuracy measurements.",
        "validation_disclaimer": "Post-hoc exploratory estimators fitted on one analytical system (2D Van der Pol) and one CPU. No independent external validation is claimed.",
        "source_commit_at_freeze": git_head(),
        "training_evidence_path": "experiments/logs/exp5a/phase3_full/exp5a_full_168_results.json",
        "training_evidence_sha256_lf": sha256_lf(P3_JSON),
        "fitting_script_path": "experiments/exp5a_phase4_solver_aware.py",
        "fitting_script_sha256_lf": sha256_lf(ROOT / "experiments" / "exp5a_phase4_solver_aware.py"),
        "solver_family_encoding": {
            "reference_family": FAMILIES[0],
            "families_ordered": list(FAMILIES),
            "rule": "Radau_* -> Radau, BDF_* -> BDF, RK45 -> RK45, DOP853 -> DOP853; indicators for DOP853, Radau, BDF.",
        },
        "tie_handling_rule": {
            "tie_abs_tol": 1e-9,
            "units": "ms",
            "definition": "Predicted minimum set contains all configurations with |pred - min(pred)| <= tie_abs_tol.",
        },
        "estimators": estimators,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    m_path = OUT_DIR / MANIFEST_NAME
    m_bytes = (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode("utf-8")
    m_path.write_bytes(m_bytes)
    m_sha = hashlib.sha256(m_bytes).hexdigest()
    (OUT_DIR / SHA_NAME).write_text(f"{m_sha}  {MANIFEST_NAME}\n", encoding="utf-8", newline="\n")

    print(f"Frozen {len(estimators)} estimators to {m_path}")
    print(f"Manifest SHA-256: {m_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
