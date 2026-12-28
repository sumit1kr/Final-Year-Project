"""Reproducible diagnostic metrics script for Exp 3A pilot models (no retraining, no timing)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from torchdiffeq import odeint

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import experiments.stage1_exp3a_runner as runner
import experiments.stage1_exp3a_train as trainer

DEFAULT_EVIDENCE_DIR = ROOT_DIR / "experiments" / "logs" / "exp3a_pilot"
DEFAULT_CKPT_DIR = ROOT_DIR / "models" / "checkpoints" / "exp3a" / "pilot"
LV_GT = ROOT_DIR / "data" / "trajectories" / "lotka-volterra_ground_truth.pt"


def main() -> int:
    torch.set_num_threads(1)
    report = json.loads((DEFAULT_EVIDENCE_DIR / "training_validation_report.json").read_text(encoding="utf-8"))
    data = trainer.build_shared_lv_dataset()

    gt = torch.load(LV_GT, map_location="cpu", weights_only=True)
    t_gt = gt["t"].cpu().numpy().astype(np.float64)
    y_gt = gt["y"].cpu().numpy().astype(np.float64)
    t_eval_np = np.linspace(0.0, 15.0, 150, dtype=np.float64)
    y_phys_ref = CubicSpline(t_gt, y_gt, axis=0)(t_eval_np)
    t_eval_t = torch.tensor(t_eval_np, dtype=torch.float32)
    y0_t = torch.tensor([1.0, 0.5], dtype=torch.float32)

    diags = []
    trajs = {"t": t_eval_np.tolist(), "gt": y_phys_ref.tolist(), "models": {}}
    for rec in report["records"]:
        w = rec["width"]
        ckpt = DEFAULT_CKPT_DIR / f"lv_w{w}_s{rec['training_seed']}.pt"
        model, _ = runner.load_lv_checkpoint(ckpt)
        model.eval()
        with torch.inference_mode():
            pred_test = model(data["test_y"])
            test_mse = float(torch.mean((pred_test - data["test_dy"]) ** 2).item())
            dopri_traj = odeint(model, y0_t, t_eval_t, method="dopri5", rtol=1e-5, atol=1e-7).cpu().numpy().astype(np.float64)
        dopri_err = runner.compute_error_metrics(dopri_traj, y_phys_ref)
        ref_traj, ref_meta = runner.compute_neural_reference_trajectory(model, t_eval_np)
        surr_err = runner.compute_error_metrics(ref_traj, y_phys_ref)
        diags.append(
            {
                "model_id": rec["model_id"],
                "width": w,
                "test_mse": round(test_mse, 8),
                "dopri5_full_phys_rel_l2": dopri_err["rel_l2"],
                "dopri5_full_phys_mse": dopri_err["mse"],
                "dopri5_full_phys_linf": dopri_err["linf"],
                "dopri5_full_min_pop": round(float(np.min(dopri_traj)), 6),
                "dop853_vs_gt_rel_l2": surr_err["rel_l2"],
                "dop853_vs_gt_mse": surr_err["mse"],
                "dop853_conv_check_rel_l2": ref_meta["conv_check_rel_l2"],
                "tier2_short_nrmse": rec["validation"]["tier2_nrmse"],
                "tier3_status": "EVALUATED" if rec["validation"]["tier3_min_population"] is not None else "SKIPPED",
                "status": rec["status"],
            }
        )
        trajs["models"][str(w)] = dopri_traj.tolist()
    (DEFAULT_EVIDENCE_DIR / "diagnostics.json").write_text(json.dumps(diags, indent=2), encoding="utf-8")
    (DEFAULT_EVIDENCE_DIR / "trajectories_diag.json").write_text(json.dumps(trajs), encoding="utf-8")
    print(f"Wrote diagnostics for {len(diags)} models to {DEFAULT_EVIDENCE_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
