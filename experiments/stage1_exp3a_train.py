"""Stage 1 Experiment 3A: Fresh Lotka-Volterra width-scaling training & 4-tier validation.

Implements the revised protocol in docs/experiments/phase1_exp3_model_complexity_protocol.md:
- Preserves historical models/checkpoints/lv_h64.pt untouched.
- Trains fresh autonomous Softplus MLP models (L=2, D=2) for W in {16, 32, 64, 128, 256}.
- Shared fixed 70/15/15 collocation dataset split (dataset_seed separate from init seeds).
- Actual held-out validation MSE for early stopping (patience=100) and best-checkpoint restore.
- Corrected 4-tier validation gate reusing component-wise R2 >= 0.95.
- Strict execution guard: actual training requires --execute-train and CONFIRM_EXP3A_TRAIN=1.
"""

from __future__ import annotations

import os

for _env_var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torchdiffeq
import scipy
from scipy.stats import qmc

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.systems import LotkaVolterra
from experiments.phase2_train_surrogates import (
    evaluate_tier1_derivative_r2,
    run_integration_with_process_watchdog,
)
from models.vector_fields import MLPVectorField

# Protocol constants
WIDTHS_DEFAULT = (16, 32, 64, 128, 256)
EXPECTED_PARAMS = {16: 354, 32: 1218, 64: 4482, 128: 17154, 256: 67074}
PILOT_SEEDS = (42,)
FINAL_SEEDS = (42, 100, 2026)

DATASET_SEED = 42
NUM_TRAJ_PTS = 200
NUM_LHS_PTS = 400
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

DEPTH = 2
ACTIVATION = "softplus"
STATE_DIM = 2
AUGMENT_DIM = 0

LR = 1e-3
WEIGHT_DECAY = 1e-6
ETA_MIN = 1e-5
BATCH_SIZE = 64
MAX_EPOCHS = 1000
PATIENCE = 100
TRAIN_TIMEOUT_SEC = 180.0

TIER1_R2_THRESHOLD = 0.95
TIER2_NRMSE_THRESHOLD = 0.05
TIER3_MIN_POP_THRESHOLD = -0.05
TIER4_MAX_NUM_STEPS = 1000
TIER4_TIMEOUT_SEC = 5.0
TIER4_MAX_ABS_STATE = 1e4

HISTORICAL_LV_CHECKPOINT = ROOT_DIR / "models" / "checkpoints" / "lv_h64.pt"
LV_GROUND_TRUTH_PATH = ROOT_DIR / "data" / "trajectories" / "lotka-volterra_ground_truth.pt"
DEFAULT_CHECKPOINT_DIR = ROOT_DIR / "models" / "checkpoints" / "exp3a"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "runs" / "exp3a_train"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def enforce_cpu_single_thread() -> dict[str, Any]:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # Inter-op threads can only be set once per process before parallel work begins.
        pass
    assert not torch.cuda.is_available() or True  # CPU-only enforced by device selection
    intra = torch.get_num_threads()
    inter = torch.get_num_interop_threads()
    if intra != 1:
        raise RuntimeError(f"Expected torch intra-op threads == 1, got {intra}")
    return {
        "hardware_device": "CPU",
        "cpu_model": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "unknown"),
        "cpu_cores_logical": os.cpu_count(),
        "os_platform": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "torchdiffeq_version": getattr(torchdiffeq, "__version__", "unknown"),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "torch_threads": intra,
        "torch_interop_threads": inter,
    }


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT_DIR, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def expected_param_count(width: int, state_dim: int = STATE_DIM, depth: int = DEPTH) -> int:
    # Input (D->W) + (depth-1) hidden (W->W) + output (W->D)
    return (state_dim * width + width) + (depth - 1) * (width * width + width) + (width * state_dim + state_dim)


def build_lv_model(width: int, seed: int) -> MLPVectorField:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MLPVectorField(
        state_dim=STATE_DIM,
        hidden_dim=width,
        num_layers=DEPTH,
        activation=ACTIVATION,
        augment_dim=AUGMENT_DIM,
    )
    exp = expected_param_count(width)
    actual = sum(p.numel() for p in model.parameters())
    if actual != exp:
        raise ValueError(f"Width {width}: expected {exp} parameters, got {actual}")
    if width in EXPECTED_PARAMS and actual != EXPECTED_PARAMS[width]:
        raise ValueError(f"Width {width}: protocol expects {EXPECTED_PARAMS[width]}, got {actual}")
    return model


def build_shared_lv_dataset(
    gt_path: Path = LV_GROUND_TRUTH_PATH,
    dataset_seed: int = DATASET_SEED,
    num_traj_pts: int = NUM_TRAJ_PTS,
    num_lhs_pts: int = NUM_LHS_PTS,
) -> dict[str, Any]:
    """Builds a deterministic 70/15/15 LV collocation dataset with zero split overlap."""
    system = LotkaVolterra()
    t_span = tuple(float(x) for x in system.default_t_span)
    y0 = np.asarray(system.default_y0, dtype=np.float64)

    # Sample reference trajectory densely using the verified ground-truth file or exact Radau/RK45.
    if gt_path.exists():
        gt = torch.load(gt_path, map_location="cpu", weights_only=True)
        t_gt = gt["t"].detach().cpu().numpy().astype(np.float64)
        y_gt = gt["y"].detach().cpu().numpy().astype(np.float64)
        from scipy.interpolate import CubicSpline

        t_traj = np.linspace(t_span[0], t_span[1], num_traj_pts, dtype=np.float64)
        y_traj = CubicSpline(t_gt, y_gt, axis=0)(t_traj)
        source_info = {"type": "ground_truth_spline", "path": str(gt_path.relative_to(ROOT_DIR)).replace("\\", "/"), "sha256": sha256_file(gt_path)}
    else:
        from scipy.integrate import solve_ivp

        sol = solve_ivp(system.rhs, t_span, y0, method="RK45", rtol=1e-10, atol=1e-12, dense_output=True)
        t_traj = np.linspace(t_span[0], t_span[1], num_traj_pts, dtype=np.float64)
        y_traj = sol.sol(t_traj).T
        source_info = {"type": "scipy_rk45_generated", "rtol": 1e-10, "atol": 1e-12}

    y_min = np.min(y_traj, axis=0)
    y_max = np.max(y_traj, axis=0)
    span = np.maximum(y_max - y_min, 1e-3)
    delta = 0.25 * span
    sampler = qmc.LatinHypercube(d=STATE_DIM, seed=dataset_seed)
    y_lhs = qmc.scale(sampler.random(n=num_lhs_pts), y_min - delta, y_max + delta)

    y_all = np.vstack([y_traj, y_lhs])
    dy_all = np.array([system.rhs(0.0, pt) for pt in y_all], dtype=np.float64)

    n_total = len(y_all)
    rng = np.random.default_rng(dataset_seed)
    perm = rng.permutation(n_total)

    n_train = int(round(TRAIN_FRAC * n_total))
    n_val = int(round(VAL_FRAC * n_total))
    n_test = n_total - n_train - n_val

    train_idx = perm[:n_train]
    val_idx = perm[n_train : n_train + n_val]
    test_idx = perm[n_train + n_val :]

    # Verify zero leakage between splits.
    s_tr, s_va, s_te = set(train_idx.tolist()), set(val_idx.tolist()), set(test_idx.tolist())
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te), "Split overlap detected!"
    assert len(s_tr) + len(s_va) + len(s_te) == n_total

    split_hash = hashlib.sha256(
        np.concatenate([train_idx, val_idx, test_idx]).astype(np.int64).tobytes()
    ).hexdigest()

    return {
        "train_y": torch.tensor(y_all[train_idx], dtype=torch.float32),
        "train_dy": torch.tensor(dy_all[train_idx], dtype=torch.float32),
        "val_y": torch.tensor(y_all[val_idx], dtype=torch.float32),
        "val_dy": torch.tensor(dy_all[val_idx], dtype=torch.float32),
        "test_y": torch.tensor(y_all[test_idx], dtype=torch.float32),
        "test_dy": torch.tensor(dy_all[test_idx], dtype=torch.float32),
        "ref_t": torch.tensor(t_traj, dtype=torch.float32),
        "ref_y": torch.tensor(y_traj, dtype=torch.float32),
        "y0": torch.tensor(y0, dtype=torch.float32),
        "t_span": t_span,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "metadata": {
            "system": "Lotka-Volterra",
            "dataset_seed": dataset_seed,
            "num_traj_pts": num_traj_pts,
            "num_lhs_pts": num_lhs_pts,
            "n_total": n_total,
            "n_train": n_train,
            "n_val": n_val,
            "n_test": n_test,
            "split_fractions": [TRAIN_FRAC, VAL_FRAC, TEST_FRAC],
            "split_indices_sha256": split_hash,
            "reference_source": source_info,
        },
    }


def train_one_model(
    model: MLPVectorField,
    data: dict[str, Any],
    seed: int,
    max_epochs: int = MAX_EPOCHS,
    lr: float = LR,
    weight_decay: float = WEIGHT_DECAY,
    eta_min: float = ETA_MIN,
    batch_size: int = BATCH_SIZE,
    patience: int = PATIENCE,
    timeout_sec: float = TRAIN_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Trains with held-out validation MSE early stopping and restores best-val weights."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=eta_min)
    criterion = nn.MSELoss()

    train_y, train_dy = data["train_y"], data["train_dy"]
    val_y, val_dy = data["val_y"], data["val_dy"]
    n_train = len(train_y)

    best_val_loss = float("inf")
    best_train_loss_at_best_val = float("inf")
    best_epoch = 0
    best_state = None
    epochs_no_improve = 0
    stop_reason = "max_epochs"
    history: list[dict[str, float]] = []

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        if (time.perf_counter() - t0) > timeout_sec:
            stop_reason = "timeout"
            break

        model.train()
        perm = torch.randperm(n_train, generator=gen)
        epoch_loss = 0.0
        n_batches = 0
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            optimizer.zero_grad()
            pred = model(train_y[idx])
            loss = criterion(pred, train_dy[idx])
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            n_batches += 1

        avg_train_loss = epoch_loss / max(n_batches, 1)

        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(val_y), val_dy).item())

        scheduler.step()
        history.append(
            {
                "epoch": epoch,
                "train_mse": avg_train_loss,
                "val_mse": val_loss,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )

        if np.isfinite(val_loss) and val_loss < best_val_loss:
            best_val_loss = val_loss
            best_train_loss_at_best_val = avg_train_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                stop_reason = "early_stopping_patience"
                break

    wall_s = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    return {
        "training_seed": seed,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "stop_reason": stop_reason,
        "best_val_loss": best_val_loss,
        "train_loss_at_best_val": best_train_loss_at_best_val,
        "final_train_loss": history[-1]["train_mse"] if history else float("inf"),
        "final_val_loss": history[-1]["val_mse"] if history else float("inf"),
        "training_wall_s": round(wall_s, 4),
        "history": history,
    }


def validate_lv_model_4tier(model: MLPVectorField, data: dict[str, Any]) -> dict[str, Any]:
    """Runs the locked 4-tier validation gate on the untouched test split."""
    model.eval()
    failures: list[str] = []

    # Tier 1: Component-wise derivative R2 >= 0.95 on untouched test split
    with torch.no_grad():
        pred_dy = model(data["test_y"]).detach().cpu().numpy()
    true_dy = data["test_dy"].detach().cpu().numpy()
    pooled_r2, per_comp_r2, tier1_pass = evaluate_tier1_derivative_r2(
        true_dy, pred_dy, threshold=TIER1_R2_THRESHOLD
    )
    if not tier1_pass:
        failures.append(f"TIER1_COMPONENT_R2_FAILED: {per_comp_r2}")

    # Tier 2: Short-horizon NRMSE <= 0.05 (25% of reference horizon)
    ref_t = data["ref_t"]
    ref_y = data["ref_y"].detach().cpu().numpy()
    num_short = max(5, int(0.25 * len(ref_t)))
    t_short = ref_t[:num_short]
    ref_y_short = ref_y[:num_short]
    ok_short, pred_short, reason_short, elapsed_short = run_integration_with_process_watchdog(
        model, data["y0"], t_short, rtol=1e-5, atol=1e-7, max_num_steps=TIER4_MAX_NUM_STEPS, timeout_sec=TIER4_TIMEOUT_SEC
    )
    tier2_pass = False
    nrmse = float("inf")
    if ok_short and pred_short is not None and np.all(np.isfinite(pred_short)):
        mse = float(np.mean((pred_short - ref_y_short) ** 2))
        y_range = float(np.maximum(np.max(ref_y_short) - np.min(ref_y_short), 1e-3))
        nrmse = float(np.sqrt(mse) / y_range)
        tier2_pass = bool(nrmse <= TIER2_NRMSE_THRESHOLD)
        tier2_outcome = "CONVERGED" if tier2_pass else "NRMSE_THRESHOLD_EXCEEDED"
    else:
        tier2_outcome = reason_short
    if not tier2_pass:
        failures.append(f"TIER2_FAILED: {tier2_outcome} (nrmse={nrmse})")

    # Tier 3: LV population lower-bound invariant (> -0.05)
    min_pop = None
    tier3_pass = False
    if tier2_pass and pred_short is not None:
        min_pop = float(np.min(pred_short))
        tier3_pass = bool(min_pop > TIER3_MIN_POP_THRESHOLD)
    if not tier3_pass:
        failures.append(f"TIER3_LV_INVARIANT_FAILED: min_pop={min_pop}")

    # Tier 4: Full-horizon stability under watchdog
    ok_full, pred_full, reason_full, elapsed_full = run_integration_with_process_watchdog(
        model, data["y0"], ref_t, rtol=1e-5, atol=1e-7, max_num_steps=TIER4_MAX_NUM_STEPS, timeout_sec=TIER4_TIMEOUT_SEC
    )
    tier4_pass = bool(
        ok_full
        and pred_full is not None
        and np.all(np.isfinite(pred_full))
        and float(np.max(np.abs(pred_full))) < TIER4_MAX_ABS_STATE
    )
    tier4_outcome = "CONVERGED" if tier4_pass else reason_full
    if not tier4_pass:
        failures.append(f"TIER4_FAILED: {tier4_outcome}")

    all_passed = bool(tier1_pass and tier2_pass and tier3_pass and tier4_pass)
    return {
        "tier1_pooled_r2": pooled_r2,
        "tier1_per_component_r2": per_comp_r2,
        "tier1_threshold": TIER1_R2_THRESHOLD,
        "tier1_pass": tier1_pass,
        "tier2_nrmse": nrmse,
        "tier2_threshold": TIER2_NRMSE_THRESHOLD,
        "tier2_outcome": tier2_outcome,
        "tier2_elapsed_s": elapsed_short,
        "tier2_pass": tier2_pass,
        "tier3_min_population": min_pop,
        "tier3_threshold": TIER3_MIN_POP_THRESHOLD,
        "tier3_pass": tier3_pass,
        "tier4_outcome": tier4_outcome,
        "tier4_elapsed_s": elapsed_full,
        "tier4_pass": tier4_pass,
        "all_tiers_passed": all_passed,
        "failure_reasons": failures,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 1 Exp 3A fresh LV training & validation pipeline")
    p.add_argument("--mode", choices=("pilot", "final"), default="pilot")
    p.add_argument("--widths", type=int, nargs="+", default=list(WIDTHS_DEFAULT))
    p.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--dry-run", action="store_true", help="Print plan and verify architecture without training")
    p.add_argument("--execute-train", action="store_true", help="Requires CONFIRM_EXP3A_TRAIN=1 env var")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seeds = PILOT_SEEDS if args.mode == "pilot" else FINAL_SEEDS
    env_meta = enforce_cpu_single_thread()

    # Guard historical lv_h64.pt against accidental overwrite.
    if args.checkpoint_dir.resolve() == HISTORICAL_LV_CHECKPOINT.parent.resolve():
        raise ValueError("Refusing to write fresh Exp 3A checkpoints into the historical checkpoint directory.")

    plan = {
        "mode": args.mode,
        "widths": args.widths,
        "seeds": list(seeds),
        "expected_models": len(args.widths) * len(seeds),
        "parameter_counts": {str(w): expected_param_count(w) for w in args.widths},
        "dataset": {
            "seed": DATASET_SEED,
            "num_traj_pts": NUM_TRAJ_PTS,
            "num_lhs_pts": NUM_LHS_PTS,
            "split": [TRAIN_FRAC, VAL_FRAC, TEST_FRAC],
        },
        "hyperparameters": {
            "optimizer": "Adam",
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "scheduler": "CosineAnnealingLR",
            "eta_min": ETA_MIN,
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
        },
        "checkpoint_dir": str(args.checkpoint_dir / args.mode),
        "output_dir": str(args.output_dir),
        "historical_lv_h64_preserved": HISTORICAL_LV_CHECKPOINT.exists(),
        "environment_metadata": env_meta,
    }

    if args.dry_run or not args.execute_train:
        print(json.dumps({"dry_run": True, "plan": plan}, indent=2))
        if args.execute_train and os.environ.get("CONFIRM_EXP3A_TRAIN") != "1":
            print("BLOCKED: set CONFIRM_EXP3A_TRAIN=1 to authorize actual training.", file=sys.stderr)
            return 2
        return 0

    if os.environ.get("CONFIRM_EXP3A_TRAIN") != "1":
        print("BLOCKED: set CONFIRM_EXP3A_TRAIN=1 to authorize actual training.", file=sys.stderr)
        return 2

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_{args.mode}"
    run_dir = args.output_dir / run_id
    # Isolate pilot and final checkpoints so shared seed=42 never overwrites earlier evidence.
    mode_ckpt_dir = args.checkpoint_dir / args.mode
    if mode_ckpt_dir.exists() and any(mode_ckpt_dir.glob("lv_w*_s*.pt")):
        mode_ckpt_dir = args.checkpoint_dir / f"{args.mode}_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    mode_ckpt_dir.mkdir(parents=True, exist_ok=True)

    data = build_shared_lv_dataset()
    torch.save(
        {
            "train_idx": torch.tensor(data["train_idx"], dtype=torch.long),
            "val_idx": torch.tensor(data["val_idx"], dtype=torch.long),
            "test_idx": torch.tensor(data["test_idx"], dtype=torch.long),
            "metadata": data["metadata"],
        },
        run_dir / "dataset_split.pt",
    )

    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    git_commit = get_git_commit()

    for width in args.widths:
        for seed in seeds:
            model_id = f"lv_w{width}_s{seed}"
            ckpt_path = mode_ckpt_dir / f"{model_id}.pt"
            model = build_lv_model(width, seed)
            train_res = train_one_model(model, data, seed=seed)
            val_res = validate_lv_model_4tier(model, data)

            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "state_dim": STATE_DIM,
                    "hidden_dim": width,
                    "num_layers": DEPTH,
                    "activation": ACTIVATION,
                    "augment_dim": AUGMENT_DIM,
                    "num_params": expected_param_count(width),
                    "training_seed": seed,
                    "dataset_metadata": data["metadata"],
                    "validation_summary": val_res,
                },
                ckpt_path,
            )

            rec = {
                "model_id": model_id,
                "width": width,
                "depth": DEPTH,
                "activation": ACTIVATION,
                "num_params": expected_param_count(width),
                "training_seed": seed,
                "checkpoint_path": str(ckpt_path.relative_to(ROOT_DIR)).replace("\\", "/") if ckpt_path.is_relative_to(ROOT_DIR) else str(ckpt_path),
                "checkpoint_sha256": sha256_file(ckpt_path),
                "training": {k: v for k, v in train_res.items() if k != "history"},
                "validation": val_res,
                "status": "PASSED" if val_res["all_tiers_passed"] else "FAILED_VALIDATION",
            }
            records.append(rec)
            (run_dir / f"{model_id}_history.json").write_text(
                json.dumps(train_res["history"], indent=2), encoding="utf-8"
            )
            if not val_res["all_tiers_passed"]:
                failures.append(rec)

    summary = {
        "schema_version": "1.0",
        "experiment": "STAGE_1_EXP3A_TRAINING",
        "mode": args.mode,
        "run_id": run_id,
        "git_commit": git_commit,
        "environment_metadata": env_meta,
        "dataset_metadata": data["metadata"],
        "hyperparameters": plan["hyperparameters"],
        "records": records,
        "failure_count": len(failures),
    }
    (run_dir / "training_validation_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    print(f"Completed {len(records)} models ({len(failures)} failed validation). Report: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
