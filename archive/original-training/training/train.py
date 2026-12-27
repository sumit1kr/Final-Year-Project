"""
Neural ODE Training Pipeline.
Trains continuous Neural ODE models on benchmark systems with:
- Standard or Equation-Scaled formulations (Kim et al. 2021)
- Adam optimizer with learning rate scheduling
- Gradient norm and NFE tracking per epoch
- Automated checkpoint saving and trajectory fitting visualization
"""

import os
import sys
import time
import argparse
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.vector_fields import MLPVectorField
from models.neural_ode import NeuralODE
from models.scaled_node import ScaledNeuralODE


def train_model(system_name="vanderpol", epochs=500, lr=3e-3, solver="rk4", use_scaling=False):
    print(f"\n=======================================================")
    print(f"Starting Training: System={system_name.upper()} | Solver={solver} | Epochs={epochs} | Scaling={use_scaling}")
    print(f"=======================================================")

    device = torch.device("cpu")
    data_file = f"data/trajectories/{system_name.lower()}_ground_truth.pt"
    if not os.path.exists(data_file):
        raise FileNotFoundError(f"Ground truth dataset not found: {data_file}")

    dataset = torch.load(data_file)
    t_data = dataset["t"]
    y_data = dataset["y"]
    z0 = dataset["y0"]
    dim = z0.shape[0]

    # In Robertson, use the first 40 log-spaced points for training
    if system_name.lower() == "robertson":
        t_data = t_data[:40]
        y_data = y_data[:40]

    # Build model
    if use_scaling:
        y_max, _ = torch.max(y_data, dim=0)
        y_min, _ = torch.min(y_data, dim=0)
        y_scale = torch.clamp(y_max - y_min, min=1e-5)
        t_scale = float(t_data[-1] - t_data[0])

        base_vf = MLPVectorField(state_dim=dim, hidden_dim=32, num_layers=3, activation="gelu")
        model = ScaledNeuralODE(base_vf, y_scale=y_scale, t_scale=t_scale, solver=solver)
        print(f"Initialized Scaled Neural ODE (t_scale={t_scale:.2e}, y_scale={y_scale.numpy()})")
    else:
        base_vf = MLPVectorField(state_dim=dim, hidden_dim=32, num_layers=3, activation="gelu")
        model = NeuralODE(base_vf, solver=solver)
        print(f"Initialized Standard Neural ODE (dim={dim}, params={base_vf.num_params})")

    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    options = {"step_size": float(t_data[1] - t_data[0])} if solver in ["euler", "rk4"] else None

    # History tracking
    losses = []
    grad_norms = []
    epoch_times = []
    best_loss = float("inf")
    best_checkpoint_path = f"models/checkpoints/{system_name.lower()}_best.pt"

    start_train_time = time.perf_counter()

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        optimizer.zero_grad()

        # Forward integration
        pred_y = model(z0, t_data, options=options)

        if use_scaling:
            loss = model.compute_scaled_loss(pred_y, y_data)
        else:
            loss = torch.mean((pred_y - y_data) ** 2)

        loss.backward()

        # Compute gradient norm
        total_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                param_norm = p.grad.detach().data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5

        # Clip gradient to prevent explosions in stiff dynamics
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)

        optimizer.step()
        scheduler.step()

        t1 = time.perf_counter()
        ep_duration = (t1 - t0) * 1000.0

        losses.append(loss.item())
        grad_norms.append(total_norm)
        epoch_times.append(ep_duration)

        if loss.item() < best_loss:
            best_loss = loss.item()
            torch.save({
                "epoch": ep,
                "model_state_dict": model.state_dict(),
                "loss": best_loss,
                "system_name": system_name,
                "use_scaling": use_scaling
            }, best_checkpoint_path)

        if ep % 50 == 0 or ep == 1:
            print(f"Epoch {ep:4d}/{epochs} | Loss: {loss.item():.6e} | GradNorm: {total_norm:6.2f} | Time: {ep_duration:5.1f}ms | BestLoss: {best_loss:.6e}")

    total_time_sec = time.perf_counter() - start_train_time
    print(f"\n[DONE] Training complete in {total_time_sec:.2f} seconds ({total_time_sec/60:.2f} mins).")
    print(f"Best Loss achieved: {best_loss:.6e} (Saved to {best_checkpoint_path})")

    # Final evaluation trajectory with best model
    best_ckpt = torch.load(best_checkpoint_path)
    model.load_state_dict(best_ckpt["model_state_dict"])
    with torch.no_grad():
        final_pred = model(z0, t_data, options=options).cpu().numpy()

    t_np = t_data.cpu().numpy()
    y_np = y_data.cpu().numpy()

    # 1. Plot Loss & Gradient Norm
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(range(1, epochs + 1), losses, color="#1F77B4", lw=2)
    ax1.set_yscale("log")
    ax1.set_title(f"Training Loss vs. Epoch ({system_name.upper()})", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss (Log Scale)")
    ax1.grid(True, alpha=0.3)

    ax2.plot(range(1, epochs + 1), grad_norms, color="#D62728", lw=1.5, alpha=0.85)
    ax2.set_title("Gradient Norm Stability", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("L2 Gradient Norm")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    loss_plot = f"experiments/plots/{system_name.lower()}_training_loss.png"
    plt.savefig(loss_plot, dpi=200)
    plt.close()

    # 2. Plot Trajectory Fit vs Ground Truth
    fig, ax = plt.subplots(figsize=(8, 5))
    if system_name.lower() == "robertson":
        ax.set_xscale("log")
        for d in range(dim):
            ax.plot(t_np, y_np[:, d], "o", label=f"True y{d+1}", alpha=0.6)
            ax.plot(t_np, final_pred[:, d], "-", lw=2, label=f"Learned y{d+1}")
    else:
        for d in range(dim):
            ax.plot(t_np, y_np[:, d], "--", label=f"Ground Truth y{d+1}", lw=2, alpha=0.7)
            ax.plot(t_np, final_pred[:, d], "-", label=f"Neural ODE y{d+1}", lw=2)

    ax.set_title(f"Trained Neural ODE Trajectory Fit: {system_name.upper()}", fontweight="bold")
    ax.set_xlabel("Time t")
    ax.set_ylabel("State Values")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fit_plot = f"experiments/plots/{system_name.lower()}_trajectory_fit.png"
    plt.savefig(fit_plot, dpi=200)
    plt.close()

    print(f"Loss plot saved to: {loss_plot}")
    print(f"Trajectory fit plot saved to: {fit_plot}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", type=str, default="vanderpol", choices=["vanderpol", "lotka-volterra", "robertson"])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--solver", type=str, default="rk4")
    parser.add_argument("--scaling", action="store_true")
    args = parser.parse_args()

    train_model(system_name=args.system, epochs=args.epochs, lr=args.lr, solver=args.solver, use_scaling=args.scaling)
