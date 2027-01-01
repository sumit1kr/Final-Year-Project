# Experiment 5B · Training & Negative Results (Phases 2–2C)

[Exp 5B Hub](README.md) · [Prev: Dataset Design](dataset_design.md) · [Next: Architecture Development](architecture_development.md)

## Unconstrained Baselines (Phase 2)

Four unconstrained `MLPVectorField` models (`W=64, L=2`, Softplus, `4,482` parameters) were trained across `μ ∈ {1, 10, 50, 100}`. All achieved held-out derivative `R² >= 0.9999`, yet stiff rollouts failed: **`μ=50` and `μ=100` stalled at artificial stable equilibria (`0/2` oscillations, `99.95%–99.97%` peak velocity error).**

## Solver Diagnostics (Phase 2B)

Frozen-checkpoint diagnostics confirmed that the failure was a learned vector-field problem, not solely a solver bug: **`16/16` implicit solves converged**, showing the models genuinely contained artificial attracting nodes near the slow manifold.

## Controlled Ablations (Phase 2C)

Five additional models tested extended training (`Arm B`: 5,000 epochs × 2) and aggressive region-RMS weighting (`Arm C`: slow weight up to `6,140×` at `μ=100` × 3). **`0/5` passed rollout validation**, confirming that loss reweighting and longer training alone did not recover relaxation oscillations in an unconstrained MLP.

| Evidence | Description |
|---|---|
| [phase2_summary.json](../../../experiments/logs/exp5b/phase2/phase2_summary.json) · [CSV](../../../experiments/logs/exp5b/phase2/phase2_summary.csv) | Four baseline models and validation metrics |
| [phase2b_diagnostics.json](../../../experiments/logs/exp5b/phase2b/phase2b_diagnostics.json) · [solver_diagnostics.csv](../../../experiments/logs/exp5b/phase2b/solver_diagnostics.csv) | Implicit convergence and artificial-equilibrium diagnostics |
| [phase2c_summary.json](../../../experiments/logs/exp5b/phase2c/phase2c_summary.json) · [CSV](../../../experiments/logs/exp5b/phase2c/phase2c_summary.csv) | Five ablation runs (`Arm B` and `Arm C`) |
| [05_full_trajectories.png](../../../experiments/logs/exp5b/phase2/plots/05_full_trajectories.png) · [15_model_admission_matrix.png](../../../experiments/logs/exp5b/phase2/plots/15_model_admission_matrix.png) | Baseline rollout failure and admission matrix |
| [01_solver_outcome_matrix.png](../../../experiments/logs/exp5b/phase2b/plots/01_solver_outcome_matrix.png) | Phase 2B solver convergence matrix |
| [12_model_acceptance_matrix.png](../../../experiments/logs/exp5b/phase2c/plots/12_model_acceptance_matrix.png) | Phase 2C ablation acceptance outcomes |
