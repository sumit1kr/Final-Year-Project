# Experiment 5B · Dataset Design (`pilot_v3`)

[Exp 5B Hub](README.md) · [Next: Training & Negative Results](training_negative_results.md)

## Why New Datasets Were Needed

Historical W64 Van der Pol checkpoints did not provide a valid stiffness sweep: `μ=2` was missing and `μ=5, 10, 25, 100` failed component-wise or rollout validation (see [CORRECTIONS.md](../../CORRECTIONS.md)). Phase 1 therefore generated fresh transition-aware datasets (`pilot_v3`) directly from the analytical equations for `μ ∈ {1, 10, 50, 100}`.

## Dataset Structure & Coverage

Each `pilot_v3` `.npz` file contains **2,000 training, 300 validation, and 300 test** samples (`float64`) covering slow manifolds, rapid jumps, and off-trajectory states. Normalization statistics are computed from the training split only.

| Evidence | Description |
|---|---|
| [phase1_dataset_summary.json](../../../experiments/logs/exp5b/phase1/phase1_dataset_summary.json) | Split sizes, two-cycle durations, normalization stats, and SHA-256 digests |
| [vdp_mu1_dataset.npz](../../../experiments/logs/exp5b/phase1/vdp_mu1_dataset.npz) · [mu10](../../../experiments/logs/exp5b/phase1/vdp_mu10_dataset.npz) · [mu50](../../../experiments/logs/exp5b/phase1/vdp_mu50_dataset.npz) · [mu100](../../../experiments/logs/exp5b/phase1/vdp_mu100_dataset.npz) | Preserved `pilot_v3` dataset archives |
| [03_slow_vs_transition_sampling.png](../../../experiments/logs/exp5b/phase1/plots/03_slow_vs_transition_sampling.png) | Slow-manifold vs rapid-transition sampling distribution |
| [10_jacobian_spectral_diagnostics.png](../../../experiments/logs/exp5b/phase1/plots/10_jacobian_spectral_diagnostics.png) | Analytical Jacobian spectral stiffness diagnostics |
| [12_reference_convergence.png](../../../experiments/logs/exp5b/phase1/plots/12_reference_convergence.png) | Analytical reference convergence checks |

One `μ=10` boundary pair at distance `4.01e-12` was documented as a numerical near-duplicate and preserved unchanged.
