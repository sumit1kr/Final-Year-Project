# Experiment 5B · Architecture Development (Phases 2D–2G)

[Exp 5B Hub](README.md) · [Prev: Training & Negative Results](training_negative_results.md) · [Next: Physical Fidelity](physical_fidelity.md)

## Structural Isolation (Phase 2D)

Origin residual checks classified all unconstrained variants (`V0–V3`) as **`ORIGIN_NOT_EQUILIBRIUM`**. Small spurious drift near the slow manifold created attracting points that halted stiff oscillations.

## Structured Neural ODEs (Phases 2E–2F)

Six structured models were trained across `μ ∈ {10, 50, 100}` (`4,417` parameters each):

- **`E1` (`dx/dt = v`, free `dv/dt`):** Still stalled at `μ=50` and `μ=100`.
- **`E2` (`dx/dt = v; dv/dt = -x + v · g_θ(x, v)`):** Guaranteed a unique equilibrium at `(0, 0)` and recovered relaxation oscillations (`peak_v` error `0.33%–1.80%`), but showed `+4.1%–7.1%` period drift driven by spurious velocity dependence in `g_θ(x, v)`.

Zero-velocity-slice evaluation (`g_θ(x, 0)`) in Phase 2F dropped all three models below the `2%` period-error gate.

## Position-Dependent Damping `E3` & Derived `E2 Folded` (Phase 2G)

Three `E3` models (`dx/dt = v; dv/dt = -x + v · g_θ(x)`, `1→64→64→1` Softplus, `4,353` parameters) were trained **without** analytical `μ` or `μ(1-x²)` supervision. Three derived zero-training `E2 Folded` checkpoints were also exported (`max|E2_slice - E2_folded| <= 1.14e-13`).

- **Total newly trained Exp 5B models:** **`18`** (`4` Phase 2 + `5` Phase 2C + `6` Phase 2E + `3` Phase 2G).
- **Derived zero-training checkpoints:** **`3`** (`E2 Folded`, not counted as trained models).

| Evidence | Description |
|---|---|
| [phase2d_summary.json](../../../experiments/logs/exp5b/phase2d/phase2d_summary.json) | `V0–V3` structural failure isolation |
| [phase2e_summary.json](../../../experiments/logs/exp5b/phase2e/phase2e_summary.json) | Six `E1`/`E2` structured training runs |
| [phase2f_summary.json](../../../experiments/logs/exp5b/phase2f/phase2f_summary.json) | Six-cycle period drift and zero-velocity slice diagnostic |
| [phase2g_summary.json](../../../experiments/logs/exp5b/phase2g/phase2g_summary.json) | Three `E3` training runs and `E2 Folded` parity checks |
| [05_full_trajectories_e2f_e3.png](../../../experiments/logs/exp5b/phase2g/plots/05_full_trajectories_e2f_e3.png) | Full trajectories for `E2 Folded` and `E3` |
| [13_architecture_accuracy_comparison.png](../../../experiments/logs/exp5b/phase2g/plots/13_architecture_accuracy_comparison.png) | Cross-architecture accuracy summary |
