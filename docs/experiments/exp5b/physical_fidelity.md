# Experiment 5B · Physical Fidelity & Admission Boundaries (Phase 3)

[Exp 5B Hub](README.md) · [Prev: Architecture Development](architecture_development.md) · [Next: Computational Benchmarking](computational_benchmarking.md)

## Frozen `E3` Diagnostic Surrogates

All training stopped before Phase 3 computational benchmarking. The sanitized portable manifest [frozen_e3_architecture_manifest_public.json](../../../experiments/logs/exp5b/phase3/frozen_e3_architecture_manifest_public.json) records the three frozen `E3` checkpoints (`4,353` parameters each), original thresholds, and sealed confirmatory initial conditions (`[2.25, -0.15]`, `[-2.20, 0.15]`).

## Key Physical Metrics

- **Slow-region acceleration relative error:** `1.01%` (`μ=10`), `0.69%` (`μ=50`), `0.68%` (`μ=100`).
- **Six-cycle period error:** `+0.095%`, `+0.104%`, `+0.093%`.
- **Peak velocity error:** `0.13%`, `0.11%`, `0.09%`.
- **Median physical Jacobian error:** `0.73%`, `0.60%`, `0.56%` (`ρ_max` ratio `0.988×–0.992×`).
- **Augmented 4-state ODE energy injection error:** `0.22%`, `0.21%`, `0.18%` (normalized identity residual `~1.2e-13`).

## Strict Gate Outcome (Not Weakened)

All three `E3` models **fail** the original unaligned two-cycle `L2 <= 0.05` gate due to tiny stiff-jump timing shifts:

| Model | Unaligned 2-cycle `L2` | Strict Physical Fidelity | Diagnostic Study Status |
|---|---:|---|---|
| `E3_10` | `0.1439` | **`FAILED`** | `CANDIDATE` |
| `E3_50` | `0.9263` | **`FAILED`** | `CANDIDATE` |
| `E3_100` | `0.9890` | **`FAILED`** | `CANDIDATE` |

`E3` also embeds Van der Pol structural prior knowledge (`dx/dt = v; dv/dt = -x + v · g_θ(x)`). Findings therefore characterize computational cost on structured stiff neural surrogates, not arbitrary unconstrained Neural ODEs.

Evidence: [phase3_closure_summary.json](../../../experiments/logs/exp5b/phase3/phase3_closure_summary.json) · [frozen_e3_architecture_manifest_public.json](../../../experiments/logs/exp5b/phase3/frozen_e3_architecture_manifest_public.json).
